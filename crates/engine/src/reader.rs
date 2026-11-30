//! Minimal readers for EMD (Velox), DM3/DM4, HyperSpy (`.hspy`, in `hspy.rs`) and TIFF (in
//! `tif.rs`) images: shape, type, calibration, channel names and frame 0 of a chosen channel,
//! read straight from the file offsets. Compressed data is decompressed into memory once, at open.

use std::fs::File;
use std::path::Path;

use openreadout_em::dm::{Tag, TagGroup};

pub(crate) mod hspy;
pub(crate) mod tif;

#[cfg(windows)]
use std::os::windows::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Px { U8, I8, U16, I16, U32, I32, F32, F64 }

impl Px {
    pub fn bytes(self) -> usize {
        match self { Px::U8 | Px::I8 => 1, Px::U16 | Px::I16 => 2, Px::U32 | Px::I32 | Px::F32 => 4, Px::F64 => 8 }
    }
    pub fn name(self) -> &'static str {
        match self {
            Px::U8 => "uint8", Px::I8 => "int8", Px::U16 => "uint16", Px::I16 => "int16",
            Px::U32 => "uint32", Px::I32 => "int32", Px::F32 => "float32", Px::F64 => "float64",
        }
    }
}

/// Where frame 0 of the image lives in the file.
enum Layout {
    /// Row-major at this offset; `frame_stride` > 1 when frames are interleaved per pixel
    /// (Velox stores (y, x, frame)).
    Contiguous { offset: u64, frame_stride: usize },
    /// HDF5 chunks holding frame 0: (y0, x0, rows, cols, frames-in-chunk, address).
    Chunks(Vec<(usize, usize, usize, usize, usize, u64)>),
}

/// One calibrated axis.
#[derive(Clone, Debug, PartialEq)]
pub struct Cal {
    pub scale: f64,
    pub offset: f64,
    pub unit: String,
}

impl Default for Cal {
    fn default() -> Self {
        Cal { scale: 1.0, offset: 0.0, unit: String::new() }
    }
}

/// What a file says about the axes of one of its images.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Calibration {
    pub y: Cal,
    pub x: Cal,
    pub frame: Cal,
}

impl Calibration {
    /// With lengths in metres given in nanometres, as saved files have them. The same length.
    pub fn in_nm(mut self) -> Self {
        for a in [&mut self.y, &mut self.x] {
            if a.unit == "m" {
                a.scale *= 1e9;
                a.offset *= 1e9;
                a.unit = "nm".to_string();
            }
        }
        self
    }
}

/// Scan timing from the file, where it records it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScanTiming {
    pub dwell_s: Option<f64>,
    pub flyback_s: Option<f64>,
    /// Start of one line to the start of the next.
    pub line_s: Option<f64>,
    /// Each line waits for the same point of the mains cycle.
    pub line_sync: Option<bool>,
}

pub struct Image {
    pub w: usize,
    pub h: usize,
    pub frames: usize,
    pub px: Px,
    /// Pixel size and unit, as stored (e.g. 0.0123, "nm").
    pub scale: Option<f64>,
    pub unit: String,
    /// Names of all images in the file (detectors), and which one this is.
    pub channels: Vec<String>,
    pub channel: usize,
    pub timing: ScanTiming,
    /// Tiles the file never wrote, as after an interrupted acquisition. Their pixels read as 0.
    pub missing_tiles: usize,
    /// Kinds of spectrum data the file also holds, such as "EELS" and "EDS". Their images are
    /// the channels; the spectra themselves are read by `crate::spectrum`.
    pub spectra: Vec<String>,
    layout: Layout,
    /// Every chunk of a chunked multi-frame EMD: (y0, x0, first frame, address), and the chunk
    /// shape (rows, cols, frames).
    stack: Option<(Vec<(usize, usize, usize, u64)>, [usize; 3])>,
    file: File,
    /// The file, to open more handles to: on Windows reads through one handle take turns.
    #[cfg_attr(not(windows), allow(dead_code))]
    path: std::path::PathBuf,
    /// Compressed files: the whole dataset, decompressed, read once at open; or for a compressed
    /// series, its first frame only, the rest read from the file when asked for (`lazy`).
    mem: Option<Vec<u8>>,
    lazy: Option<Lazy>,
    /// The beam energy and detectors, when opening read them anyway (Velox): a thumbnail needn't
    /// read the file's metadata again for them.
    pub(crate) facts: Option<Facts>,
}

/// The beam energy (volts) and the detectors (sorted, once each) a file records.
#[derive(Clone, Debug, Default)]
pub(crate) struct Facts {
    pub voltage_v: Option<f64>,
    pub detectors: Vec<String>,
}

/// A compressed series whose frames are unpacked when asked for, not all when it is opened.
#[derive(Clone, Debug)]
struct Lazy {
    /// The dataset in the file.
    dataset: String,
    /// The axis its frames are along: 0 (HyperSpy: frames, rows, columns) or 2 (Velox: rows,
    /// columns, frames).
    axis: usize,
}

impl Lazy {
    /// Frames `first..first + n` of `path`'s dataset, `w` x `h` of `b` bytes, frame after frame.
    fn read(&self, path: &Path, first: usize, n: usize, w: usize, h: usize, b: usize) -> Result<Vec<u8>, String> {
        let f = hdf5_pure::File::open_streaming(path).map_err(err)?;
        let ds = f.dataset(&self.dataset).map_err(err)?;
        let raw = read_raw_part(&ds, Some((self.axis, first as u64..(first + n) as u64))).map_err(err)?;
        if raw.len() < w * h * n * b {
            return Err("the file holds fewer pixels than it declares".into());
        }
        if self.axis == 0 || n == 1 {
            return Ok(raw);
        }
        // Rows, columns, frames: each pixel's frames together, pulled apart.
        let plane = w * h;
        let mut out = vec![0u8; plane * n * b];
        for (i, px) in raw.chunks_exact(n * b).take(plane).enumerate() {
            for f in 0..n {
                out[(f * plane + i) * b..(f * plane + i + 1) * b].copy_from_slice(&px[f * b..(f + 1) * b]);
            }
        }
        Ok(out)
    }
}

/// Test switch: read pixel data with the operating system's file cache bypassed (Windows
/// FILE_FLAG_NO_BUFFERING), so every read comes from the disk, as for new microscope data.
static UNCACHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_uncached(on: bool) {
    UNCACHED.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn uncached() -> bool {
    UNCACHED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Open a file for reading pixel data.
pub(crate) fn open_pixels(path: &Path) -> std::io::Result<File> {
    #[cfg(windows)]
    if uncached() {
        use std::os::windows::fs::OpenOptionsExt;
        return std::fs::OpenOptions::new().read(true).custom_flags(0x2000_0000).open(path); // FILE_FLAG_NO_BUFFERING
    }
    File::open(path)
}

fn read_raw(f: &File, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    #[cfg(windows)]
    return f.seek_read(buf, off);
    #[cfg(unix)]
    return f.read_at(buf, off);
}

pub(crate) fn read_at(f: &File, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    if uncached() {
        return read_at_aligned(f, off, buf);
    }
    let mut done = 0;
    while done < buf.len() {
        let n = read_raw(f, off + done as u64, &mut buf[done..])?;
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "file is shorter than its header says"));
        }
        done += n;
    }
    Ok(())
}

/// Unbuffered reads must start, end and land in memory on 4096-byte boundaries.
fn read_at_aligned(f: &File, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    const A: u64 = 4096;
    let start = off & !(A - 1);
    let end = (off + buf.len() as u64).div_ceil(A) * A;
    let len = (end - start) as usize;
    let mut raw = vec![0u8; len + A as usize];
    let shift = raw.as_ptr().align_offset(A as usize);
    let tmp = &mut raw[shift..shift + len];
    let mut done = 0;
    while done < len {
        let n = read_raw(f, start + done as u64, &mut tmp[done..])?;
        if n == 0 {
            break; // end of file (the last block may be short)
        }
        done += n;
    }
    let a = (off - start) as usize;
    if done < a + buf.len() {
        return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "file is shorter than its header says"));
    }
    buf.copy_from_slice(&tmp[a..a + buf.len()]);
    Ok(())
}

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

/// A file can't hold an image more than this many times its own size. The compression HDF5 uses
/// reaches about 1000 times at best, and a file with most of its tiles missing is not worth
/// filling with zeros: a size this far out means the header is damaged.
const MOST_PER_FILE_BYTE: u64 = 2048;
/// The most metadata text read for one entry. Real entries are tens of kilobytes.
const MOST_TEXT: u64 = 16 << 20;

fn file_size(path: &Path) -> Result<u64, String> {
    Ok(std::fs::metadata(path).map_err(err)?.len())
}

/// The bytes of an image of this shape. Refuses an empty image, and a size that overflows.
fn image_bytes(w: usize, h: usize, frames: usize, px: Px) -> Result<u64, String> {
    if w == 0 || h == 0 || frames == 0 {
        return Err(format!("the file declares an empty image ({w} x {h} px, {frames} frames)"));
    }
    w.checked_mul(h)
        .and_then(|p| p.checked_mul(frames))
        .and_then(|p| p.checked_mul(px.bytes()))
        // Read as 32-bit values, so that size must fit too.
        .filter(|p| p / px.bytes() <= usize::MAX / 4 && *p <= isize::MAX as usize)
        .map(|p| p as u64)
        .ok_or_else(|| too_large(w, h, frames))
}

fn too_large(w: usize, h: usize, frames: usize) -> String {
    format!("the file is damaged: it declares {w} x {h} px and {frames} frames, more than it can hold")
}

/// Whether an entry with this shape is small enough to read as metadata text.
pub(crate) fn small_text(shape: &[u64]) -> bool {
    shape.iter().try_fold(1u64, |a, b| a.checked_mul(*b)).is_some_and(|n| n <= MOST_TEXT)
}

/// Whether text (Velox's JSON metadata) can be read from `ds` over `shape` (its shape, or the
/// part read): by its size in bytes, the elements times each one's size, so that neither
/// millions of entries nor a single string of gigabytes is asked for. A damaged file can declare
/// any size, and a failed allocation ends the program.
pub(crate) fn text_fits(ds: &hdf5_pure::Dataset, shape: &[u64]) -> bool {
    let refs_fit = ds.element_size().is_ok_and(|each| small_text(&[shape, &[each]].concat()));
    // A variable-length string's element is only a reference: the text it points to counts.
    refs_fit && ds.vlen_string_payload_size().map_or(true, |text| text <= MOST_TEXT)
}

/// A HyperSpy file by its name: `.hspy`, or `.hdf5` and `.h5`, which HyperSpy and pyxem also
/// write (and which can be other HDF5 files, such as a 4D-STEM scan's raw data).
pub fn hdf5_named(p: &Path) -> bool {
    matches!(p.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(), Some("hspy" | "hdf5" | "h5"))
}

/// Every kind of file the program reads, by extension: the folder listing and the Open dialog
/// both use this list.
pub const EXTENSIONS: &[&str] = &["emd", "dm3", "dm4", "hspy", "hdf5", "h5", "mib", "tif", "tiff"];

pub fn is_image_file(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| EXTENSIONS.iter().any(|x| e.eq_ignore_ascii_case(x)))
}

/// Open one channel of an image file (channel 0 = first image in the file).
pub fn open(path: &Path, channel: usize) -> Result<Image, String> {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("emd") => open_emd(path, channel),
        Some("dm3" | "dm4") => open_dm(path, channel),
        Some("mib") => open_4d(path),
        Some("tif" | "tiff") => tif::open(path, channel),
        // A HyperSpy or pyxem file of 4D-STEM data, or of images.
        Some("hspy" | "hdf5" | "h5") => match crate::fourd::open(path) {
            Ok(cube) => image_of_4d(path, cube),
            Err(_) => hspy::open(path, channel),
        },
        _ => Err("not an image file".into()),
    }
}

/// Patterns read for a 4D-STEM file's first image, at most.
const FOURD_PREVIEW: usize = 4096;

/// A 4D-STEM file as an image: each pattern's total counts, from about `FOURD_PREVIEW` patterns
/// across the scan, so it opens in a fraction of a second. The window holds the file and makes
/// it exact; the patterns themselves are read with `crate::fourd`.
fn open_4d(path: &Path) -> Result<Image, String> {
    image_of_4d(path, crate::fourd::open(path)?)
}

/// As [`open_4d`], from the file already opened as 4D: opening it walks its whole frame index.
pub(crate) fn image_of_4d(path: &Path, cube: crate::fourd::Cube) -> Result<Image, String> {
    let sums = cube.coarse_sums(FOURD_PREVIEW, &crate::layers::Stop::never())?;
    let mem: Vec<u8> = sums.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (scale, unit) = match &cube.scan_step {
        Some(s) => (Some(s.size), s.unit.clone()),
        None => (None, String::new()),
    };
    Ok(Image {
        w: cube.scan[1],
        h: cube.scan[0],
        frames: 1,
        px: Px::F32,
        scale,
        unit,
        channels: vec!["Sum".into()],
        channel: 0,
        timing: ScanTiming::default(),
        missing_tiles: 0,
        spectra: Vec::new(),
        layout: Layout::Contiguous { offset: 0, frame_stride: 1 },
        stack: None,
        file: open_pixels(path).map_err(err)?,
        path: path.to_path_buf(),
        mem: Some(mem),
        lazy: None,
        facts: None,
    })
}

// ---------------------------------------------------------------- EMD (Velox)

/// An image's pixel size and unit, detector, scan timing and beam energy (volts) from its first
/// frame's metadata.
fn emd_detector(f: &hdf5_pure::File, uuid: &str) -> (Option<f64>, String, Option<String>, ScanTiming, Option<f64>) {
    let none = || (None, String::new(), None, ScanTiming::default(), None);
    let Ok(md) = f.dataset(&format!("Data/Image/{uuid}/Metadata")) else { return none() };
    let Ok(ms) = md.shape() else { return none() };
    if ms.len() != 2 || !text_fits(&md, &ms[..1]) {
        return none();
    }
    // One JSON string per frame, stored as a column of bytes: read column 0 only.
    let Ok(raw) = md.read_raw_region(&[0, 0], &[ms[0], 1]) else { return none() };
    let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&raw[..end]) else { return none() };
    let cal = emd_calibration(&v);
    let ps = &v["BinaryResult"]["PixelSize"]["width"];
    let scale = ps.as_str().and_then(|s| s.parse::<f64>().ok()).or(ps.as_f64()).map(|_| cal.x.scale);
    let unit = v["BinaryResult"]["PixelUnitX"].as_str().unwrap_or("").to_string();
    let det = v["BinaryResult"]["Detector"].as_str().map(str::to_string);
    // Velox stores numbers as strings.
    let sc = &v["Scan"];
    let num = |x: &serde_json::Value| x.as_str().and_then(|s| s.parse::<f64>().ok()).or(x.as_f64());
    let (dwell_s, line_s) = (num(&sc["DwellTime"]).filter(|d| *d > 0.0), num(&sc["LineTime"]).filter(|d| *d > 0.0));
    let flyback_s = match (dwell_s, line_s, num(&sc["ScanSize"]["width"])) {
        (Some(d), Some(l), Some(w)) => Some((l - w * d).max(0.0)),
        _ => None,
    };
    let line_sync = sc["MainsLockOn"].as_str().map(|s| s.eq_ignore_ascii_case("true")).or(sc["MainsLockOn"].as_bool());
    let voltage = num(&v["Optics"]["AccelerationVoltage"]).filter(|x| x.is_finite() && *x > 0.0);
    (scale, unit, det, ScanTiming { dwell_s, flyback_s, line_s, line_sync }, voltage)
}

fn emd_json_text(f: &hdf5_pure::File, path: &str) -> Option<serde_json::Value> {
    let d = f.dataset(path).ok()?;
    if !text_fits(&d, &d.shape().ok()?) {
        return None;
    }
    let s = d.read_string().ok()?;
    serde_json::from_str(s.first()?.trim_matches(char::from(0))).ok()
}

/// The image a display entry shows, and its label. Older files give both in the entry. Newer ones
/// give a title and point to a reference that holds the image's path.
fn display_entry(v: &serde_json::Value, follow: impl Fn(&str) -> Option<serde_json::Value>) -> Option<(String, String)> {
    let (path, label) = match (v["dataPath"].as_str(), v["display"]["label"].as_str()) {
        (Some(p), Some(l)) => (p.to_string(), l),
        _ => (follow(v["data"].as_str()?)?["dataPath"].as_str()?.to_string(), v["title"].as_str()?),
    };
    let id = path.rsplit('/').next().filter(|s| !s.is_empty())?;
    Some((id.to_string(), label.to_string()))
}

/// The names Velox shows for a file's images, by UUID, from either file layout.
pub(crate) fn emd_labels(f: &hdf5_pure::File) -> std::collections::HashMap<String, String> {
    let mut labels = std::collections::HashMap::new();
    for base in ["Presentation/Displays/ImageDisplay", "Displays/ImageDisplay"] {
        let Ok(g) = f.group(base) else { continue };
        for k in g.datasets().unwrap_or_default() {
            let Some(v) = emd_json_text(f, &format!("{base}/{k}")) else { continue };
            if let Some((id, label)) = display_entry(&v, |p| emd_json_text(f, p.trim_start_matches('/'))) {
                labels.insert(id, label);
            }
        }
    }
    // How an image was made says more than its display label: Velox labels a filtered iDPC "iDPC",
    // and leaves the unfiltered one under its detector's name.
    let mut made: std::collections::HashMap<String, String> = Default::default();
    for op in ["SurfaceReconstructionOperation", "MathematicsOperation"] {
        let base = format!("Operations/{op}");
        let Ok(g) = f.group(&base) else { continue };
        for k in g.datasets().unwrap_or_default() {
            let Some(v) = emd_json_text(f, &format!("{base}/{k}")) else { continue };
            for (id, name) in operation_names(op, &v) {
                made.entry(id).or_insert(name);
            }
        }
    }
    labels.extend(made);
    labels
}

/// The images one Velox operation produced, with their names, as HyperSpy reads them.
fn operation_names(op: &str, v: &serde_json::Value) -> Vec<(String, String)> {
    let image = |key: &str| v[key].as_str().and_then(|p| p.rsplit('/').next()).filter(|s| !s.is_empty()).map(str::to_string);
    let mut out = Vec::new();
    match op {
        "SurfaceReconstructionOperation" => {
            let kind = if v["integrationMode"].as_str() == Some("true") { "iDPC" } else { "dDPC" };
            if let Some(id) = image("unfilteredDataPath") {
                out.push((id, kind.to_string()));
            }
            if let Some(id) = image("dataPath") {
                let filtered = v["enableFilter"].as_str() == Some("true");
                out.push((id, if filtered { format!("Filtered {kind}") } else { kind.to_string() }));
            }
        }
        "MathematicsOperation" => {
            let name = match v["outputs"][0]["inputIndex"].as_str() {
                Some("0") => Some("A-C"),
                Some("1") => Some("B-D"),
                _ => None,
            };
            if let (Some(id), Some(name)) = (image("dataPath"), name) {
                out.push((id, name.to_string()));
            }
        }
        _ => {}
    }
    out
}

/// One name per channel from its (display label, detector). A label shared by several images,
/// such as the same element from two detectors, gets its detector added. Anything still
/// repeated is numbered.
fn channel_names(found: Vec<(Option<String>, Option<String>)>) -> Vec<String> {
    let count = |names: &[String], n: &str| names.iter().filter(|x| x.as_str() == n).count();
    let first: Vec<String> = found.iter().enumerate().map(|(k, (l, d))| l.clone().or_else(|| d.clone()).unwrap_or_else(|| format!("Image {}", k + 1))).collect();
    let second: Vec<String> = first
        .iter()
        .zip(&found)
        .map(|(n, (l, d))| match (l, d) {
            (Some(_), Some(d)) if d != n && count(&first, n) > 1 => format!("{n} ({d})"),
            _ => n.clone(),
        })
        .collect();
    let mut seen: std::collections::HashMap<&str, usize> = Default::default();
    second
        .iter()
        .map(|n| {
            if count(&second, n) < 2 {
                return n.clone();
            }
            let k = seen.entry(n).or_insert(0);
            *k += 1;
            format!("{n} {k}")
        })
        .collect()
}

/// Pixels are decoded as little-endian, so any other byte order would give wrong values.
pub(crate) fn little_endian(t: &hdf5_pure::Datatype) -> bool {
    use hdf5_pure::{Datatype as T, DatatypeByteOrder as O};
    match t {
        T::FixedPoint(f) => f.size().get() == 1 || f.byte_order() == O::LittleEndian,
        T::FloatingPoint(f) => f.byte_order() == O::LittleEndian,
        _ => true,
    }
}

/// The kinds of spectrum image a Velox file holds besides its images: "EELS" for
/// `Data/EelsSpectrumImage`, "EDS" for `Data/SpectrumImage`.
fn emd_spectra(f: &hdf5_pure::File) -> Vec<String> {
    let any = |p: &str| f.group(p).ok().and_then(|g| g.groups().ok()).is_some_and(|g| !g.is_empty());
    [("EELS", "Data/EelsSpectrumImage"), ("EDS", "Data/SpectrumImage")].iter().filter(|(_, p)| any(p)).map(|(k, _)| k.to_string()).collect()
}

/// A dataset's bytes in row-major order, as `read_raw` gives them, with its chunks read and
/// decompressed on every core at once, each copied straight to its place: `read_raw` does them
/// one after another (a 16k image saved by the viewer took 0.53 s that way, 0.1 s this way). A
/// dataset that isn't chunked, or is one chunk, goes through `read_raw`.
pub(crate) fn read_raw_parallel(ds: &hdf5_pure::Dataset) -> Result<Vec<u8>, hdf5_pure::Error> {
    read_raw_part(ds, None)
}

/// As [`read_raw_parallel`], of the part `range` along `axis` only (`part`), as if that part
/// were the dataset: only the tiles it touches are read and unpacked. A compressed series' first
/// frame for its thumbnail was every frame unpacked (a 100-frame 2048 px float series, 1.6 GB).
pub(crate) fn read_raw_part(ds: &hdf5_pure::Dataset, part: Option<(usize, std::ops::Range<u64>)>) -> Result<Vec<u8>, hdf5_pure::Error> {
    use rayon::prelude::*;
    let full = ds.shape()?;
    let rank = full.len();
    let bad = |m: &str| hdf5_pure::Error::Format(hdf5_pure::FormatError::ChunkedReadError(m.into()));
    let part = part.filter(|(a, r)| *a < rank && r.start < r.end && r.end <= full[*a] && !(r.start == 0 && r.end == full[*a]));
    // The part's start and size along each axis.
    let (lo, shape): (Vec<u64>, Vec<u64>) = (0..rank).map(|d| match &part { Some((a, r)) if *a == d => (r.start, r.end - r.start), _ => (0, full[d]) }).unzip();
    let chunk = ds.chunk_shape()?.filter(|c| c.len() == rank && rank > 0 && c.iter().all(|v| *v > 0));
    let Some(chunk) = chunk else {
        return if part.is_some() { ds.read_raw_region(&lo, &shape) } else { ds.read_raw() };
    };
    // The tiles the part touches, along each axis.
    let first: Vec<u64> = (0..rank).map(|d| lo[d] / chunk[d]).collect();
    let grid: Vec<u64> = (0..rank).map(|d| (lo[d] + shape[d]).div_ceil(chunk[d]) - first[d]).collect();
    let tiles: u64 = grid.iter().product();
    if tiles < 2 {
        return if part.is_some() { ds.read_raw_region(&lo, &shape) } else { ds.read_raw() };
    }
    let elem = ds.element_size()? as usize;
    let total = usize::try_from(shape.iter().product::<u64>()).map_err(|_| bad("too large"))?;
    let mut out = vec![0u8; total * elem];
    // Bytes from one place in the output to the next along each axis.
    let mut stride = vec![elem; rank];
    for d in (0..rank - 1).rev() {
        stride[d] = stride[d + 1] * shape[d + 1] as usize;
    }
    struct Out(*mut u8);
    // SAFETY: each tile writes only its own part of `out`, and tiles don't overlap.
    unsafe impl Sync for Out {}
    let base = Out(out.as_mut_ptr());
    let base = &base;
    (0..tiles).into_par_iter().try_for_each(|k| -> Result<(), hdf5_pure::Error> {
        let (mut idx, mut r) = (vec![0u64; rank], k);
        for d in (0..rank).rev() {
            idx[d] = r % grid[d];
            r /= grid[d];
        }
        // The tile, cut to the part: where it starts in the dataset, and its size.
        let start: Vec<u64> = (0..rank).map(|d| ((first[d] + idx[d]) * chunk[d]).max(lo[d])).collect();
        let count: Vec<u64> = (0..rank).map(|d| (((first[d] + idx[d]) + 1) * chunk[d]).min(lo[d] + shape[d]) - start[d]).collect();
        let b = ds.read_raw_region(&start, &count)?;
        // Where it lands in the output: the part's own start taken off.
        let start: Vec<u64> = (0..rank).map(|d| start[d] - lo[d]).collect();
        let run = count[rank - 1] as usize * elem;
        let rows = count[..rank - 1].iter().product::<u64>() as usize;
        if b.len() != rows * run {
            return Err(bad(&format!("a tile of {} bytes, not {}", b.len(), rows * run)));
        }
        // Each row of the tile along the last axis, to its place.
        let mut at = vec![0u64; rank - 1];
        for row in 0..rows {
            let off: usize = (0..rank - 1).map(|d| (start[d] + at[d]) as usize * stride[d]).sum::<usize>() + start[rank - 1] as usize * elem;
            // SAFETY: off + run is inside `out` (the tile is inside the dataset), and no other tile
            // writes there.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().add(row * run), base.0.add(off), run) };
            for d in (0..rank - 1).rev() {
                at[d] += 1;
                if at[d] < count[d] {
                    break;
                }
                at[d] = 0;
            }
        }
        Ok(())
    })?;
    Ok(out)
}

fn open_emd(path: &Path, channel: usize) -> Result<Image, String> {
    // open_streaming reads only the parts asked for (File::open reads the whole file).
    let f = hdf5_pure::File::open_streaming(path).map_err(err)?;
    let Ok(g) = f.group("Data/Image") else {
        return Err(if f.group("Data/SpectrumImage").is_ok() || f.group("Data/Spectrum").is_ok() {
            "spectrum only".into()
        } else {
            "no image in file".into()
        });
    };
    let uuids = g.groups().map_err(err)?;
    if uuids.is_empty() {
        return Err("no image in file".into());
    }
    let channel = channel.min(uuids.len() - 1);
    // Names Velox shows (iDPC, A-C, HAADF ...): display labels, keyed by the image's UUID.
    // The detector name alone is often the same for many images (all "DF-S").
    let labels = if uuids.len() > 1 { emd_labels(&f) } else { Default::default() };
    let mut found = Vec::with_capacity(uuids.len());
    let (mut scale, mut unit, mut timing) = (None, String::new(), ScanTiming::default());
    let mut facts = Facts::default();
    for (k, u) in uuids.iter().enumerate() {
        let (s, un, det, tm, kv) = emd_detector(&f, u);
        if k == channel {
            scale = s;
            unit = un;
            timing = tm;
        }
        // As the metadata reader gives them: the first image's beam energy that records one.
        facts.voltage_v = facts.voltage_v.or(kv);
        facts.detectors.extend(det.as_deref().map(str::trim).filter(|d| !d.is_empty()).map(str::to_string));
        found.push((labels.get(u.as_str()).cloned(), det));
    }
    facts.detectors.sort();
    facts.detectors.dedup();
    let channels = channel_names(found);
    let data_path = format!("Data/Image/{}/Data", uuids[channel]);
    let ds = f.dataset(&data_path).map_err(err)?;
    let shape = ds.shape().map_err(err)?;
    let side = |v: u64| usize::try_from(v).map_err(|_| format!("the file is damaged: it declares a shape of {shape:?}"));
    let (h, w, frames) = match shape.len() {
        3 => (side(shape[0])?, side(shape[1])?, side(shape[2])?),
        2 => (side(shape[0])?, side(shape[1])?, 1),
        _ => return Err(format!("unexpected shape {shape:?}")),
    };
    use hdf5_pure::DType as D;
    let px = match ds.dtype().map_err(err)? {
        D::U8 => Px::U8, D::I8 => Px::I8, D::U16 => Px::U16, D::I16 => Px::I16,
        D::U32 => Px::U32, D::I32 => Px::I32, D::F32 => Px::F32, D::F64 => Px::F64,
        D::Compound(_) => return Err("complex image".into()),
        d => return Err(format!("data type {d}")),
    };
    if !little_endian(&ds.datatype().map_err(err)?) {
        return Err("big-endian EMD data (not handled yet)".into());
    }
    // Every size below comes from the file, so each is checked before memory is asked for.
    let bytes = image_bytes(w, h, frames, px)?;
    let file_len = file_size(path)?;
    if bytes > file_len.saturating_mul(MOST_PER_FILE_BYTE) {
        return Err(too_large(w, h, frames));
    }
    // Compressed (e.g. written by HyperSpy or cropped elsewhere): decompress the whole dataset
    // once and read from memory. Slower to open, but the rest works the same.
    let compressed = !ds.filters().map_err(err)?.is_empty();
    // A compressed series: its first frame now, the rest from the file when asked for.
    let lazy = (compressed && frames > 1 && shape.len() == 3).then(|| Lazy { dataset: data_path.clone(), axis: 2 });
    let mem = if !compressed {
        None
    } else if let Some(l) = &lazy {
        Some(l.read(path, 0, 1, w, h, px.bytes())?)
    } else {
        if let Some(room) = crate::memory_room(0).filter(|r| bytes > *r) {
            return Err(format!("it needs {} of memory and {} is available", gb(bytes), gb(room)));
        }
        let m = read_raw_parallel(&ds).map_err(err)?;
        if (m.len() as u64) < bytes {
            return Err("the file holds fewer pixels than it declares".into());
        }
        Some(m)
    };
    let mut stack = None;
    let mut missing_tiles = 0;
    let in_memory = Layout::Contiguous { offset: 0, frame_stride: if lazy.is_some() { 1 } else { frames } };
    let layout = if mem.is_some() { in_memory } else { match ds.layout().map_err(err)? {
        hdf5_pure::Layout::Contiguous { address, .. } => {
            let offset = address.ok_or("no data written")?;
            if offset.checked_add(bytes).is_none_or(|end| end > file_len) {
                return Err("the file is shorter than its header says".into());
            }
            Layout::Contiguous { offset, frame_stride: frames }
        }
        hdf5_pure::Layout::Chunked { chunk_shape, .. } => {
            let chunk_side = |i: usize| chunk_shape.get(i).ok_or("the file is damaged: bad tile shape".to_string()).and_then(|v| side(*v));
            let (ch, cw) = (chunk_side(0)?, chunk_side(1)?);
            let cf = if shape.len() == 3 { chunk_side(2)? } else { 1 };
            // Each tile is read whole, so it must fit in the file.
            if image_bytes(cw, ch, cf, px)? > file_len {
                return Err("the file is damaged: a tile is larger than the file".into());
            }
            let all = ds.chunks().map_err(err)?;
            let inside = |c: &hdf5_pure::Chunk| {
                c.offset.len() >= 2 && c.offset[0] < h as u64 && c.offset[1] < w as u64 && c.offset.get(2).is_none_or(|f| *f < frames as u64)
            };
            if !all.iter().all(inside) {
                return Err("the file is damaged: a tile lies outside the image".into());
            }
            missing_tiles = h.div_ceil(ch).saturating_mul(w.div_ceil(cw)).saturating_mul(frames.div_ceil(cf)).saturating_sub(all.len());
            let cs = all
                .iter()
                .filter(|c| c.offset.len() < 3 || c.offset[2] == 0)
                .map(|c| (c.offset[0] as usize, c.offset[1] as usize, ch, cw, cf, c.address))
                .collect();
            if frames > 1 {
                stack = Some((
                    all.iter().map(|c| (c.offset[0] as usize, c.offset[1] as usize, c.offset.get(2).copied().unwrap_or(0) as usize, c.address)).collect(),
                    [ch, cw, cf],
                ));
            }
            Layout::Chunks(cs)
        }
        l => return Err(format!("layout {l:?}")),
    } };
    let file = open_pixels(path).map_err(err)?;
    let spectra = emd_spectra(&f);
    Ok(Image { w, h, frames, px, scale, unit, channels, channel, timing, missing_tiles, spectra, layout, stack, file, path: path.to_path_buf(), mem, lazy, facts: Some(facts) })
}

// ---------------------------------------------------------------- DM3 / DM4

fn open_dm(path: &Path, channel: usize) -> Result<Image, String> {
    use openreadout_em::dm::{DmDataset, DmHeader, ImageDataType as T};
    let file = open_pixels(path).map_err(err)?;
    let mut head = [0u8; 64];
    read_at(&file, 0, &mut head).map_err(err)?;
    let hd = DmHeader::parse(&head).ok_or("not a DM file")?;
    if !hd.little_endian {
        return Err("big-endian DM data (not handled yet)".into());
    }
    let ds = DmDataset::open(path).map_err(err)?;
    let ims: Vec<_> = ds.images().iter().filter(|i| !i.thumbnail && i.dimensions.len() >= 2).collect();
    if ims.is_empty() {
        return Err(if ds.images().iter().any(|i| !i.thumbnail && i.dimensions.len() == 1) { "spectrum only".into() } else { "no image in file".into() });
    }
    let channel = channel.min(ims.len() - 1);
    let channels = ims.iter().enumerate().map(|(k, i)| i.name.clone().filter(|n| !n.is_empty()).unwrap_or_else(|| format!("Image {}", k + 1))).collect();
    let im = ims[channel];
    let px = match im.data_type {
        T::Uint8 => Px::U8, T::Int8 => Px::I8, T::Uint16 => Px::U16, T::Int16 => Px::I16,
        T::Uint32 => Px::U32, T::Int32 => Px::I32, T::Float32 => Px::F32, T::Float64 => Px::F64,
        T::Complex8 | T::Complex16 | T::PackedComplex | T::PackedComplex8 | T::PackedComplex16 => return Err("complex image".into()),
        t => return Err(format!("DM data type {t:?}")),
    };
    let side = |v: u64| usize::try_from(v).map_err(|_| format!("the file is damaged: it declares a shape of {:?}", im.dimensions));
    let (w, h) = (side(im.dimensions[0])?, side(im.dimensions[1])?);
    let declared = im.dimensions[2..].iter().try_fold(1u64, |a, b| a.checked_mul(*b)).ok_or_else(|| format!("the file is damaged: it declares a shape of {:?}", im.dimensions))?;
    let plane = image_bytes(w, h, 1, px)?;
    // DM stores frames one after another: only those that fit in the file are ever read.
    let offset = im.data_offset.ok_or("no pixel data")?;
    let held = file_size(path)?.saturating_sub(offset) / plane;
    if held == 0 {
        return Err("the file is shorter than its header says".into());
    }
    if declared == 0 {
        return Err(format!("the file declares an empty image ({w} x {h} px, 0 frames)"));
    }
    let frames = side(declared.min(held))?;
    // DigiScan records its times in microseconds.
    let tags = ds.tags().group("ImageList").and_then(|l| l.children().get(im.list_index).copied());
    let tag = |name: &str| tags.and_then(|g| g.value(&format!("ImageTags.DigiScan.{name}"))).and_then(|v| v.as_f64().or(v.as_bool().map(|b| b as u8 as f64)));
    let dwell_s = ["Sample Time", "Pixel Time", "Dwell Time"].iter().find_map(|n| tag(n)).filter(|v| *v > 0.0).map(|v| v * 1e-6);
    let flyback_s = tag("Flyback").map(|v| v * 1e-6);
    let line_s = dwell_s.zip(flyback_s).map(|(d, f)| w as f64 * d + f);
    let timing = ScanTiming { dwell_s, flyback_s, line_s, line_sync: tag("Synchronize Lines").map(|v| v != 0.0) };
    let cal = dm_calibration(&im.calibrations, tags);
    // A file with no unit and no scale stays "not calibrated".
    let scale = if cal.x.unit.is_empty() { im.calibrations.first().and_then(|c| c.scale) } else { Some(cal.x.scale) };
    let unit = cal.x.unit;
    Ok(Image {
        w, h, frames, px,
        scale,
        unit,
        channels, channel, timing,
        missing_tiles: 0,
        // DM spectrum images aren't read yet.
        spectra: Vec::new(),
        // DM stores frames one after another (planar), so frame_stride is 1.
        layout: Layout::Contiguous { offset, frame_stride: 1 },
        stack: None,
        file,
        path: path.to_path_buf(),
        mem: None,
        lazy: None,
        facts: None,
    })
}

/// DM stacks can keep their real calibration in `ImageTags.plane info`, one entry per frame,
/// while the image's own calibration says 1 with no unit. In the files seen, only the first
/// entry has one. Returns the (y, x) axes; nothing if the frames disagree, because a single
/// scale would then be wrong for some of them.
fn plane_axes(image: &TagGroup) -> Option<(Cal, Cal)> {
    let Tag::Group(planes) = image.path("ImageTags.plane info")? else { return None };
    let axis = |p: &TagGroup, a: &str| -> Option<Cal> {
        let scale = p.value(&format!("calibration.{a}.scale"))?.as_f64().filter(|s| *s > 0.0 && s.is_finite())?;
        let unit = p.value(&format!("calibration.{a}.unit"))?.as_str()?.trim().to_string();
        let origin = p.value(&format!("calibration.{a}.origin")).and_then(|v| v.as_f64()).unwrap_or(0.0);
        (!unit.is_empty()).then(|| Cal { scale, offset: -origin * scale + 0.0, unit })
    };
    let same = |a: &Cal, b: &Cal| (a.scale - b.scale).abs() <= 1e-6 * a.scale && a.unit == b.unit;
    let mut found: Option<(Cal, Cal)> = None;
    for p in planes.children() {
        let Some((y, x)) = axis(p, "Y").zip(axis(p, "X")) else { continue };
        match &found {
            Some((fy, fx)) if !same(fy, &y) || !same(fx, &x) => return None,
            Some(_) => {}
            None => found = Some((y, x)),
        }
    }
    found
}

/// The calibration of a DM image: the one reading used by both the viewer and saved files.
/// `image` is the image's entry of `ImageList`.
pub(crate) fn dm_calibration(own: &[openreadout_em::dm::Calibration], image: Option<&TagGroup>) -> Calibration {
    let axis = |i: usize| -> Cal {
        let Some(c) = own.get(i) else { return Cal::default() };
        let scale = c.scale.unwrap_or(1.0);
        Cal { scale, offset: -c.origin.unwrap_or(0.0) * scale + 0.0, unit: c.units.trim().to_string() }
    };
    let (mut y, mut x) = (axis(1), axis(0));
    if x.unit.is_empty() && (x.scale - 1.0).abs() < 1e-9 {
        if let Some((py, px)) = image.and_then(plane_axes) {
            (y, x) = (py, px);
        }
    }
    Calibration { y, x, frame: axis(2) }
}

/// The calibration of a Velox image from its metadata, in the unit the file uses: the one
/// reading used by both the viewer and saved files.
pub(crate) fn emd_calibration(md: &serde_json::Value) -> Calibration {
    let num = |v: &serde_json::Value| v.as_str().and_then(|s| s.parse::<f64>().ok()).or(v.as_f64());
    let unit = md["BinaryResult"]["PixelUnitX"].as_str().unwrap_or("").to_string();
    let axis = |size: &str, offset: &str| -> Cal {
        match num(&md["BinaryResult"]["PixelSize"][size]) {
            Some(scale) => Cal { scale, offset: num(&md["BinaryResult"]["Offset"][offset]).unwrap_or(0.0), unit: unit.clone() },
            None => Cal::default(),
        }
    };
    Calibration { y: axis("height", "y"), x: axis("width", "x"), frame: Cal::default() }
}

// ---------------------------------------------------------------- pixels

fn decode_into(px: Px, src: &[u8], stride: usize, out: &mut [f32]) {
    macro_rules! go {
        ($b:expr, $f:expr) => {{
            let step = $b * stride;
            for (o, c) in out.iter_mut().zip(src.chunks_exact(step)) {
                *o = $f(c[..$b].try_into().unwrap());
            }
        }};
    }
    match px {
        Px::U8 => go!(1, |b: [u8; 1]| b[0] as f32),
        Px::I8 => go!(1, |b: [u8; 1]| b[0] as i8 as f32),
        Px::U16 => go!(2, |b| u16::from_le_bytes(b) as f32),
        Px::I16 => go!(2, |b| i16::from_le_bytes(b) as f32),
        Px::U32 => go!(4, |b| u32::from_le_bytes(b) as f32),
        Px::I32 => go!(4, |b| i32::from_le_bytes(b) as f32),
        Px::F32 => go!(4, f32::from_le_bytes),
        Px::F64 => go!(8, |b| f64::from_le_bytes(b) as f32),
    }
}

/// Left free when a save takes a large block of memory, for the rest of the program.
const MEMORY_MARGIN: u64 = 512 << 20;

fn gb(b: u64) -> String {
    format!("{:.1} GB", b as f64 / (1u64 << 30) as f64)
}

/// A zeroed buffer of `size` bytes, or a message if it won't fit. `room` is the memory available,
/// if known. Asking in a way that can fail matters: a plain allocation that fails ends the
/// whole program.
fn buffer(size: Option<usize>, room: Option<u64>) -> Result<Vec<u8>, String> {
    let size = size.ok_or("the image is too large to hold in memory")?;
    if let Some(r) = room {
        if size as u64 > r.saturating_sub(MEMORY_MARGIN) {
            return Err(format!("it needs {} of memory and {} is available", gb(size as u64), gb(r)));
        }
    }
    let mut v = Vec::new();
    v.try_reserve_exact(size).map_err(|_| format!("it needs {} of memory, which is not available", gb(size as u64)))?;
    v.resize(size, 0);
    Ok(v)
}

/// Which frame of another channel goes with frame `f` of this one. A single image goes with every
/// frame. A shorter series has no frame for this moment, and using its last one would mix
/// different times, so that is an error.
pub(crate) fn channel_frame(frames: usize, f: usize) -> Result<usize, String> {
    match frames.max(1) {
        1 => Ok(0),
        n if f < n => Ok(f),
        n => Err(format!("another channel of the file has only {n} frames")),
    }
}

/// A zeroed buffer of `n` values for reading an image into, or a message if it won't fit. A plain
/// allocation that fails would end the whole program.
fn floats(n: usize) -> Result<Vec<f32>, String> {
    let size = n.checked_mul(4).ok_or("the image is too large to hold in memory")?;
    if let Some(room) = crate::memory_room(0).filter(|r| size as u64 > *r) {
        return Err(format!("it needs {} of memory and {} is available", gb(size as u64), gb(room)));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    // Zeroed by the system as pages are first touched, not by a pass over them here (5 ms for
    // 64 MB on a Ryzen 9 9950X).
    let layout = std::alloc::Layout::array::<f32>(n).map_err(|_| "the image is too large to hold in memory".to_string())?;
    // SAFETY: the layout is not empty (n > 0).
    let p = unsafe { std::alloc::alloc_zeroed(layout) } as *mut f32;
    if p.is_null() {
        return Err(format!("it needs {} of memory, which is not available", gb(size as u64)));
    }
    // SAFETY: allocated by the global allocator with the layout of n f32s, all zero, which is a
    // valid f32.
    Ok(unsafe { Vec::from_raw_parts(p, n, n) })
}

impl Image {
    /// Every pixel was read when the file was opened (compressed files, TIFFs decoded whole, a 4D
    /// file's first image): reading them again costs nothing more, and opening it again costs it
    /// all again.
    pub fn read_at_open(&self) -> bool {
        self.mem.is_some() && self.lazy.is_none()
    }

    /// Read bytes of the pixel data: from the file, or from memory for compressed files.
    fn read(&self, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
        match &self.mem {
            Some(m) => {
                let a = off as usize;
                let src = m.get(a..a + buf.len()).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "data shorter than its shape"))?;
                buf.copy_from_slice(src);
                Ok(())
            }
            None => read_at(&self.file, off, buf),
        }
    }

    /// One row of frame 0 as f32.
    pub fn row(&self, y: usize, out: &mut [f32], buf: &mut Vec<u8>) -> Result<(), String> {
        let b = self.px.bytes();
        match &self.layout {
            Layout::Contiguous { offset, frame_stride } => {
                let n = self.w * frame_stride * b;
                buf.resize(n, 0);
                self.read(offset + (y * n) as u64, buf).map_err(err)?;
                decode_into(self.px, buf, *frame_stride, &mut out[..self.w]);
            }
            Layout::Chunks(cs) => {
                // A tile the file never wrote reads as 0, not as whatever the last row held.
                out[..self.w].fill(0.0);
                for &(y0, x0, ch, cw, cf, addr) in cs {
                    if y < y0 || y >= y0 + ch {
                        continue;
                    }
                    let cols = cw.min(self.w - x0);
                    let n = cols * cf * b;
                    buf.resize(n, 0);
                    self.read(addr + (((y - y0) * cw * cf) * b) as u64, buf).map_err(err)?;
                    decode_into(self.px, buf, cf, &mut out[x0..x0 + cols]);
                }
            }
        }
        Ok(())
    }

    /// Visit frame 0 in blocks of whole rows, with as few large reads as the layout allows:
    /// `f(first_row, rows_as_f32)`. Memory stays bounded (blocks of about 8 MB of file data).
    pub fn for_rows(&self, mut f: impl FnMut(usize, &[f32])) -> Result<(), String> {
        let (w, h, b) = (self.w, self.h, self.px.bytes());
        let mut vals: Vec<f32> = Vec::new();
        let mut buf: Vec<u8> = Vec::new();
        match &self.layout {
            Layout::Contiguous { offset, frame_stride } => {
                let row_bytes = w * frame_stride * b;
                let rows_per = ((8 << 20) / row_bytes.max(1)).clamp(1, h);
                buf.resize(rows_per * row_bytes, 0);
                vals.resize(rows_per * w, 0.0);
                let mut y = 0;
                while y < h {
                    let n = rows_per.min(h - y);
                    self.read(offset + (y * row_bytes) as u64, &mut buf[..n * row_bytes]).map_err(err)?;
                    decode_into(self.px, &buf[..n * row_bytes], *frame_stride, &mut vals[..n * w]);
                    f(y, &vals[..n * w]);
                    y += n;
                }
            }
            Layout::Chunks(cs) => {
                let full_rows = cs.iter().all(|c| c.1 == 0 && c.3 >= w && c.4 == 1);
                if full_rows {
                    let mut cs = cs.clone();
                    cs.sort_by_key(|c| c.0);
                    for (y0, _, ch, cw, _, addr) in cs {
                        let rows = ch.min(h - y0);
                        buf.resize(rows * cw * b, 0);
                        self.read(addr, &mut buf).map_err(err)?;
                        vals.resize(rows * w, 0.0);
                        for r in 0..rows {
                            decode_into(self.px, &buf[r * cw * b..(r * cw + w) * b], 1, &mut vals[r * w..(r + 1) * w]);
                        }
                        f(y0, &vals);
                    }
                } else {
                    vals.resize(w, 0.0);
                    for y in 0..h {
                        self.row(y, &mut vals, &mut buf)?;
                        f(y, &vals);
                    }
                }
            }
        }
        Ok(())
    }

    /// Frame 0 of a plain layout into `img`, in blocks of about 4 MB of the file, each decoded on
    /// every core as it arrives. On Windows the blocks are read at once through up to four
    /// handles (a 4096 px DM4 from the file cache: 18 to 6 ms on a Ryzen 9 9950X; from disk 28-34
    /// to 17 ms); elsewhere one thread reads while the others decode, as reading on every core
    /// was slower from a Mac's disk.
    fn frame_blocks(&self, offset: u64, img: &mut [f32]) -> Result<(), String> {
        use rayon::prelude::*;
        let (w, h, b) = (self.w, self.h, self.px.bytes());
        let row_bytes = w * b;
        let rows = ((4 << 20) / row_bytes.max(1)).clamp(1, h.max(1));
        let decode = |buf: &[u8], out: &mut [f32]| {
            let part = (out.len() / w.max(1)).div_ceil(rayon::current_num_threads().max(1)).max(1);
            buf.par_chunks(part * row_bytes).zip(out.par_chunks_mut(part * w)).for_each(|(s, o)| decode_into(self.px, s, 1, o));
        };
        #[cfg(windows)]
        {
            let blocks = h.div_ceil(rows);
            let extra: Vec<File> = if blocks > 4 { (0..3).filter_map(|_| open_pixels(&self.path).ok()).collect() } else { Vec::new() };
            let handles: Vec<&File> = std::iter::once(&self.file).chain(extra.iter()).collect();
            return img.par_chunks_mut(rows * w).enumerate().try_for_each_init(Vec::new, |buf: &mut Vec<u8>, (k, out)| {
                buf.resize(out.len() / w.max(1) * row_bytes, 0);
                read_at(handles[k % handles.len()], offset + (k * rows * row_bytes) as u64, buf).map_err(err)?;
                decode(buf, out);
                Ok(())
            });
        }
        #[cfg(not(windows))]
        {
            let (mut cur, mut next) = (vec![0u8; rows * row_bytes], vec![0u8; rows * row_bytes]);
            read_at(&self.file, offset, &mut cur[..rows.min(h) * row_bytes]).map_err(err)?;
            let mut y = 0;
            while y < h {
                let n = rows.min(h - y);
                let (y1, n1) = (y + n, rows.min(h - (y + n)));
                let (out, src) = (&mut img[y * w..(y + n) * w], &cur[..n * row_bytes]);
                let (read, ()) = rayon::join(|| if n1 > 0 { read_at(&self.file, offset + (y1 * row_bytes) as u64, &mut next[..n1 * row_bytes]) } else { Ok(()) }, || decode(src, out));
                read.map_err(err)?;
                std::mem::swap(&mut cur, &mut next);
                y = y1;
            }
            Ok(())
        }
    }

    /// Frame 0 of a file in tiles of whole rows (Velox's usual layout) into `img`: the tiles read
    /// and decoded on every core, on Windows through up to four handles. A 4096 px EMD from the
    /// file cache: 12 to 5 ms on a Ryzen 9 9950X. False, with nothing read, for other tilings.
    fn frame_tiles(&self, cs: &[(usize, usize, usize, usize, usize, u64)], img: &mut [f32]) -> Result<bool, String> {
        use rayon::prelude::*;
        let (w, h, b) = (self.w, self.h, self.px.bytes());
        if cs.len() < 2 || !cs.iter().all(|c| c.1 == 0 && c.3 >= w && c.4 == 1) {
            return Ok(false);
        }
        let mut cs = cs.to_vec();
        cs.sort_by_key(|c| c.0);
        // Each tile's rows, cut from the image in order; tiles that overlap or leave a gap are
        // left to the plain read.
        let mut parts = Vec::with_capacity(cs.len());
        let mut rest = &mut img[..];
        let mut at = 0;
        for &(y0, _, ch, cw, _, addr) in &cs {
            if y0 != at || y0 >= h {
                return Ok(false);
            }
            let rows = ch.min(h - y0);
            let (part, more) = std::mem::take(&mut rest).split_at_mut(rows * w);
            parts.push((part, cw, addr));
            rest = more;
            at = y0 + rows;
        }
        if at != h {
            return Ok(false);
        }
        #[cfg(windows)]
        let extra: Vec<File> = if parts.len() > 4 && w * h * b > (16 << 20) { (0..3).filter_map(|_| open_pixels(&self.path).ok()).collect() } else { Vec::new() };
        #[cfg(not(windows))]
        let extra: Vec<File> = Vec::new();
        let handles: Vec<&File> = std::iter::once(&self.file).chain(extra.iter()).collect();
        parts.into_par_iter().enumerate().try_for_each_init(Vec::new, |buf: &mut Vec<u8>, (k, (out, cw, addr))| {
            let rows = out.len() / w.max(1);
            buf.resize(rows * cw * b, 0);
            read_at(handles[k % handles.len()], addr, buf).map_err(err)?;
            for (r, o) in out.chunks_exact_mut(w).enumerate() {
                decode_into(self.px, &buf[r * cw * b..(r * cw + w) * b], 1, o);
            }
            Ok::<(), String>(())
        })?;
        Ok(true)
    }

    /// Frame 0 as f32, row-major.
    pub fn frame(&self) -> Result<Vec<f32>, String> {
        let mut img = floats(self.w * self.h)?;
        self.frame_into(&mut img)?;
        Ok(img)
    }

    /// Frame 0 into `img` (`w * h`).
    fn frame_into(&self, img: &mut [f32]) -> Result<(), String> {
        let w = self.w;
        if let (Layout::Contiguous { offset, frame_stride: 1 }, None) = (&self.layout, &self.mem) {
            return self.frame_blocks(*offset, img);
        }
        if let (Layout::Chunks(cs), None) = (&self.layout, &self.mem) {
            if self.frame_tiles(cs, img)? {
                return Ok(());
            }
        }
        self.for_rows(|y, rows| img[y * w..y * w + rows.len()].copy_from_slice(rows))
    }

    /// Every frame in the file's own pixel type, frame after frame, as little-endian bytes.
    /// `held`: bytes the same job already holds. Too large for the memory is an error.
    pub fn raw_frames(&self, held: u64) -> Result<Vec<u8>, String> {
        let (w, h, n, b) = (self.w, self.h, self.frames.max(1), self.px.bytes());
        let plane = w * h;
        let size = w.checked_mul(h).and_then(|p| p.checked_mul(n)).and_then(|p| p.checked_mul(b));
        if let Some(l) = &self.lazy {
            if let (Some(sz), Some(room)) = (size, crate::memory_room(held)) {
                if sz as u64 > room {
                    return Err(format!("it needs {} of memory and {} is available", gb(sz as u64), gb(room)));
                }
            }
            return l.read(&self.path, 0, n, w, h, b);
        }
        let mut out = buffer(size, crate::memory_room(held))?;
        match (&self.layout, &self.stack) {
            (Layout::Contiguous { offset, frame_stride: 1 }, _) => self.read(*offset, &mut out).map_err(err)?,
            (Layout::Contiguous { offset, frame_stride }, _) => {
                // Velox keeps the frames of each pixel together.
                let fs = *frame_stride;
                let row_bytes = w * fs * b;
                let rows_per = ((16 << 20) / row_bytes.max(1)).clamp(1, h);
                let mut buf = vec![0u8; rows_per * row_bytes];
                let mut y = 0;
                while y < h {
                    let r = rows_per.min(h - y);
                    self.read(offset + (y * row_bytes) as u64, &mut buf[..r * row_bytes]).map_err(err)?;
                    for (i, px) in buf[..r * row_bytes].chunks_exact(fs * b).enumerate() {
                        let o = y * w + i;
                        for f in 0..n {
                            out[(f * plane + o) * b..(f * plane + o + 1) * b].copy_from_slice(&px[f * b..(f + 1) * b]);
                        }
                    }
                    y += r;
                }
            }
            (Layout::Chunks(_), Some((chunks, [ch, cw, cf]))) => {
                // Tiles on every core, a tile of one frame copied a row at a time: a 320-frame
                // 512 px Velox series 190 to 25 ms (one at a time, value by value).
                use rayon::prelude::*;
                let (ch, cw, cf) = (*ch, *cw, *cf);
                struct Out(*mut u8);
                // SAFETY: each tile writes its own rows of its own frames, which no other writes.
                unsafe impl Sync for Out {}
                let at = Out(out.as_mut_ptr());
                let at = &at;
                let tile = ch * cw * cf * b;
                let one = |buf: &mut Vec<u8>, &(y0, x0, f0, addr): &(usize, usize, usize, u64)| -> Result<(), String> {
                    buf.resize(tile, 0);
                    self.read(addr, buf).map_err(err)?;
                    let cols = cw.min(w - x0);
                    for r in 0..ch.min(h - y0) {
                        for j in 0..cf.min(n - f0) {
                            let o = ((f0 + j) * plane + (y0 + r) * w + x0) * b;
                            // SAFETY: inside `out` (the tile is inside the image), and this tile's alone.
                            let dst = unsafe { std::slice::from_raw_parts_mut(at.0.add(o), cols * b) };
                            if cf == 1 {
                                dst.copy_from_slice(&buf[r * cw * b..(r * cw + cols) * b]);
                            } else {
                                for x in 0..cols {
                                    let s = (r * cw + x) * cf + j;
                                    dst[x * b..(x + 1) * b].copy_from_slice(&buf[s * b..(s + 1) * b]);
                                }
                            }
                        }
                    }
                    Ok(())
                };
                if tile > 32 << 20 {
                    let mut buf = Vec::new();
                    chunks.iter().try_for_each(|c| one(&mut buf, c))?;
                } else {
                    chunks.par_iter().try_for_each_init(Vec::new, one)?;
                }
            }
            (Layout::Chunks(cs), None) => {
                for &(y0, x0, ch, cw, cf, addr) in cs {
                    let mut buf = vec![0u8; ch * cw * cf * b];
                    self.read(addr, &mut buf).map_err(err)?;
                    for r in 0..ch.min(h - y0) {
                        for x in 0..cw.min(w - x0) {
                            let o = (y0 + r) * w + x0 + x;
                            let s = (r * cw + x) * cf;
                            out[o * b..(o + 1) * b].copy_from_slice(&buf[s * b..(s + 1) * b]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// The first `n` frames, frame after frame (frame-major), as f32.
    pub fn frames_up_to(&self, n: usize) -> Result<Vec<f32>, String> {
        self.frames_range(0, n.clamp(1, self.frames.max(1)))
    }

    /// `n` frames starting at `first`, frame after frame (frame-major), as f32. Velox interleaves
    /// frames per pixel (rows, cols, frames), so frames are pulled apart while reading; DM stores
    /// them one after another.
    pub fn frames_range(&self, first: usize, n: usize) -> Result<Vec<f32>, String> {
        let mut out = floats(self.w * self.h * n)?;
        self.frames_into(first, n, &mut out)?;
        Ok(out)
    }

    /// As [`Image::frames_range`], into `out` (`n` frames long): a series read in pieces goes
    /// straight to its place, not into a piece of its own first and then copied.
    pub fn frames_into(&self, first: usize, n: usize, out: &mut [f32]) -> Result<(), String> {
        let total = self.frames.max(1);
        if n == 0 || first + n > total {
            return Err(format!("frames {first} to {} asked for, the image has {total}", first + n));
        }
        if out.len() != self.w * self.h * n {
            return Err(format!("{} values for {n} frames of {} x {}", out.len(), self.w, self.h));
        }
        if first == 0 && n == 1 {
            return self.frame_into(out);
        }
        let (w, h, b) = (self.w, self.h, self.px.bytes());
        let plane = w * h;
        if let Some(l) = &self.lazy {
            let raw = l.read(&self.path, first, n, w, h, b)?;
            decode_into(self.px, &raw, 1, out);
            return Ok(());
        }
        match (&self.layout, &self.stack) {
            (Layout::Contiguous { offset, frame_stride: 1 }, _) => {
                // Planar (DM): one big read per frame.
                let mut buf = vec![0u8; plane * b];
                for f in 0..n {
                    self.read(offset + ((first + f) * plane * b) as u64, &mut buf).map_err(err)?;
                    decode_into(self.px, &buf, 1, &mut out[f * plane..(f + 1) * plane]);
                }
            }
            (Layout::Contiguous { offset, frame_stride }, _) => {
                // Interleaved (Velox, contiguous): slabs of rows holding all frames.
                let fs = *frame_stride;
                let row_bytes = w * fs * b;
                let rows_per = ((16 << 20) / row_bytes.max(1)).clamp(1, h);
                let mut buf = vec![0u8; rows_per * row_bytes];
                let mut vals = vec![0f32; rows_per * w * fs];
                let mut y = 0;
                while y < h {
                    let r = rows_per.min(h - y);
                    self.read(offset + (y * row_bytes) as u64, &mut buf[..r * row_bytes]).map_err(err)?;
                    decode_into(self.px, &buf[..r * row_bytes], 1, &mut vals[..r * w * fs]);
                    for (i, px) in vals[..r * w * fs].chunks_exact(fs).enumerate() {
                        let o = y * w + i;
                        for f in 0..n {
                            out[f * plane + o] = px[first + f];
                        }
                    }
                    y += r;
                }
            }
            (Layout::Chunks(_), Some((chunks, [ch, cw, cf]))) => {
                use rayon::prelude::*;
                let (ch, cw, cf) = (*ch, *cw, *cf);
                struct Out(*mut f32);
                // SAFETY: each tile writes its own rows of its own frames, which no other writes.
                unsafe impl Sync for Out {}
                let at = Out(out.as_mut_ptr());
                let at = &at;
                // Tiles read on every core, each row copied whole where a tile holds one frame
                // (Velox's series): 100 frames of 1024 px took 79-119 ms a value at a time, 6-14.
                // Each core holds a tile as read and as numbers, so tiles over 32 MB go one at a time.
                let tile = ch * cw * cf;
                let new = || (vec![0u8; tile * b], vec![0f32; tile]);
                let one = |(buf, vals): &mut (Vec<u8>, Vec<f32>), &(y0, x0, f0, addr): &(usize, usize, usize, u64)| -> Result<(), String> {
                    if f0 >= first + n || f0 + cf <= first {
                        return Ok(());
                    }
                    self.read(addr, buf).map_err(err)?;
                    decode_into(self.px, buf, 1, vals);
                    let (from, to) = (f0.max(first), (f0 + cf).min(first + n).min(total));
                    let cols = cw.min(w - x0);
                    for r in 0..ch.min(h - y0) {
                        for t in from..to {
                            // SAFETY: inside `out` (the tile is inside the image), and this tile's alone.
                            let dst = unsafe { std::slice::from_raw_parts_mut(at.0.add((t - first) * plane + (y0 + r) * w + x0), cols) };
                            if cf == 1 {
                                dst.copy_from_slice(&vals[r * cw..r * cw + cols]);
                            } else {
                                for (x, d) in dst.iter_mut().enumerate() {
                                    *d = vals[(r * cw + x) * cf + (t - f0)];
                                }
                            }
                        }
                    }
                    Ok(())
                };
                if tile * (b + 4) > 32 << 20 {
                    let mut bufs = new();
                    chunks.iter().try_for_each(|c| one(&mut bufs, c))?;
                } else {
                    chunks.par_iter().try_for_each_init(new, one)?;
                }
            }
            _ => return self.frame_into(&mut out[..plane]),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_names_come_from_either_velox_layout() {
        let old = serde_json::json!({"dataPath": "/Data/Image/abc", "display": {"label": "iDPC"}});
        assert_eq!(display_entry(&old, |_| None), Some(("abc".into(), "iDPC".into())));
        let new = serde_json::json!({"title": "Ref DF-S", "data": "/SharedProperties/ImageSeriesDataReference/r1"});
        let follow = |p: &str| (p == "/SharedProperties/ImageSeriesDataReference/r1").then(|| serde_json::json!({"dataPath": "/Data/Image/def", "frameIndex": 0}));
        assert_eq!(display_entry(&new, follow), Some(("def".into(), "Ref DF-S".into())));
        // A colour mix shows no single image.
        assert_eq!(display_entry(&serde_json::json!({"title": "ColorMix", "settings": "/x"}), follow), None);
    }

    #[test]
    fn dpc_images_are_named_by_how_they_were_made() {
        let s = serde_json::json!({"integrationMode": "true", "enableFilter": "true", "dataPath": "/Data/Image/f", "unfilteredDataPath": "/Data/Image/u"});
        assert_eq!(operation_names("SurfaceReconstructionOperation", &s), [("u".to_string(), "iDPC".to_string()), ("f".to_string(), "Filtered iDPC".to_string())]);
        let s = serde_json::json!({"integrationMode": "false", "enableFilter": "false", "dataPath": "/Data/Image/d"});
        assert_eq!(operation_names("SurfaceReconstructionOperation", &s), [("d".to_string(), "dDPC".to_string())]);
        let m = |i: &str| serde_json::json!({"dataPath": "/Data/Image/m", "outputs": [{"inputIndex": i}]});
        assert_eq!(operation_names("MathematicsOperation", &m("0")), [("m".to_string(), "A-C".to_string())]);
        assert_eq!(operation_names("MathematicsOperation", &m("1")), [("m".to_string(), "B-D".to_string())]);
        assert!(operation_names("MathematicsOperation", &m("7")).is_empty());
    }

    #[test]
    fn channels_never_share_a_name() {
        let s = |x: &str| Some(x.to_string());
        let names = channel_names(vec![(s("C"), s("Zebra")), (s("C"), s("UltraX")), (s("HAADF"), s("HAADF")), (None, s("DF-S")), (None, s("DF-S")), (None, None)]);
        assert_eq!(names, ["C (Zebra)", "C (UltraX)", "HAADF", "DF-S 1", "DF-S 2", "Image 6"]);
        // Same label and same detector: numbered.
        let names = channel_names(vec![(s("A"), s("D")), (s("A"), s("D"))]);
        assert_eq!(names, ["A (D) 1", "A (D) 2"]);
    }

    #[test]
    fn impossible_image_sizes_are_refused() {
        assert_eq!(image_bytes(4, 3, 2, Px::U16), Ok(48));
        for (w, h, f) in [(0, 8, 1), (8, 0, 1), (8, 8, 0)] {
            assert!(image_bytes(w, h, f, Px::U16).unwrap_err().contains("empty"));
        }
        for (w, h, f) in [(1 << 33, 1 << 33, 1), (usize::MAX, 2, 1), (1 << 40, 1 << 20, 1 << 10), (1 << 31, 1 << 31, 1 << 3)] {
            assert!(image_bytes(w, h, f, Px::F64).unwrap_err().contains("damaged"), "{w} {h} {f}");
        }
    }

    #[test]
    fn big_endian_pixels_are_not_read_as_little_endian() {
        use hdf5_pure::{Datatype, DatatypeByteOrder as O, FixedPointType};
        let int = |size: u32, order| Datatype::FixedPoint(FixedPointType::builder().size(size).byte_order(order).signed(false).bit_offset(0).bit_precision(size as u16 * 8).build().unwrap());
        assert!(little_endian(&int(2, O::LittleEndian)));
        assert!(!little_endian(&int(2, O::BigEndian)));
        // A single byte has no order.
        assert!(little_endian(&int(1, O::BigEndian)));
    }

    #[test]
    fn only_small_entries_are_read_as_text() {
        assert!(small_text(&[]) && small_text(&[60_000]) && small_text(&[1000, 1]));
        assert!(!small_text(&[1 << 40]) && !small_text(&[u64::MAX, u64::MAX]));
    }

    #[test]
    fn a_save_too_large_for_memory_is_refused() {
        assert_eq!(buffer(Some(16), Some(1 << 40)).unwrap(), vec![0u8; 16]);
        assert_eq!(buffer(Some(16), None).unwrap().len(), 16);
        let e = buffer(Some(4 << 30), Some(2 << 30)).unwrap_err();
        assert_eq!(e, "it needs 4.0 GB of memory and 2.0 GB is available");
        // The margin stays free.
        assert!(buffer(Some(1024), Some(MEMORY_MARGIN)).is_err());
        // Sizes no allocator can give, and sizes that overflow.
        assert!(buffer(Some(1 << 62), None).is_err());
        assert!(buffer(None, None).is_err());
    }
}
