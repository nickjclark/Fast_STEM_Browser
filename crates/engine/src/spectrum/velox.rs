//! Velox EMD: what a file holds, and where each EELS cube lives. No cube data is read here.
//!
//! A cube's `Data` is `(x, energy, y)`, stored as one chunk per scan row. Energy calibration
//! comes from `AcquisitionMetadata`. Sizes in the file are checked against the file's real
//! length before any are used.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hdf5_pure::DType;
use serde_json::Value;

use super::{EnergyAxis, Result, SpectrumError as E};
use crate::reader::Px;
use crate::reader::velox::{Velox, display_labels, json_column, json_columns, num};

const EELS_GROUP: &str = "Data/EelsSpectrumImage";
/// Pixel sizes from two sources count as the same within this fraction.
const SAME_SIZE: f64 = 0.01;

pub(super) fn read_exact_at(f: &File, mut off: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = f.seek_read(buf, off)?;
        #[cfg(unix)]
        let n = f.read_at(buf, off)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        off += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// Whether low-loss (the window holds 0 eV) or core-loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossKind {
    LowLoss,
    CoreLoss,
}

impl LossKind {
    pub fn name(self) -> &'static str {
        match self {
            LossKind::LowLoss => "LowLoss",
            LossKind::CoreLoss => "CoreLoss",
        }
    }
}

/// Where the pixel size came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpatialSource {
    /// The cube's own scan area and the full field of view.
    ScanArea,
    /// The image recorded alongside the spectra.
    MatchingImage,
    /// Full field of view over the cube's size. Correct only if the scan covered the whole field.
    FieldOfView,
    /// The file gives no size: the axes count pixels.
    None,
}

/// Size of a scan pixel.
#[derive(Clone, Debug, PartialEq)]
pub struct Spatial {
    pub dx: f64,
    pub dy: f64,
    /// "nm", or "px" when not calibrated.
    pub unit: String,
    pub source: SpatialSource,
    /// What `velox_emd.py` reports: full field of view over the cube's size. It differs from
    /// `dx`/`dy` when the spectrum image covers only part of the field.
    pub field_over_size: Option<[f64; 2]>,
}

/// Acquisition facts from the file. `None` where it doesn't record one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Acquisition {
    pub detector: Option<String>,
    pub beam_kv: Option<f64>,
    pub collection_mrad: Option<f64>,
    /// Detector exposure per spectrum, in seconds.
    pub exposure_s: Option<f64>,
    /// Scan dwell time per pixel, in seconds, when the cube records one.
    pub dwell_s: Option<f64>,
    /// Stored conversion to counts: `counts = raw * scale + offset`. Values returned by this
    /// module are raw, as in `velox_emd.py`.
    pub intensity_scale: Option<f64>,
    pub intensity_offset: Option<f64>,
    /// How many energy ranges were recorded together.
    pub energy_ranges: Option<u64>,
}

/// The cube's location in the file.
pub(super) struct Store {
    /// Handles to the file, each reading thread using one: on Windows reads through one handle
    /// take turns, whatever the number of threads.
    pub files: Vec<File>,
    /// File offset of each scan row. `None`: the row was never written and reads as zero.
    pub rows: Vec<Option<u64>>,
    pub px: Px,
    pub ne: usize,
}

impl Store {
    pub fn spectrum_bytes(&self) -> usize {
        self.ne * self.px.bytes()
    }

    /// Read `w` spectra of scan row `y` from column `x`.
    pub fn read(&self, y: usize, x: usize, w: usize, out: &mut [u8]) -> Result<()> {
        debug_assert_eq!(out.len(), w * self.spectrum_bytes());
        match self.rows[y] {
            None => out.fill(0),
            Some(a) => read_exact_at(&self.files[rayon::current_thread_index().unwrap_or(0) % self.files.len()], a + (x * self.spectrum_bytes()) as u64, out).map_err(|e| {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    E::Damaged("the file ended early while reading it".into())
                } else {
                    E::Unreadable(e.to_string())
                }
            })?,
        }
        Ok(())
    }
}

/// One EELS spectrum image.
pub struct EelsSignal {
    pub id: String,
    /// "<file> EELS LowLoss [-78,1171]eV", the title `velox_emd.py` gives.
    pub title: String,
    pub kind: LossKind,
    pub nx: usize,
    pub ny: usize,
    pub ne: usize,
    pub px: Px,
    pub energy: EnergyAxis,
    pub spatial: Spatial,
    pub acquisition: Acquisition,
    /// Scan rows the file never wrote (a stopped acquisition). They read as zero.
    pub missing_rows: usize,
    /// Things the user should know about this cube, in plain words.
    pub notes: Vec<String>,
    /// The decoded `Metadata` record, for anything not picked out above.
    pub metadata: Arc<Value>,
    pub(super) store: Store,
}

/// One image stored in the file.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageInfo {
    pub id: String,
    /// The name Velox shows, or the detector.
    pub name: String,
    pub detector: Option<String>,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    /// `None`: a pixel type this module can't read.
    pub px: Option<Px>,
    /// Pixel size [x, y] in metres.
    pub pixel_size_m: Option<[f64; 2]>,
    /// Scanned part of the field: left, top, right, bottom, each 0 to 1.
    pub scan_area: Option<[f64; 4]>,
    pub dwell_s: Option<f64>,
    /// A detector image recorded at the same time as the spectra, pixel for pixel.
    pub simultaneous: bool,
}

/// EDS content found next to or instead of EELS. It is detected and named, not read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EdsContent {
    pub spectrum_images: usize,
    pub streams: usize,
    pub spectra: usize,
}

impl EdsContent {
    pub fn any(&self) -> bool {
        self.spectrum_images + self.streams + self.spectra > 0
    }

    pub fn describe(&self) -> String {
        let plural = |n: usize, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
        let mut p = Vec::new();
        if self.spectrum_images > 0 {
            p.push(plural(self.spectrum_images, "spectrum image", "spectrum images"));
        }
        if self.streams > 0 {
            p.push(plural(self.streams, "detector stream", "detector streams"));
        }
        if self.spectra > 0 {
            p.push(plural(self.spectra, "spectrum", "spectra"));
        }
        p.join(", ")
    }
}

/// What a Velox file holds.
pub struct SpectrumFile {
    pub path: PathBuf,
    /// Size of the file in bytes.
    pub file_size: u64,
    /// The EELS cubes, lowest energy first.
    pub signals: Vec<EelsSignal>,
    pub images: Vec<ImageInfo>,
    /// EDS data in the file. It is not read.
    pub eds: EdsContent,
}

impl SpectrumFile {
    /// One line per spectrum image, in plain words, for the Info section: what it is, its scan
    /// size, its energy range and channels. EDS is mentioned, since it isn't read yet.
    pub fn summary(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .signals
            .iter()
            .map(|s| {
                let kind = match s.kind {
                    LossKind::LowLoss => "EELS low-loss",
                    LossKind::CoreLoss => "EELS core-loss",
                };
                let e = &s.energy;
                let range = if e.calibrated {
                    format!("{:.0} to {:.0} {}, {} channels of {} {}", e.offset, e.end(), e.unit, e.channels, round3(e.dispersion), e.unit)
                } else {
                    format!("{} channels, energy not calibrated", e.channels)
                };
                let missing = if s.missing_rows > 0 { format!(", {} scan rows missing", s.missing_rows) } else { String::new() };
                format!("{kind}: {} × {} px, {range}{missing}", s.nx, s.ny)
            })
            .collect();
        if self.eds.any() {
            out.push(format!("EDS: {} (not supported)", self.eds.describe()));
        }
        out
    }
}

/// A number to three significant figures, without trailing zeros.
fn round3(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{v}");
    }
    let digits = (2 - v.abs().log10().floor() as i32).max(0) as usize;
    let s = format!("{v:.digits$}");
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

/// Open a Velox file and describe its spectrum images, without reading the cubes.
/// An online-only file is refused unopened.
pub fn open(path: &Path) -> Result<SpectrumFile> {
    let len = checked(path)?;
    // The HDF5 parser meets damaged files here first: a crash in it is that file's error.
    let run = std::panic::AssertUnwindSafe(|| {
        let h = crate::reader::open_hdf5(path).map_err(|e| E::Damaged(format!("its structure could not be read ({e})")))?;
        parse(&h, path, len, true)
    });
    std::panic::catch_unwind(run).unwrap_or_else(|_| Err(E::Damaged("its internal structure could not be read".into())))
}

/// The file's length, once it is known to be a whole HDF5 file of a kind that can hold
/// spectrum images, and not online-only.
fn checked(path: &Path) -> Result<u64> {
    let info = std::fs::metadata(path).map_err(|e| E::Unreadable(e.to_string()))?;
    if crate::listing::online_only(&info) {
        return Err(E::OnlineOnly);
    }
    if !crate::formats::of(path).is_some_and(|f| f.spectra()) {
        return Err(E::NotEmd);
    }
    let file = File::open(path).map_err(|e| E::Unreadable(e.to_string()))?;
    let len = info.len();
    check_complete(&file, len)?;
    Ok(len)
}

/// The Info section's lines for a file's spectrum images, or why they can't be read; nothing for
/// a file without any. `opened` is the file already opened as HDF5, or why it couldn't be (`None`
/// for a crash while opening). Without it, the file is opened here.
pub(crate) fn info_lines(path: &Path, opened: Option<std::result::Result<&hdf5_pure::File, Option<String>>>) -> Vec<String> {
    let r = match opened {
        None => open(path).map(|f| f.summary()),
        Some(h) => checked(path).and_then(|len| {
            let h = match h {
                Ok(h) => h,
                Err(Some(e)) => return Err(E::Damaged(format!("its structure could not be read ({e})"))),
                Err(None) => return Err(E::Damaged("its internal structure could not be read".into())),
            };
            // Only described: no handles are kept for reading the cubes.
            let run = std::panic::AssertUnwindSafe(|| parse(h, path, len, false).map(|f| f.summary()));
            std::panic::catch_unwind(run).unwrap_or_else(|_| Err(E::Damaged("its internal structure could not be read".into())))
        }),
    };
    match r {
        Ok(lines) => lines,
        Err(E::NotEmd | E::NoSpectrumImage | E::OnlineOnly) => Vec::new(),
        Err(E::EdsOnly(what)) => vec![format!("EDS: {what} (not supported)")],
        Err(e) => vec![format!("Spectrum data: {e}")],
    }
}

/// The end of the data the HDF5 superblock declares.
fn declared_end(head: &[u8]) -> Option<u64> {
    let version = *head.get(8)?;
    let (size_at, eof_base) = match version {
        0 => (13, 24),
        1 => (13, 28),
        2 | 3 => (9, 12),
        _ => return None,
    };
    let o = *head.get(size_at)? as usize;
    if !matches!(o, 2 | 4 | 8) {
        return None;
    }
    let at = eof_base + 2 * o;
    let b = head.get(at..at + o)?;
    let mut v = [0u8; 8];
    v[..o].copy_from_slice(b);
    // All ones means "undefined" in HDF5.
    (b.iter().any(|&c| c != 0xFF)).then(|| u64::from_le_bytes(v))
}

/// Refuse a file that isn't HDF5 or is shorter than its header declares.
fn check_complete(file: &File, len: u64) -> Result<()> {
    const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
    let mut head = [0u8; 128];
    let mut at = 0u64;
    loop {
        // The signature is at 0, or at 512, 1024, 2048... after a user block.
        if at >= len {
            return Err(E::Damaged("it is not an HDF5 file".into()));
        }
        let n = (len - at).min(head.len() as u64) as usize;
        read_exact_at(file, at, &mut head[..n]).map_err(|e| E::Unreadable(e.to_string()))?;
        if n >= 8 && &head[..8] == SIGNATURE {
            let need = declared_end(&head[..n]).ok_or_else(|| E::Damaged("its header could not be read".into()))?;
            if need > len {
                return Err(E::Truncated { have: len, need });
            }
            return Ok(());
        }
        at = if at == 0 { 512 } else { at * 2 };
    }
}

fn px_of(d: &DType) -> Option<Px> {
    Some(match d {
        DType::U8 => Px::U8,
        DType::I8 => Px::I8,
        DType::U16 => Px::U16,
        DType::I16 => Px::I16,
        DType::U32 => Px::U32,
        DType::I32 => Px::I32,
        DType::F32 => Px::F32,
        DType::F64 => Px::F64,
        _ => return None,
    })
}

fn scan_area(meta: &Value) -> Option<[f64; 4]> {
    let a = &meta["Scan"]["ScanArea"];
    let v = [num(&a["left"])?, num(&a["top"])?, num(&a["right"])?, num(&a["bottom"])?];
    (v[2] > v[0] && v[3] > v[1]).then_some(v)
}

fn read_images(h: &hdf5_pure::File) -> Vec<ImageInfo> {
    let Ok(g) = h.group("Data/Image") else { return Vec::new() };
    let labels = display_labels(h);
    let mut out = Vec::new();
    for id in g.groups().unwrap_or_default() {
        let Ok(ds) = h.dataset(&format!("Data/Image/{id}/Data")) else { continue };
        let Ok(shape) = ds.shape() else { continue };
        let (height, width, frames) = match shape.as_slice() {
            [h, w] => (*h as usize, *w as usize, 1),
            [h, w, f] => (*h as usize, *w as usize, *f as usize),
            _ => continue,
        };
        let meta = json_column(h, &format!("Data/Image/{id}/Metadata"), 0).unwrap_or(Value::Null);
        let vx = Velox::of_emd(&meta);
        let detector = vx.detector;
        // Each axis Velox gives a size for has its unit; one it doesn't has none.
        let (x, y) = (&vx.cal.x, &vx.cal.y);
        let pixel_size_m = (x.unit == "m" && y.unit == "m").then_some([x.scale, y.scale]).filter(|p| p[0] > 0.0 && p[1] > 0.0);
        let name = labels.get(&id).cloned().or_else(|| detector.clone()).unwrap_or_else(|| "Image".to_string());
        let px = ds.dtype().ok().as_ref().and_then(px_of);
        out.push(ImageInfo { name, detector, width, height, frames, px, pixel_size_m, scan_area: scan_area(&meta), dwell_s: num(&meta["Scan"]["DwellTime"]), simultaneous: false, id });
    }
    out
}

fn eds_content(h: &hdf5_pure::File) -> EdsContent {
    let count = |p: &str| h.group(p).ok().and_then(|g| g.groups().ok()).map_or(0, |g| g.len());
    EdsContent { spectrum_images: count("Data/SpectrumImage"), streams: count("Data/SpectrumStream"), spectra: count("Data/Spectrum") }
}

/// What the file holds. With `handles`, the file is opened again for reading each cube.
fn parse(h: &hdf5_pure::File, path: &Path, len: u64, handles: bool) -> Result<SpectrumFile> {
    let eds = eds_content(h);
    let cube_ids = h.group(EELS_GROUP).ok().and_then(|g| g.groups().ok()).unwrap_or_default();
    if cube_ids.is_empty() {
        return Err(if eds.any() { E::EdsOnly(eds.describe()) } else { E::NoSpectrumImage });
    }
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut images = read_images(h);
    let mut parsed = Vec::with_capacity(cube_ids.len());
    for id in &cube_ids {
        parsed.push(parse_cube(h, path, id, &stem, len, handles)?);
    }
    // An overview image can have the same size as the spectrum image, so size alone isn't
    // enough: the dwell time must match too. Where the cube doesn't record its dwell, all its
    // energy ranges are exposed within one dwell, so that is about the sum of their exposures.
    let exposure: f64 = parsed.iter().filter_map(|s: &EelsSignal| s.acquisition.exposure_s).sum();
    for im in &mut images {
        let is_float = matches!(im.px, Some(Px::F32 | Px::F64));
        im.simultaneous = !is_float
            && im.dwell_s.is_some_and(|d| {
                parsed.iter().any(|s| {
                    s.nx == im.width
                        && s.ny == im.height
                        && match s.acquisition.dwell_s {
                            Some(c) => (d - c).abs() <= SAME_SIZE * c,
                            None => exposure > 0.0 && d >= 0.5 * exposure && d <= 2.0 * exposure,
                        }
                })
            });
    }
    for s in &mut parsed {
        calibrate(s, &images);
    }
    parsed.sort_by(|a, b| a.energy.offset.total_cmp(&b.energy.offset));
    Ok(SpectrumFile { path: path.to_path_buf(), file_size: len, signals: parsed, images, eds })
}

/// Choose the pixel size, from the best evidence the file holds.
fn calibrate(s: &mut EelsSignal, images: &[ImageInfo]) {
    let m = s.metadata.clone();
    let fov = &m["Optics"]["FullScanFieldOfView"];
    let (fx, fy) = (num(&fov["x"]).filter(|v| *v > 0.0), num(&fov["y"]).filter(|v| *v > 0.0));
    let (nx, ny) = (s.nx as f64, s.ny as f64);
    let field_over_size = fx.zip(fy).map(|(x, y)| [x / nx * 1e9, y / ny * 1e9]);
    let from_area = fx.zip(fy).zip(scan_area(&m)).map(|((x, y), a)| [x * (a[2] - a[0]) / nx * 1e9, y * (a[3] - a[1]) / ny * 1e9]);
    let matching: Vec<[f64; 2]> =
        images.iter().filter(|i| i.simultaneous && i.width == s.nx && i.height == s.ny).filter_map(|i| i.pixel_size_m).map(|p| [p[0] * 1e9, p[1] * 1e9]).collect();
    let same = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() <= SAME_SIZE * b[0] && (a[1] - b[1]).abs() <= SAME_SIZE * b[1];
    let from_image = matching.first().copied().filter(|&f| matching.iter().all(|&p| same(p, f)));
    if let (Some(a), Some(i)) = (from_area, from_image) {
        if !same(a, i) {
            s.notes.push(format!("The scan area gives a {:.4} nm pixel but the image recorded alongside gives {:.4} nm.", a[0], i[0]));
        }
    }
    let (size, source) = match (from_area, from_image, field_over_size) {
        (Some(a), _, _) => (a, SpatialSource::ScanArea),
        (None, Some(i), _) => (i, SpatialSource::MatchingImage),
        (None, None, Some(f)) => {
            s.notes.push("The pixel size assumes the scan covered the whole field of view: the file doesn't say which part it covered.".into());
            (f, SpatialSource::FieldOfView)
        }
        (None, None, None) => {
            s.notes.push("The file gives no pixel size, so the scan axes count pixels.".into());
            ([1.0, 1.0], SpatialSource::None)
        }
    };
    let unit = if source == SpatialSource::None { "px" } else { "nm" };
    s.spatial = Spatial { dx: size[0], dy: size[1], unit: unit.to_string(), source, field_over_size };
}

fn parse_cube(h: &hdf5_pure::File, path: &Path, id: &str, stem: &str, len: u64, handles: bool) -> Result<EelsSignal> {
    let data_path = format!("{EELS_GROUP}/{id}/Data");
    let ds = h.dataset(&data_path).map_err(|_| E::Damaged("an EELS cube has no data".into()))?;
    let shape = ds.shape().map_err(|e| E::Damaged(e.to_string()))?;
    let [nx, ne, ny] = shape.as_slice() else {
        return Err(E::Unsupported(format!("expected a 3-D EELS cube, this one has shape {shape:?}")));
    };
    let (nx, ne, ny) = (*nx, *ne, *ny);
    if nx == 0 || ne == 0 || ny == 0 {
        return Err(E::Damaged("an EELS cube is empty".into()));
    }
    let dtype = ds.dtype().map_err(|e| E::Damaged(e.to_string()))?;
    let px = px_of(&dtype).ok_or_else(|| E::Unsupported(format!("data type {dtype}")))?;
    let row_bytes = ne.checked_mul(px.bytes() as u64).and_then(|s| s.checked_mul(nx));
    let total = row_bytes.and_then(|r| r.checked_mul(ny));
    let (Some(row_bytes), Some(total)) = (row_bytes, total) else {
        return Err(E::Damaged(format!("the cube's declared size {nx} x {ne} x {ny} is impossible")));
    };
    if !ds.filters().map_err(|e| E::Damaged(e.to_string()))?.is_empty() {
        return Err(E::Unsupported("the cube is compressed".into()));
    }
    if total > len {
        return Err(E::Damaged(format!("the cube declares {} of data but the whole file is {}", super::size_text(total), super::size_text(len))));
    }
    let chunked_by_row = matches!(ds.layout(), Ok(hdf5_pure::Layout::Chunked { ref chunk_shape, .. }) if chunk_shape.as_slice() == [nx, ne, 1]);
    if !chunked_by_row {
        return Err(E::Unsupported("the cube isn't stored one scan row per chunk, as Velox writes it".into()));
    }
    let (nx, ne, ny) = (nx as usize, ne as usize, ny as usize);
    let mut rows: Vec<Option<u64>> = vec![None; ny];
    for c in ds.chunks().map_err(|e| E::Damaged(format!("the cube's chunk table could not be read ({e})")))? {
        let [0, 0, y] = c.offset.as_slice() else {
            return Err(E::Damaged("a scan row is stored at an unexpected position".into()));
        };
        let y = *y as usize;
        if y >= ny || c.storage_size != row_bytes {
            return Err(E::Damaged("a scan row doesn't match the cube's size".into()));
        }
        if c.address.checked_add(row_bytes).is_none_or(|e| e > len) {
            return Err(E::Truncated { have: len, need: c.address.saturating_add(row_bytes) });
        }
        rows[y] = Some(c.address);
    }
    let missing_rows = rows.iter().filter(|r| r.is_none()).count();
    if missing_rows == ny {
        return Err(E::Damaged("the cube has no recorded data".into()));
    }

    let acq_path = format!("{EELS_GROUP}/{id}/AcquisitionMetadata");
    let acq_doc = json_column(h, &acq_path, 0).ok_or_else(|| E::Damaged("the cube's acquisition record could not be read".into()))?;
    let acq = &acq_doc["Data"];
    let meta = Arc::new(json_column(h, &format!("{EELS_GROUP}/{id}/Metadata"), 0).unwrap_or(Value::Null));

    let mut notes = Vec::new();
    if missing_rows > 0 {
        notes.push(format!("{missing_rows} of {ny} scan rows were never recorded and read as zero."));
    }
    let (disp, off) = (num(&acq["dispersion"]), num(&acq["offset"]));
    let calibrated = disp.is_some_and(|d| d > 0.0) && off.is_some();
    if !calibrated {
        notes.push("The file gives no usable energy calibration, so the energy axis counts channels.".into());
    }
    let (dispersion, offset) = if calibrated { (disp.unwrap_or(1.0), off.unwrap_or(0.0)) } else { (1.0, 0.0) };
    // The axis is stored per scan row: check it doesn't change during the scan.
    let columns = json_columns(h, &acq_path);
    for c in [columns / 2, columns.saturating_sub(1)] {
        if c == 0 {
            continue;
        }
        if let Some(v) = json_column(h, &acq_path, c) {
            let (d, o) = (num(&v["Data"]["dispersion"]), num(&v["Data"]["offset"]));
            if d != disp || o != off {
                notes.push("The energy calibration changes between scan rows; the first row's is used.".into());
                break;
            }
        }
    }
    let unit = if calibrated { "eV" } else { "channel" };
    let energy = EnergyAxis { offset, dispersion, unit: unit.to_string(), channels: ne, calibrated };
    let kind = if offset <= 0.0 && 0.0 <= energy.end() { LossKind::LowLoss } else { LossKind::CoreLoss };
    let title = format!("{stem} EELS {} [{:.0},{:.0}]eV", kind.name(), offset, energy.end());
    let cp = &meta["CustomProperties"];
    let vx = Velox::of_emd(&meta);
    let acquisition = Acquisition {
        detector: vx.detector,
        beam_kv: vx.voltage_v.map(|v| v / 1000.0),
        collection_mrad: num(&cp["EnergyFilter.CollectionAngleRange.End"]["value"]).map(|v| v * 1000.0),
        exposure_s: num(&acq["exposureTime"]),
        dwell_s: num(&meta["Scan"]["DwellTime"]),
        intensity_scale: num(&acq["intensityScale"]),
        intensity_offset: num(&acq["intensityOffset"]),
        energy_ranges: num(&cp["AnalyticalDetector[EELS].EnergyRangeCount"]["value"]).map(|v| v as u64),
    };
    let files = if handles {
        let file = File::open(path).map_err(|e| E::Unreadable(e.to_string()))?;
        // More handles on Windows only: elsewhere one is read from by every thread at once.
        let more = if cfg!(windows) { 3 } else { 0 };
        std::iter::once(file).chain((0..more).filter_map(|_| File::open(path).ok())).collect()
    } else {
        Vec::new()
    };
    let store = Store { files, rows, px, ne };
    let spatial = Spatial { dx: 1.0, dy: 1.0, unit: "px".into(), source: SpatialSource::None, field_over_size: None };
    Ok(EelsSignal { id: id.to_string(), title, kind, nx, ny, ne, px, energy, spatial, acquisition, missing_rows, notes, metadata: meta, store })
}

impl SpectrumFile {
    /// The first frame of a stored image, `height` rows of `width` values.
    pub fn read_image(&self, index: usize) -> Result<Vec<f32>> {
        let im = self.images.get(index).ok_or_else(|| E::Invalid("no such image".into()))?;
        let px = im.px.ok_or_else(|| E::Unsupported("this image's pixel type".into()))?;
        let bytes = (im.width as u64).checked_mul(im.height as u64).and_then(|n| n.checked_mul(px.bytes() as u64));
        if bytes.is_none_or(|b| b > self.file_size) {
            return Err(E::Damaged("an image declares more data than the file holds".into()));
        }
        let run = std::panic::AssertUnwindSafe(|| -> Result<Vec<u8>> {
            let h = hdf5_pure::File::open_streaming(&self.path).map_err(|e| E::Damaged(e.to_string()))?;
            let ds = h.dataset(&format!("Data/Image/{}/Data", im.id)).map_err(|e| E::Damaged(e.to_string()))?;
            if !ds.filters().map_err(|e| E::Damaged(e.to_string()))?.is_empty() {
                return Err(E::Unsupported("the image is compressed".into()));
            }
            let (w, rows) = (im.width as u64, im.height as u64);
            let shape = ds.shape().map_err(|e| E::Damaged(e.to_string()))?;
            let raw = if shape.len() == 3 { ds.read_raw_region(&[0, 0, 0], &[rows, w, 1]) } else { ds.read_raw_region(&[0, 0], &[rows, w]) };
            raw.map_err(|e| E::Damaged(e.to_string()))
        });
        let raw = std::panic::catch_unwind(run).unwrap_or_else(|_| Err(E::Damaged("an image could not be read".into())))?;
        let mut out = vec![0.0f32; im.width * im.height];
        if raw.len() != out.len() * px.bytes() {
            return Err(E::Damaged("an image is the wrong size".into()));
        }
        super::access::to_f32(px, &raw, &mut out);
        Ok(out)
    }
}
