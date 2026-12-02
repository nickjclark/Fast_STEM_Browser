//! 4D-STEM: a diffraction pattern at every scan position. The data is far larger than an image
//! (one MoS2 scan here is 254 x 255 patterns of 515 x 515, 17 GB), so it is never read whole:
//! frames are read one at a time, and the scan images come from one pass over all of them,
//! spread over every core.
//!
//! Read so far:
//! - HyperSpy and pyxem files (`.hspy`, `.hdf5`, `.h5`) whose signal has two navigation and two
//!   signal axes, with each frame stored as it is or compressed with deflate (and shuffle).
//! - Merlin `.mib` files of assembled frames (`U08`, `U16`, `U32`): each frame is a text header
//!   and big-endian pixels. The scan's shape isn't in the file. Each header has the frame's time:
//!   a row ends where the time to the next frame is much longer (the beam flying back), and the
//!   frame before that gap, which also collects counts during the flyback, is left out. Frames
//!   before the first regular row are left out too. Without such gaps, the scan is taken as
//!   square when the number of frames is a square, else one row.

use std::path::Path;

use rayon::prelude::*;

pub mod com;
pub mod session;
mod full;
pub mod packed;
pub mod prep;
pub mod profile;
pub mod reduce;
pub mod ssb;

pub use full::{FullParts, Packed};

use crate::task::Stop;
use crate::reader::{Px, hspy};

/// One axis's step and unit, e.g. 0.04 "nm" or 0.25 "mrad". The unit is empty when the file
/// gives none.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub size: f64,
    pub unit: String,
}

/// A 4D-STEM data set, open for reading.
pub struct Cube {
    /// Scan rows and columns.
    pub scan: [usize; 2],
    /// Detector rows and columns: the size of each diffraction pattern.
    pub det: [usize; 2],
    pub px: Px,
    /// Scan step (along x) and pattern pixel size, if the file gives them.
    pub scan_step: Option<Step>,
    pub det_step: Option<Step>,
    /// Pattern pixels to leave out, as the file marks them (pyxem's `data/mask`: the Merlin's
    /// cross and hot pixels).
    pub mask: Option<Vec<bool>>,
    /// The frames come from a Merlin Quad (2 x 2 chips), whose pixels along the chips' inner
    /// edges, a cross through the middle, are wider than the rest.
    pub quad: bool,
    data: Data,
    frames: Frames,
}

/// Where a 4D file's bytes are read from: through file handles, and on Windows, once the file is
/// to be read over and over ([`Cube::map_now`]), from a map of it.
///
/// On Windows each core gets a handle of its own, opened the first time it reads (a thumbnail
/// reads on one or two): reads through one handle wait for each other. A map is quicker for a
/// second pass and later ones (the 17 GB MIB: 1.3 s against 4.4), but making it and the first
/// touch of each page cost more than reading (1.0 s to map, the first pass 5.7 s, a hold 3.8 s
/// against 2.3), and most files are read once, to hold them. A map is made only on an internal
/// disk: a part that can no longer be read (the share dropped, the drive pulled out, the file
/// cut short by another program) ends the program, where a read only gives an error. On Mac and
/// Linux reading is as quick from the system's file cache, and nothing is mapped.
struct Data {
    first: std::fs::File,
    more: Vec<std::sync::OnceLock<Option<std::fs::File>>>,
    path: std::path::PathBuf,
    len: u64,
    /// `Some` where the file may be mapped; the map once made (`None` inside if that failed).
    map: Option<std::sync::OnceLock<Option<memmap2::Mmap>>>,
}

/// Test switch: read through file handles even from a local disk, to time and test that way.
static HANDLES_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_handles_only(on: bool) {
    HANDLES_ONLY.store(on, std::sync::atomic::Ordering::Relaxed);
}

impl Data {
    /// The file read through handles, to be mapped later where that is safe.
    fn open(path: &Path) -> Result<Data, String> {
        let n = if cfg!(windows) { std::thread::available_parallelism().map_or(4, |v| v.get()).min(64) } else { 1 };
        let first = crate::reader::open_pixels(path).map_err(err)?;
        let len = first.metadata().map_err(err)?.len();
        let map = (!HANDLES_ONLY.load(std::sync::atomic::Ordering::Relaxed) && mapped_safely(path)).then(std::sync::OnceLock::new);
        Ok(Data { first, more: (1..n).map(|_| std::sync::OnceLock::new()).collect(), path: path.to_path_buf(), len, map })
    }

    /// Map the file now, where that is safe: it is about to be read over and over.
    fn map_now(&self) {
        if let Some(m) = &self.map {
            m.get_or_init(|| {
                let f = std::fs::File::open(&self.path).ok()?;
                // Safe while nothing else writes to the file; a microscope file isn't changed once
                // written.
                unsafe { memmap2::Mmap::map(&f) }.ok().filter(|m| m.len() as u64 == self.len)
            });
        }
    }

    fn mapped(&self) -> Option<&memmap2::Mmap> {
        self.map.as_ref().and_then(|m| m.get()).and_then(|m| m.as_ref())
    }

    /// `size` bytes of the file from `at`: from the map, or read into `buf`.
    fn bytes<'a>(&'a self, at: u64, size: u64, buf: &'a mut Vec<u8>) -> Result<&'a [u8], String> {
        let end = at.checked_add(size).filter(|e| *e <= self.len).ok_or("the file is shorter than its header says")?;
        if let Some(m) = self.mapped() {
            return Ok(&m[at as usize..end as usize]);
        }
        let k = rayon::current_thread_index().unwrap_or(0) % (self.more.len() + 1);
        let f = match k {
            0 => &self.first,
            k => self.more[k - 1].get_or_init(|| crate::reader::open_pixels(&self.path).ok()).as_ref().unwrap_or(&self.first),
        };
        buf.resize(size as usize, 0);
        crate::reader::read_at(f, at, buf).map_err(|e| format!("can't read the file: {e}"))?;
        Ok(buf)
    }
}

/// Whether the file can be mapped into memory with no risk of a read that can't be answered: on
/// Windows, a file all there on an internal disk (not a share, a USB or other removable drive,
/// or a cloud placeholder that would be downloaded on reading). Links are followed first: a
/// folder on C: can lead to a share.
#[cfg(windows)]
fn mapped_safely(path: &Path) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Component, Prefix};
    const DRIVE_FIXED: u32 = 3;
    let Ok(real) = std::fs::canonicalize(path) else { return false };
    let Some(Component::Prefix(p)) = real.components().next() else { return false };
    // A share (\\server\share) is never an internal disk.
    let (Prefix::Disk(d) | Prefix::VerbatimDisk(d)) = p.kind() else { return false };
    if std::fs::metadata(path).is_ok_and(|m| crate::listing::online_only(&m)) {
        return false;
    }
    let root: Vec<u16> = std::ffi::OsString::from(format!("{}:\\", d as char)).encode_wide().chain(Some(0)).collect();
    // USB disks and SSDs count as fixed: their bus says what they are.
    unsafe { windows_sys::Win32::Storage::FileSystem::GetDriveTypeW(root.as_ptr()) == DRIVE_FIXED && internal_disk(d as char) }
}

/// Whether drive `letter` is a disk that can't go away while a file on it is mapped, asked of the
/// drive itself: on an internal bus (SATA, ATA, NVMe, SAS, SCSI, RAID, Storage Spaces), with
/// neither removable media nor a device that can be hot-plugged. Everything else is read through
/// file handles: USB, FireWire, memory cards, iSCSI, Fibre Channel, a virtual disk (its file may be
/// on a share or a stick), and a Thunderbolt or USB4 enclosure, which reports NVMe but is
/// hot-plugged. Only USB and the like were ruled out before, and the viewer ended when such a disk
/// went away. False when it can't be told.
#[cfg(windows)]
fn internal_disk(letter: char) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{BusTypeAta, BusTypeNvme, BusTypeRAID, BusTypeSas, BusTypeSata, BusTypeScsi, BusTypeSpaces, CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING};
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::{IOCTL_STORAGE_GET_HOTPLUG_INFO, IOCTL_STORAGE_QUERY_PROPERTY, PropertyStandardQuery, STORAGE_HOTPLUG_INFO, STORAGE_PROPERTY_QUERY, StorageDeviceProperty};
    let name: Vec<u16> = format!("\\\\.\\{letter}:").encode_utf16().chain(Some(0)).collect();
    // SAFETY: plain calls on a handle opened and closed here, into buffers sized here.
    unsafe {
        let h = CreateFileW(name.as_ptr(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut());
        if h == INVALID_HANDLE_VALUE {
            return false;
        }
        let query = STORAGE_PROPERTY_QUERY { PropertyId: StorageDeviceProperty, QueryType: PropertyStandardQuery, AdditionalParameters: [0] };
        let mut buf = [0u8; 512];
        let mut got = 0u32;
        let ok = DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, (&query as *const STORAGE_PROPERTY_QUERY).cast(), std::mem::size_of::<STORAGE_PROPERTY_QUERY>() as u32, buf.as_mut_ptr().cast(), buf.len() as u32, &mut got, std::ptr::null_mut());
        let mut hot: STORAGE_HOTPLUG_INFO = std::mem::zeroed();
        let mut got_hot = 0u32;
        let ok_hot = DeviceIoControl(h, IOCTL_STORAGE_GET_HOTPLUG_INFO, std::ptr::null(), 0, (&mut hot as *mut STORAGE_HOTPLUG_INFO).cast(), std::mem::size_of::<STORAGE_HOTPLUG_INFO>() as u32, &mut got_hot, std::ptr::null_mut());
        CloseHandle(h);
        // STORAGE_DEVICE_DESCRIPTOR: RemovableMedia at byte 10, BusType at bytes 28 to 31.
        if ok == 0 || got < 32 {
            return false;
        }
        let bus = i32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]);
        let internal_bus = [BusTypeSata, BusTypeAta, BusTypeNvme, BusTypeSas, BusTypeScsi, BusTypeRAID, BusTypeSpaces].contains(&bus);
        // A device that can't say whether it can be unplugged counts as one that can.
        let stays = ok_hot != 0 && !hot.MediaRemovable && !hot.MediaHotplug && !hot.DeviceHotplug;
        buf[10] == 0 && internal_bus && stays
    }
}

#[cfg(not(windows))]
fn mapped_safely(_: &Path) -> bool {
    false
}

/// Where each frame's bytes are.
enum Frames {
    /// One HDF5 chunk per frame, in scan order: its address and stored size, and the filters to
    /// undo (shuffle, then deflate, as applied on writing).
    Chunks { at: Vec<(u64, u64)>, deflate: bool, shuffle: bool },
    /// Frames one after another: the first frame's pixels at `first`, the next `stride` bytes
    /// on. Pixels big-endian when `big`. Scan row `y` starts at frame `skip + y * row` of the
    /// file.
    Strided { first: u64, stride: u64, big: bool, skip: usize, row: usize },
    /// Every frame already in memory as 32-bit floats, little-endian, one after another (a
    /// NumPy file in Fortran order or of 64-bit integers, put in order when opened).
    Memory(Vec<u8>),
}

/// What one pass over every frame gives.
pub struct Pass {
    /// One scan image per detector, row-major, scan rows x columns.
    pub images: Vec<Vec<f32>>,
    /// The mean pattern, detector rows x columns.
    pub mean: Vec<f32>,
}

/// A virtual detector: the detector pixels it collects, each with its weight.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Detector {
    pub pixels: Vec<(u32, f32)>,
}

impl Detector {
    /// The same detector without the pixels `mask` leaves out (hot pixels, a Merlin Quad's cross).
    pub fn without(mut self, mask: Option<&[bool]>) -> Self {
        if let Some(m) = mask {
            self.pixels.retain(|(i, _)| !m.get(*i as usize).copied().unwrap_or(false));
        }
        self
    }

    /// Every pixel whose centre is at least `r0` and less than `r1` pixels from (`cx`, `cy`):
    /// a disc (bright field) when `r0` is 0, a ring (annular dark field) otherwise.
    pub fn ring(det: [usize; 2], cx: f64, cy: f64, r0: f64, r1: f64) -> Self {
        let (h, w) = (det[0], det[1]);
        let mut pixels = Vec::new();
        let (y0, y1) = (((cy - r1).floor().max(0.0)) as usize, ((cy + r1).ceil().max(0.0) as usize).min(h));
        let (x0, x1) = (((cx - r1).floor().max(0.0)) as usize, ((cx + r1).ceil().max(0.0) as usize).min(w));
        for y in y0..y1 {
            for x in x0..x1 {
                let d = (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy);
                if d >= r0 && d < r1 {
                    pixels.push(((y * w + x) as u32, 1.0));
                }
            }
        }
        Detector { pixels }
    }
}

impl Cube {
    /// A file of frames one after another from byte `first`, scan row after scan row, each
    /// pattern's pixels row after row, most significant byte first when `big` (a NumPy file).
    pub(crate) fn of_frames(path: &Path, scan: [usize; 2], det: [usize; 2], px: Px, first: u64, big: bool) -> Result<Cube, String> {
        let stride = (det[0] * det[1] * px.bytes()) as u64;
        let data = Data::open(path)?;
        if first + stride * (scan[0] * scan[1]) as u64 > data.len {
            return Err("the file is shorter than its header says".into());
        }
        Ok(Cube { scan, det, px, scan_step: None, det_step: None, mask: None, quad: false, data, frames: Frames::Strided { first, stride, big, skip: 0, row: scan[1] } })
    }

    /// Frames already read into memory: `values` holds each pattern after the last, scan row after
    /// scan row. The file stays open, as for every 4D file.
    pub(crate) fn of_values(path: &Path, scan: [usize; 2], det: [usize; 2], values: Vec<f32>) -> Result<Cube, String> {
        if values.len() != scan[0] * scan[1] * det[0] * det[1] {
            return Err("the frames don't fill the scan".into());
        }
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Cube { scan, det, px: Px::F32, scan_step: None, det_step: None, mask: None, quad: false, data: Data::open(path)?, frames: Frames::Memory(bytes) })
    }

    /// Read through a memory map (an internal disk on Windows, once [`Cube::map_now`]), not file
    /// handles.
    pub fn mapped(&self) -> bool {
        self.data.mapped().is_some()
    }

    /// Map the file, where that is safe and helps (Windows, an internal disk): it is about to be
    /// read over and over. See [`Data`].
    pub fn map_now(&self) {
        self.data.map_now();
    }

    pub fn frames(&self) -> usize {
        self.scan[0] * self.scan[1]
    }

    /// Read a file of frames one after another as a scan of `rows` x `cols` from frame `skip`,
    /// every row `cols` frames long. Files of chunks keep their own shape.
    pub fn set_scan(&mut self, rows: usize, cols: usize, skip: usize) {
        if let Frames::Strided { skip: s, row, .. } = &mut self.frames {
            (*s, *row) = (skip, cols);
            self.scan = [rows, cols];
        }
    }

    /// The mask on patterns binned `bin` x `bin`: the file's, and if `cross` is given, the rows
    /// and columns within `cross` pixels of the pattern's middle (the Merlin Quad's cross; 1
    /// takes the two middle rows and columns). A binned pixel is left out if any pixel in it is.
    pub fn mask_binned(&self, bin: usize, cross: Option<usize>) -> Option<Vec<bool>> {
        if self.mask.is_none() && cross.is_none_or(|c| c == 0) {
            return None;
        }
        let bin = bin.max(1);
        let (h, w) = (self.det[0], self.det[1]);
        let (dh, dw) = (h / bin, w / bin);
        let in_cross = |v: usize, side: usize| cross.is_some_and(|c| c > 0 && v + c >= side / 2 && v < side / 2 + c);
        let mut out = vec![false; dh * dw];
        for y in 0..dh * bin {
            for x in 0..dw * bin {
                if self.mask.as_ref().is_some_and(|m| m[y * w + x]) || in_cross(y, h) || in_cross(x, w) {
                    out[(y / bin) * dw + x / bin] = true;
                }
            }
        }
        Some(out)
    }

    /// Frames `i` to `i + k` (as many of them as are in `i`'s scan row) in one read, where they
    /// lie one after another in the file in their own byte order: the bytes, how many frames, and
    /// the distance between frames. `None` for anything else, or when the read fails (each frame
    /// is then read by itself, and any it can't read is counted).
    fn raw_run<'a>(&'a self, i: usize, k: usize, buf: &'a mut Vec<u8>) -> Option<(&'a [u8], usize, usize)> {
        let Frames::Strided { first, stride, big, skip, row } = &self.frames else { return None };
        let sw = self.scan[1].max(1);
        let k = k.min(sw - i % sw).min(self.frames().saturating_sub(i));
        if k < 2 || *big && self.px.bytes() > 1 {
            return None;
        }
        let n = (self.det[0] * self.det[1] * self.px.bytes()) as u64;
        let f = skip + (i / sw) * row + i % sw;
        let len = (k as u64 - 1) * stride + n;
        let bytes = self.data.bytes(first + f as u64 * stride, len, buf).ok()?;
        Some((bytes, k, *stride as usize))
    }

    /// The pixel bytes of frame `i` (scan row-major), little-endian, filters undone: straight from
    /// the file's map when they can be, else in `raw` (with `stored` for the bytes as stored).
    /// Reusing the buffers matters: 32 cores each allocating a megabyte a frame wait for one
    /// another in the allocator.
    fn raw<'a>(&'a self, i: usize, raw: &'a mut Vec<u8>, stored: &'a mut Vec<u8>, inflater: &mut flate2::Decompress) -> Result<&'a [u8], String> {
        let n = self.det[0] * self.det[1] * self.px.bytes();
        Ok(match &self.frames {
            Frames::Chunks { at, deflate, shuffle } => {
                let (addr, size) = *at.get(i).ok_or("no such frame")?;
                let stored = self.data.bytes(addr, size, stored)?;
                if *deflate {
                    raw.resize(n, 0);
                    inflater.reset(true);
                    let r = inflater.decompress(stored, raw, flate2::FlushDecompress::Finish).map_err(|e| format!("can't decompress frame {i}: {e}"))?;
                    if inflater.total_out() < n as u64 || r == flate2::Status::BufError {
                        return Err(format!("frame {i} holds {} bytes, not {n}", inflater.total_out()));
                    }
                } else {
                    if stored.len() < n {
                        return Err(format!("frame {i} holds {} bytes, not {n}", stored.len()));
                    }
                    raw.clear();
                    raw.extend_from_slice(&stored[..n]);
                }
                if *shuffle && self.px.bytes() > 1 {
                    *raw = unshuffle(raw, self.px.bytes());
                }
                raw
            }
            Frames::Memory(all) => all.get(i * n..(i + 1) * n).ok_or("no such frame")?,
            Frames::Strided { first, stride, big, skip, row } => {
                if i >= self.frames() {
                    return Err("no such frame".into());
                }
                let f = skip + (i / self.scan[1]) * row + i % self.scan[1];
                let pos = first + f as u64 * stride;
                if *big && self.px.bytes() > 1 {
                    let at = self.data.bytes(pos, n as u64, stored)?;
                    raw.clear();
                    raw.extend_from_slice(at);
                    for c in raw.chunks_exact_mut(self.px.bytes()) {
                        c.reverse();
                    }
                    raw
                } else {
                    self.data.bytes(pos, n as u64, raw)?
                }
            }
        })
    }

    /// Frame `i` (scan row-major) into `s.f` as numbers, detector rows x columns.
    fn decode(&self, i: usize, s: &mut Scratch) -> Result<(), String> {
        let r = self.raw(i, &mut s.raw, &mut s.stored, &mut s.inflater)?;
        to_f32_into(r, self.px, &mut s.f);
        Ok(())
    }

    /// Frame `i` (scan row-major) as numbers, detector rows x columns.
    pub fn frame(&self, i: usize) -> Result<Vec<f32>, String> {
        let mut s = Scratch::new();
        self.decode(i, &mut s)?;
        Ok(s.f.clone())
    }

    /// The pattern at scan row `y`, column `x`.
    pub fn pattern(&self, y: usize, x: usize) -> Result<Vec<f32>, String> {
        if y >= self.scan[0] || x >= self.scan[1] {
            return Err("outside the scan".into());
        }
        self.frame(y * self.scan[1] + x)
    }

    /// Each pattern's total counts, as a scan image, from about `most` patterns spread over the
    /// scan: each one fills the square of scan positions around it. What a 4D file shows as soon
    /// as it opens, and its thumbnail; holding the file gives the exact totals.
    pub fn coarse_sums(&self, most: usize, stop: &Stop) -> Result<Vec<f32>, String> {
        let [sh, sw] = self.scan;
        let step = coarse_step(sh, sw, most);
        let (gh, gw) = (sh.div_ceil(step), sw.div_ceil(step));
        let got: Vec<Result<f32, String>> = (0..gh * gw)
            .into_par_iter()
            .map_init(Scratch::new, |sc, g| -> Result<f32, String> {
                stop.check().map_err(|_| "stopped".to_string())?;
                let (y, x) = ((g / gw) * step + step / 2, (g % gw) * step + step / 2);
                self.decode(y.min(sh - 1) * sw + x.min(sw - 1), sc)?;
                Ok(total(&sc.f) as f32)
            })
            .collect();
        // A frame that can't be read shows as 0, as when holding; only none at all, or Stop, fails.
        if stop.check().is_err() {
            return Err("stopped".into());
        }
        if let Some(Err(e)) = got.iter().find(|r| r.is_err()).filter(|_| got.iter().all(|r| r.is_err())) {
            return Err(e.clone());
        }
        let picked: Vec<f32> = got.into_iter().map(|r| r.unwrap_or(0.0)).collect();
        Ok((0..sh * sw).map(|i| picked[(i / sw / step) * gw + (i % sw) / step]).collect())
    }

    /// Each pattern's total counts, as a scan image, from every pattern.
    pub fn sums(&self, stop: &Stop) -> Result<Vec<f32>, String> {
        let n = self.frames();
        let mut out = vec![0f32; n];
        out.par_chunks_mut(BLOCK).enumerate().try_for_each_init(Scratch::new, |sc, (k, part)| -> Result<(), String> {
            stop.check().map_err(|_| "stopped".to_string())?;
            for (j, o) in part.iter_mut().enumerate() {
                self.decode(k * BLOCK + j, sc)?;
                *o = total(&sc.f) as f32;
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Every frame read once: each detector's scan image and the mean pattern. Scan rows are
    /// shared out over the cores; `stop` ends it early with an error.
    pub fn pass(&self, dets: &[Detector], stop: &Stop) -> Result<Pass, String> {
        // A pass over the whole file, without holding it: mapped, where that helps (see `Data`).
        self.map_now();
        let [sh, sw] = self.scan;
        let np = self.det[0] * self.det[1];
        let nd = dets.len();
        // Per row: its pixels of each image, and that row's sum of patterns.
        let rows: Vec<(Vec<f32>, Vec<f64>)> = (0..sh)
            .into_par_iter()
            .map(|y| -> Result<(Vec<f32>, Vec<f64>), String> {
                stop.check().map_err(|_| "stopped".to_string())?;
                let mut img = vec![0f32; nd * sw];
                let mut sum = vec![0f64; np];
                let mut sc = Scratch::new();
                for x in 0..sw {
                    self.decode(y * sw + x, &mut sc)?;
                    let f = &sc.f;
                    for (s, v) in sum.iter_mut().zip(f) {
                        *s += *v as f64;
                    }
                    for (k, d) in dets.iter().enumerate() {
                        img[k * sw + x] = d.pixels.iter().map(|(p, wt)| f.get(*p as usize).copied().unwrap_or(0.0) * wt).sum();
                    }
                }
                Ok((img, sum))
            })
            .collect::<Result<_, _>>()?;
        let mut images = vec![vec![0f32; sh * sw]; nd];
        let mut total = vec![0f64; np];
        for (y, (img, sum)) in rows.into_iter().enumerate() {
            for k in 0..nd {
                images[k][y * sw..(y + 1) * sw].copy_from_slice(&img[k * sw..(k + 1) * sw]);
            }
            for (t, s) in total.iter_mut().zip(&sum) {
                *t += s;
            }
        }
        let n = (sh * sw).max(1) as f64;
        Ok(Pass { images, mean: total.iter().map(|t| (t / n) as f32).collect() })
    }
}

/// Buffers for reading frames, kept by each core for a run of frames.
struct Scratch {
    raw: Vec<u8>,
    stored: Vec<u8>,
    f: Vec<f32>,
    inflater: flate2::Decompress,
    /// For packing frames as they are held, or unpacking them; made when first needed.
    packer: Option<packed::Packer>,
    /// Kept by the thread when let go (see [`SPARE_SCRATCH`]).
    recycle: bool,
}

thread_local! {
    /// The last scratch this thread let go, taken up again by the next one it makes. A pass gives
    /// each piece of its work a scratch of its own, so hundreds were made and dropped, each with
    /// zstd set up again and buffers of up to 4 MB; on Windows each large buffer came fresh from
    /// the system, the threads taking turns.
    static SPARE_SCRATCH: std::cell::RefCell<Option<Scratch>> = const { std::cell::RefCell::new(None) };
}

impl Scratch {
    fn new() -> Self {
        SPARE_SCRATCH.with(|s| s.borrow_mut().take()).unwrap_or_else(|| Scratch { raw: Vec::new(), stored: Vec::new(), f: Vec::new(), inflater: flate2::Decompress::new(true), packer: None, recycle: true })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if !self.recycle {
            return;
        }
        // Kept if the thread has none spare; otherwise let go. The thread's own going away
        // (`try_with` fails then) lets it go too.
        let _ = SPARE_SCRATCH.try_with(|s| {
            if let Ok(mut s) = s.try_borrow_mut() {
                if s.is_none() {
                    *s = Some(Scratch {
                        raw: std::mem::take(&mut self.raw),
                        stored: std::mem::take(&mut self.stored),
                        f: std::mem::take(&mut self.f),
                        inflater: std::mem::replace(&mut self.inflater, flate2::Decompress::new(true)),
                        packer: self.packer.take(),
                        recycle: true,
                    });
                }
            }
        });
    }
}

/// Every frame held in memory, the patterns binned `bin` x `bin` if the full ones don't fit, so
/// virtual images can follow a detector as it is dragged.
///
/// Held pixel by pixel: all of one pattern pixel's values over the scan sit together, in scan
/// order. A detector's image is then a sum of whole runs of memory, one per pixel it collects,
/// and moving a detector only adds and takes away the runs of the pixels its edge passes over.
/// The mean pattern, and the matrix for PCA or NMF, are read the same way.
pub struct Held {
    /// This data's own number (see [`Held::id`]).
    id: crate::ResultId,
    pub scan: [usize; 2],
    /// Pattern rows and columns after binning.
    pub det: [usize; 2],
    pub bin: usize,
    /// The mean pattern, binned.
    pub mean: Vec<f32>,
    data: HeldData,
    /// Frames that couldn't be read (cut short, or badly compressed), left at 0, and the first
    /// one's error.
    pub unread: (usize, Option<String>),
    /// Each scan position's total, when holding added it up as it went (see [`Held::totals`]).
    totals: Option<Vec<f32>>,
}

enum HeldData {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
    /// Rebuilt from components: never written out, worked out where it is read.
    Rank(Rank),
    /// The full-size frames, packed in memory or read from the file, read a frame at a time.
    Full(full::Full),
}

/// Data rebuilt from components: the mean pattern (PCA; zeros for NMF) plus each component's
/// pattern times its scan map.
struct Rank {
    mean: Vec<f32>,
    patterns: Vec<Vec<f32>>,
    maps: Vec<Vec<f32>>,
}

impl Rank {
    /// Pattern pixel `p` at scan position `i`.
    fn at(&self, p: usize, i: usize) -> f32 {
        self.mean[p] + self.patterns.iter().zip(&self.maps).map(|(pat, map)| pat[p] * map[i]).sum::<f32>()
    }

    /// The mean pattern over the scan.
    fn mean_pattern(&self, n: usize) -> Vec<f32> {
        let avg: Vec<f32> = self.maps.iter().map(|m| (m.iter().map(|v| *v as f64).sum::<f64>() / n.max(1) as f64) as f32).collect();
        (0..self.mean.len()).map(|p| self.mean[p] + self.patterns.iter().zip(&avg).map(|(pat, a)| pat[p] * a).sum::<f32>()).collect()
    }
}

/// Bytes per held pixel for data of type `px` binned `bin` x `bin`: the smallest type that holds
/// the sums.
fn held_bytes(px: Px, bin: usize) -> usize {
    let most = match px {
        Px::U8 => 255,
        Px::U16 => 65535,
        _ => return 4,
    } * bin * bin;
    if most <= 255 { 1 } else if most <= 65535 { 2 } else { 4 }
}

impl Cube {
    /// Memory a held copy binned `bin` x `bin` takes.
    pub fn held_size(&self, bin: usize) -> u64 {
        let bin = bin.max(1);
        (self.frames() as u64).saturating_mul(((self.det[0] / bin) * (self.det[1] / bin) * held_bytes(self.px, bin)) as u64)
    }

    /// The least binning whose held copy fits in `room` bytes, or `None` if even 16 x 16 doesn't.
    pub fn bin_for(&self, room: u64) -> Option<usize> {
        [1, 2, 4, 8, 16].into_iter().find(|b| self.held_size(*b) <= room)
    }

    /// Read every frame into memory, binned `bin` x `bin`. `done` counts the frames read, for a
    /// progress bar; `stop` ends it early with an error.
    pub fn hold(&self, bin: usize, stop: &Stop, done: &std::sync::atomic::AtomicUsize) -> Result<Held, String> {
        self.hold_with(bin, stop, done, None)
    }

    /// As [`Cube::hold`], also writing each pattern's total counts into `sums` (f32 bits, one per
    /// scan position) as it goes, so the summed image can be shown while the file is read.
    pub fn hold_with(&self, bin: usize, stop: &Stop, done: &std::sync::atomic::AtomicUsize, sums: Option<&[std::sync::atomic::AtomicU32]>) -> Result<Held, String> {
        self.hold_keeping(bin, stop, done, sums, None).map(|(h, _)| h)
    }

    /// As [`Cube::hold_with`]; binned, the same read also packs every frame at full size into
    /// at most `keep` bytes of memory (see `packed`) and adds up the full-size mean pattern, for
    /// a full-size copy ([`Held::full`]). The packed frames are `None` if they didn't fit.
    pub fn hold_keeping(&self, bin: usize, stop: &Stop, done: &std::sync::atomic::AtomicUsize, sums: Option<&[std::sync::atomic::AtomicU32]>, keep: Option<u64>) -> Result<(Held, Option<FullParts>), String> {
        let k = keep.filter(|_| bin > 1).map(|room| full::Keep::new(self, room));
        let held = match held_bytes(self.px, bin.max(1)) {
            1 => self.hold_as::<u8>(bin, stop, done, sums, k.as_ref()).map(|(d, h, t)| (h.with(HeldData::U8(d)), t)),
            2 => self.hold_as::<u16>(bin, stop, done, sums, k.as_ref()).map(|(d, h, t)| (h.with(HeldData::U16(d)), t)),
            _ => self.hold_as::<f32>(bin, stop, done, sums, k.as_ref()).map(|(d, h, t)| (h.with(HeldData::F32(d)), t)),
        }?;
        let (held, totals) = held;
        let parts = k.map(|k| {
            let (packed, mean) = k.finish(self.frames());
            FullParts { packed, mean, totals }
        });
        Ok((held, parts))
    }

    /// Holding goes a group of frames at a time, in two stages that overlap from one group to the
    /// next. First every core unpacks frames into the group's buffer, frame after frame (8-bit
    /// counts stay 8-bit), noting each one's total. Then every core takes its own range of pixels
    /// and writes each pixel's run for the group in one piece. Writing the pixel-by-pixel layout straight from single frames scatters
    /// 64-byte pieces over the whole of memory, which is slow on the processor's address
    /// translation (and took twice as long).
    /// Also each full-size frame's total, as [`Held::totals`] gives it for the full-size copy.
    #[allow(clippy::type_complexity)]
    fn hold_as<T: Cell>(&self, bin: usize, stop: &Stop, done: &std::sync::atomic::AtomicUsize, sums: Option<&[std::sync::atomic::AtomicU32]>, keep: Option<&full::Keep>) -> Result<(Vec<T>, Held, Vec<f32>), String> {
        use std::sync::atomic::Ordering;
        let bin = bin.max(1);
        let n = self.frames();
        let (dh, dw) = (self.det[0] / bin, self.det[1] / bin);
        let per = dh * dw;
        let mut data: Vec<T> = vec![T::default(); per * n];
        let out = SharedOut(data.as_mut_ptr());
        // Each frame's total and each pixel's sum, added up as the frames go by: they took a pass
        // over the held data each afterwards. In the same order as those passes, so the same to
        // the bit.
        let mut totals = vec![0f32; n];
        let tot_out = SharedOut(totals.as_mut_ptr());
        let mut pixel_sums = vec![0f64; per];
        let sum_out = SharedOut(pixel_sums.as_mut_ptr());
        let group = (GROUP_BYTES / (per * std::mem::size_of::<T>()).max(1)).clamp(64, 8192).min(n.max(1));
        let bytes = matches!(self.px, Px::U8);
        // Frame `i` into `dst`, binned; its total counts.
        // Kept at full size too (packed) when `keep` is given.
        let frame = |i: usize, sc: &mut Scratch, dst: &mut [T]| -> Result<f32, String> {
            let Scratch { raw, stored, f, inflater, packer, .. } = sc;
            let r = self.raw(i, raw, stored, inflater)?;
            Ok(if bytes {
                // 8-bit counts are copied or binned as integers, never through floats.
                if let Some(k) = keep {
                    k.add(i, r, None, packer);
                }
                bin_bytes_into(r, self.det[1], bin, dh, dw, dst);
                r.iter().map(|v| *v as u32).sum::<u32>() as f32
            } else {
                to_f32_into(r, self.px, f);
                if let Some(k) = keep {
                    k.add(i, r, Some(f), packer);
                }
                bin_into(f, self.det[1], bin, dh, dw, dst);
                total(f) as f32
            })
        };
        // A frame that can't be read is left at 0 and counted, so that one bad frame doesn't lose
        // the rest. More than one in a hundred (at least 16) stops the read with the first one's
        // error: the drive has gone, or the file is cut short.
        let unread = std::sync::atomic::AtomicUsize::new(0);
        let first_unread: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let most_unread = (n / 100).max(16);
        // Frame `i`'s total noted; counted as each frame is unpacked, and again as its group is
        // turned round: `done` goes to twice the frames, smoothly (it went in 1 GB steps).
        let mut frame_totals = vec![0f32; n];
        let ft_out = SharedOut(frame_totals.as_mut_ptr());
        let note = |i: usize, total: f32| {
            if let Some(s) = sums.and_then(|s| s.get(i)) {
                s.store(total.to_bits(), Ordering::Relaxed);
            }
            // SAFETY: frame i is noted once, by the task reading it.
            unsafe { *ft_out.at(i) = total };
            done.fetch_add(1, Ordering::Relaxed);
        };
        // One frame read by itself.
        let one = |i: usize, sc: &mut Scratch, dst: &mut [T]| -> Result<(), String> {
            let total = match frame(i, sc, dst) {
                Ok(t) => t,
                Err(e) => {
                    dst.fill(T::default());
                    if let Some(k) = keep {
                        k.add_unread(i, &mut sc.packer);
                    }
                    let k = unread.fetch_add(1, Ordering::Relaxed) + 1;
                    let mut first = first_unread.lock().unwrap();
                    let first = first.get_or_insert_with(|| format!("frame {i}: {e}"));
                    if k > most_unread {
                        return Err(format!("{k} frames can't be read; the first, {first}"));
                    }
                    0.0
                }
            };
            note(i, total);
            Ok(())
        };
        let raw_n = self.det[0] * self.det[1];
        // Stage one: frames g0.. of one group, unpacked into `buf` frame after frame, `RUN` frames
        // to a task. Frames side by side in the file (8-bit, along a scan row of a MIB) come in one
        // read: a read for each 256 KB frame reached 2.2 to 2.9 GB a second from an M4 Pro's disk,
        // 16 at a time 3.9 to 4.5.
        let unpack = |g0: usize, buf: &mut [T]| -> Result<usize, String> {
            let m = group.min(n - g0);
            buf[..m * per].par_chunks_mut(per * RUN).enumerate().try_for_each_init(Scratch::new, |sc, (c, dsts)| -> Result<(), String> {
                let (i0, k) = (g0 + c * RUN, dsts.len() / per);
                let mut j = 0;
                while j < k {
                    stop.check().map_err(|_| "stopped".to_string())?;
                    if bytes {
                        if let Some((block, run, stride)) = self.raw_run(i0 + j, k - j, &mut sc.stored) {
                            for t in 0..run {
                                let r = &block[t * stride..t * stride + raw_n];
                                if let Some(k) = keep {
                                    k.add(i0 + j + t, r, None, &mut sc.packer);
                                }
                                bin_bytes_into(r, self.det[1], bin, dh, dw, &mut dsts[(j + t) * per..(j + t + 1) * per]);
                                note(i0 + j + t, r.iter().map(|v| *v as u32).sum::<u32>() as f32);
                            }
                            j += run;
                            continue;
                        }
                    }
                    one(i0 + j, sc, &mut dsts[j * per..(j + 1) * per])?;
                    j += 1;
                }
                for (t, d) in dsts.chunks(per).enumerate() {
                    // SAFETY: frame i0 + t is this task's alone.
                    unsafe { *tot_out.at(i0 + t) = d.iter().fold(0f32, |a, v| a + v.f()) };
                }
                Ok(())
            })?;
            Ok(m)
        };
        // Stage two: a group's `m` frames turned round into the held data. Tiles of TILE pixels x
        // TILE frames each touch about 2 x TILE pages, which the processor's address translation
        // keeps, and write pieces TILE values long.
        let turn = |g0: usize, m: usize, buf: &[T]| {
            (0..per.div_ceil(TILE)).into_par_iter().for_each(|t| {
                let (p0, p1) = (t * TILE, ((t + 1) * TILE).min(per));
                for f0 in (0..m).step_by(TILE) {
                    let f1 = (f0 + TILE).min(m);
                    for p in p0..p1 {
                        // SAFETY: tile t alone writes pixels p0..p1, and only this group's stretch.
                        let run = unsafe { std::slice::from_raw_parts_mut(out.at(p * n + g0 + f0), f1 - f0) };
                        let sum = unsafe { &mut *sum_out.at(p) };
                        let mut s = *sum;
                        for (k, r) in run.iter_mut().enumerate() {
                            let v = buf[(f0 + k) * per + p];
                            *r = v;
                            s += v.f() as f64;
                        }
                        *sum = s;
                    }
                }
            });
            done.fetch_add(m, Ordering::Relaxed);
        };
        // The two stages overlap: one group turns round while the next unpacks.
        let (mut a, mut b) = (vec![T::default(); group * per], vec![T::default(); group * per]);
        let mut last: Option<(usize, usize)> = None;
        for g0 in (0..n).step_by(group) {
            let (ra, _) = rayon::join(|| unpack(g0, &mut a), || {
                if let Some((p0, pm)) = last {
                    turn(p0, pm, &b);
                }
            });
            last = Some((g0, ra?));
            std::mem::swap(&mut a, &mut b);
        }
        if let Some((p0, pm)) = last {
            turn(p0, pm, &b);
        }
        let mean: Vec<f32> = pixel_sums.iter().map(|s| (s / n.max(1) as f64) as f32).collect();
        let unread = (unread.into_inner(), first_unread.into_inner().unwrap_or(None));
        Ok((data, Held { id: crate::ResultId::fresh(), scan: self.scan, det: [dh, dw], bin, mean, data: HeldData::U8(Vec::new()), unread, totals: Some(totals) }, frame_totals))
    }
}

/// The most a group of frames being held takes in memory.
const GROUP_BYTES: usize = 1 << 30;
/// Frames unpacked by one task while holding, read together where they lie together.
const RUN: usize = 16;

/// Frames per block of the summed images, for one core.
const BLOCK: usize = 64;
/// Pixels, and frames, turned round together by one core when holding.
const TILE: usize = 256;

/// A pointer into the held data that every core writes its own part of.
#[derive(Clone, Copy)]
struct SharedOut<T>(*mut T);
unsafe impl<T> Send for SharedOut<T> {}
unsafe impl<T> Sync for SharedOut<T> {}
impl<T> SharedOut<T> {
    fn at(self, i: usize) -> *mut T {
        // SAFETY: callers stay inside the allocation.
        unsafe { self.0.add(i) }
    }
}

/// The spacing of the patterns `coarse_sums` reads on an `sh` x `sw` scan: the smallest whose grid
/// has at most `most` of them. From the total alone, a scan of one row came out with a row of
/// samples far too long (16,250 reads instead of about 4,096 for 65,000 frames).
fn coarse_step(sh: usize, sw: usize, most: usize) -> usize {
    let most = most.max(1);
    let mut step = ((sh * sw) as f64 / most as f64).sqrt().ceil().max(1.0) as usize;
    while sh.div_ceil(step) * sw.div_ceil(step) > most {
        step += 1;
    }
    step
}

/// A held pixel's type.
trait Cell: Copy + Default + Send + Sync + 'static {
    fn of(v: f32) -> Self;
    fn f(self) -> f32;
    /// The sum of a run of values: one after another as f32, or exactly for whole numbers (as
    /// integers, which the processor adds several at a time). Half a 3 GB scan's patterns at full
    /// size: 0.55-0.76 s before, 0.52-0.63 s after, much of it within the runs' spread: reading
    /// half the held data is the memory's speed.
    fn run_sum(run: &[Self]) -> f64 {
        run.iter().map(|v| v.f()).sum::<f32>() as f64
    }
}
impl Cell for u8 {
    fn of(v: f32) -> Self {
        v as u8
    }
    fn f(self) -> f32 {
        self as f32
    }
    fn run_sum(run: &[Self]) -> f64 {
        run.iter().map(|v| *v as u64).sum::<u64>() as f64
    }
}
impl Cell for u16 {
    fn of(v: f32) -> Self {
        v as u16
    }
    fn f(self) -> f32 {
        self as f32
    }
    fn run_sum(run: &[Self]) -> f64 {
        run.iter().map(|v| *v as u64).sum::<u64>() as f64
    }
}
impl Cell for f32 {
    fn of(v: f32) -> Self {
        v
    }
    fn f(self) -> f32 {
        self
    }
}

/// An 8-bit frame `w` wide binned `bin` x `bin` into `dst`, `dh` x `dw`, with integer sums.
fn bin_bytes_into<T: Cell>(f: &[u8], w: usize, bin: usize, dh: usize, dw: usize, dst: &mut [T]) {
    if bin == 1 {
        for (d, v) in dst.iter_mut().zip(f) {
            *d = T::of(*v as f32);
        }
        return;
    }
    match bin {
        2 => return bin_bytes_fixed::<T, 2>(f, w, dh, dw, dst),
        4 => return bin_bytes_fixed::<T, 4>(f, w, dh, dw, dst),
        8 => return bin_bytes_fixed::<T, 8>(f, w, dh, dw, dst),
        16 => return bin_bytes_fixed::<T, 16>(f, w, dh, dw, dst),
        _ => {}
    }
    let mut row = vec![0u32; dw];
    for oy in 0..dh {
        row.fill(0);
        for y in oy * bin..(oy + 1) * bin {
            for (x, v) in f[y * w..y * w + dw * bin].iter().enumerate() {
                row[x / bin] += *v as u32;
            }
        }
        for (d, v) in dst[oy * dw..(oy + 1) * dw].iter_mut().zip(&row) {
            *d = T::of(*v as f32);
        }
    }
}

/// `bin_bytes_into` for a bin size known when compiled: the rows added as 16-bit integers (at
/// most 255 x 16 x 16 = 65,280), then `B` at a time across. Dividing by a bin size known only
/// when running managed 0.75 GB a second on a core, this 12.
fn bin_bytes_fixed<T: Cell, const B: usize>(f: &[u8], w: usize, dh: usize, dw: usize, dst: &mut [T]) {
    let mut col = vec![0u16; dw * B];
    for oy in 0..dh {
        col.fill(0);
        for y in oy * B..(oy + 1) * B {
            for (c, v) in col.iter_mut().zip(&f[y * w..y * w + dw * B]) {
                *c += *v as u16;
            }
        }
        for (d, c) in dst[oy * dw..(oy + 1) * dw].iter_mut().zip(col.chunks_exact(B)) {
            *d = T::of(c.iter().sum::<u16>() as f32);
        }
    }
}

/// A frame `w` wide binned `bin` x `bin` into `dst`, `dh` x `dw`.
fn bin_into<T: Cell>(f: &[f32], w: usize, bin: usize, dh: usize, dw: usize, dst: &mut [T]) {
    if bin == 1 {
        for (d, v) in dst.iter_mut().zip(f) {
            *d = T::of(*v);
        }
        return;
    }
    let mut row = vec![0f32; dw];
    for oy in 0..dh {
        row.fill(0.0);
        for y in oy * bin..(oy + 1) * bin {
            for (x, v) in f[y * w..y * w + dw * bin].iter().enumerate() {
                row[x / bin] += v;
            }
        }
        for (d, v) in dst[oy * dw..(oy + 1) * dw].iter_mut().zip(&row) {
            *d = T::of(*v);
        }
    }
}

/// A pattern's total in 8 lanes (one chain of adds was 40 % of opening a small 4D file): the same
/// for whole-number counts, which are exact either way.
fn total(f: &[f32]) -> f64 {
    let (c, rest) = f.as_chunks::<8>();
    let mut acc = [0f64; 8];
    for a in c {
        for l in 0..8 {
            acc[l] += a[l] as f64;
        }
    }
    acc.iter().sum::<f64>() + rest.iter().map(|v| *v as f64).sum::<f64>()
}

/// Scan positions summed together by one core.
const SPAN: usize = 4096;

impl Held {
    fn with(mut self, d: HeldData) -> Self {
        self.data = d;
        self.id = crate::ResultId::fresh();
        self
    }

    /// A number this held data alone has: results and pictures made from it are kept under it.
    pub fn id(&self) -> crate::ResultId {
        self.id
    }

    /// The memory this data takes in all: its patterns or maps, its mean pattern and its totals.
    pub fn held_bytes(&self) -> u64 {
        self.bytes() + 4 * (self.mean.len() + self.totals.as_ref().map_or(0, |t| t.len())) as u64
    }

    fn n(&self) -> usize {
        self.scan[0] * self.scan[1]
    }

    /// Held data from numbers already pixel by pixel (`det` pixels, each a run over the scan).
    /// Spectrum images use it for NMF (`spectrum::nmf`): each energy channel a pattern pixel.
    pub fn from_f32(scan: [usize; 2], det: [usize; 2], data: Vec<f32>) -> Self {
        let n = scan[0] * scan[1];
        let mean = data.chunks(n).map(|r| r.iter().sum::<f32>() / n as f32).collect();
        Held { id: crate::ResultId::fresh(), scan, det, bin: 1, mean, data: HeldData::F32(data), unread: (0, None), totals: None }
    }

    /// Data rebuilt from components: `mean` (one value per pattern pixel; zeros for none) plus
    /// each of `patterns` (on patterns `det`, binned `bin`) times its scan map in `maps`. Read
    /// like any held data, it is never written out: a detector image from k components is k
    /// sums.
    pub fn rank(scan: [usize; 2], det: [usize; 2], bin: usize, mean: Vec<f32>, patterns: Vec<Vec<f32>>, maps: Vec<Vec<f32>>) -> Held {
        let r = Rank { mean, patterns, maps };
        let m = r.mean_pattern(scan[0] * scan[1]);
        Held { id: crate::ResultId::fresh(), scan, det, bin, mean: m, data: HeldData::Rank(r), unread: (0, None), totals: None }
    }

    /// Whether this is data rebuilt from components.
    pub fn is_rebuilt(&self) -> bool {
        matches!(self.data, HeldData::Rank(_))
    }

    /// Add pattern pixel `p`'s values over the scan to `out`, one per scan position.
    pub(crate) fn add_run(&self, p: usize, out: &mut [f32]) {
        let n = self.n();
        if let HeldData::Rank(r) = &self.data {
            for (i, o) in out.iter_mut().enumerate() {
                *o += r.at(p, i);
            }
            return;
        }
        if let HeldData::Full(f) = &self.data {
            return full::add_run(f, n, p, out);
        }
        fn add<T: Cell>(d: &[T], out: &mut [f32]) {
            for (o, v) in out.iter_mut().zip(d) {
                *o += v.f();
            }
        }
        match &self.data {
            HeldData::U8(d) => add(&d[p * n..(p + 1) * n], out),
            HeldData::U16(d) => add(&d[p * n..(p + 1) * n], out),
            HeldData::F32(d) => add(&d[p * n..(p + 1) * n], out),
            HeldData::Rank(_) | HeldData::Full(_) => {}
        }
    }

    /// The pattern at scan row `y`, column `x`, binned.
    pub fn pattern(&self, y: usize, x: usize) -> Vec<f32> {
        let n = self.n();
        let i = y.min(self.scan[0].saturating_sub(1)) * self.scan[1] + x.min(self.scan[1].saturating_sub(1));
        let per = self.det[0] * self.det[1];
        fn get<T: Cell>(d: &[T], n: usize, i: usize, per: usize) -> Vec<f32> {
            (0..per).into_par_iter().map(|p| d[p * n + i].f()).collect()
        }
        match &self.data {
            HeldData::U8(d) => get(d, n, i, per),
            HeldData::U16(d) => get(d, n, i, per),
            HeldData::F32(d) => get(d, n, i, per),
            HeldData::Rank(r) => (0..per).into_par_iter().map(|p| r.at(p, i)).collect(),
            HeldData::Full(f) => f.frame(i, &mut full::Reader::new()).to_vec(),
        }
    }

    /// Add the patterns at the scan positions in `r` (rows `r[0]..r[2]`, columns `r[1]..r[3]`) to
    /// `sum`, one value per pattern pixel, times `sign` (1 to add them, -1 to take them away).
    pub fn add_patterns(&self, sum: &mut [f64], r: [usize; 4], sign: f64) {
        let r = clip(r, self.scan);
        if area(r) == 0 || sum.len() != self.det[0] * self.det[1] {
            return;
        }
        let (n, sw) = (self.n(), self.scan[1]);
        let [y0, x0, y1, x1] = r;
        // Each pattern pixel's run over the scan holds the region as one piece per scan row.
        fn add<T: Cell>(d: &[T], sum: &mut [f64], n: usize, sw: usize, [y0, x0, y1, x1]: [usize; 4], sign: f64) {
            sum.par_iter_mut().enumerate().with_min_len(256).for_each(|(p, s)| {
                let run = &d[p * n..(p + 1) * n];
                let t: f64 = (y0..y1).map(|y| T::run_sum(&run[y * sw + x0..y * sw + x1])).sum();
                *s += sign * t;
            });
        }
        match &self.data {
            HeldData::U8(d) => add(d, sum, n, sw, r, sign),
            HeldData::U16(d) => add(d, sum, n, sw, r, sign),
            HeldData::F32(d) => add(d, sum, n, sw, r, sign),
            HeldData::Full(f) => {
                let _ = full::add_patterns(f, sw, sum, r, sign, &Stop::never());
            }
            HeldData::Rank(rk) => {
                // The mean times the positions, plus each component's pattern times its map's sum.
                let count = area(r) as f64;
                let maps: Vec<f64> = rk.maps.iter().map(|m| (y0..y1).map(|y| m[y * sw + x0..y * sw + x1].iter().map(|v| *v as f64).sum::<f64>()).sum()).collect();
                sum.par_iter_mut().enumerate().with_min_len(256).for_each(|(p, s)| {
                    *s += sign * (count * rk.mean[p] as f64 + rk.patterns.iter().zip(&maps).map(|(pat, a)| pat[p] as f64 * a).sum::<f64>());
                });
            }
        }
    }

    /// The sum of the patterns at the scan positions in `to` (rows `to[0]..to[2]`, columns
    /// `to[1]..to[3]`), the quickest of three ways: directly; from the sum over the whole scan,
    /// less the positions outside; or from `from`, the sum over another region, by the positions
    /// that differ (a region being dragged out changes by a strip at a time). Each reads as many
    /// patterns as it adds or takes away.
    pub fn patterns_sum(&self, to: [usize; 4], from: Option<([usize; 4], &[f64])>) -> Vec<f64> {
        let per = self.det[0] * self.det[1];
        let to = clip(to, self.scan);
        let outside = minus([0, 0, self.scan[0], self.scan[1]], to);
        let from = from.filter(|(_, s)| s.len() == per).map(|(r, s)| (clip(r, self.scan), s));
        let changed = from.map(|(r, _)| (minus(to, r), minus(r, to)));
        let direct = area(to);
        let by_whole: usize = outside.iter().map(|r| area(*r)).sum();
        let by_change = changed.as_ref().map_or(usize::MAX, |(gain, lose)| gain.iter().chain(lose).map(|r| area(*r)).sum());
        match (from, changed) {
            (Some((_, s)), Some((gain, lose))) if by_change <= direct && by_change <= by_whole => {
                let mut out = s.to_vec();
                for r in gain {
                    self.add_patterns(&mut out, r, 1.0);
                }
                for r in lose {
                    self.add_patterns(&mut out, r, -1.0);
                }
                out
            }
            _ if by_whole < direct => {
                let n = self.n() as f64;
                let mut out: Vec<f64> = self.mean.iter().map(|m| *m as f64 * n).collect();
                for r in outside {
                    self.add_patterns(&mut out, r, -1.0);
                }
                out
            }
            _ => {
                let mut out = vec![0f64; per];
                self.add_patterns(&mut out, to, 1.0);
                out
            }
        }
    }

    /// Add `pixels` (pattern pixel, weight) to a scan image: a detector's image from zeros, or a
    /// change to one when a detector moves (weights negative for pixels it leaves).
    pub fn add_pixels(&self, image: &mut [f32], pixels: &[(u32, f32)]) {
        let n = self.n();
        fn add<T: Cell>(d: &[T], n: usize, image: &mut [f32], pixels: &[(u32, f32)]) {
            image.par_chunks_mut(SPAN).enumerate().for_each(|(k, part)| {
                let i0 = k * SPAN;
                for (p, w) in pixels {
                    let run = &d[*p as usize * n + i0..*p as usize * n + i0 + part.len()];
                    for (a, v) in part.iter_mut().zip(run) {
                        *a += w * v.f();
                    }
                }
            });
        }
        let per = (self.det[0] * self.det[1]) as u32;
        let good: Vec<(u32, f32)> = pixels.iter().copied().filter(|(p, _)| *p < per).collect();
        match &self.data {
            HeldData::U8(d) => add(d, n, image, &good),
            HeldData::U16(d) => add(d, n, image, &good),
            HeldData::F32(d) => add(d, n, image, &good),
            HeldData::Full(f) => full::add_pixels(f, image, &good),
            HeldData::Rank(r) => {
                // A detector over rebuilt data: its sum over the mean, plus each component's
                // sum over its pattern times the component's map.
                let c0: f32 = good.iter().map(|(p, w)| w * r.mean[*p as usize]).sum();
                let ck: Vec<f32> = r.patterns.iter().map(|pat| good.iter().map(|(p, w)| w * pat[*p as usize]).sum()).collect();
                image.par_iter_mut().enumerate().for_each(|(i, v)| {
                    *v += c0 + ck.iter().zip(&r.maps).map(|(c, m)| c * m[i]).sum::<f32>();
                });
            }
        }
    }

    /// Each scan position's sum over every pattern pixel.
    pub fn totals(&self) -> Vec<f32> {
        self.totals_while(&Stop::never()).expect("never stopped")
    }

    /// As [`Held::totals`], or an error once `stop` says so.
    pub fn totals_while(&self, stop: &Stop) -> Result<Vec<f32>, String> {
        if let Some(t) = &self.totals {
            return Ok(t.clone());
        }
        if let HeldData::Full(f) = &self.data {
            return full::totals(f, self.n(), stop);
        }
        Ok(self.totals_held())
    }

    fn totals_held(&self) -> Vec<f32> {
        if let Some(t) = &self.totals {
            return t.clone();
        }
        let per = (self.det[0] * self.det[1]) as u32;
        let all: Vec<(u32, f32)> = (0..per).map(|p| (p, 1.0)).collect();
        let mut img = vec![0f32; self.n()];
        self.add_pixels(&mut img, &all);
        img
    }

    /// Detector `to`'s scan image, made the quickest of three ways: from zeros; from `from`, the
    /// image of another detector, by the pixels that differ; or, for a detector covering most of
    /// the pattern, from `totals` (see [`Held::totals`]) less what it leaves out. Each reads the
    /// data of as many pattern pixels as it adds.
    pub fn image_of(&self, to: &Detector, from: Option<(&Detector, &[f32])>, totals: Option<&[f32]>) -> Vec<f32> {
        let n = self.n();
        if let HeldData::Rank(_) | HeldData::Full(_) = self.data {
            // Rebuilt data: a few sums, whatever the detector. Full-size frames: one pass.
            let mut img = vec![0f32; n];
            self.add_pixels(&mut img, &to.pixels);
            return img;
        }
        let per = self.det[0] * self.det[1];
        let mut w = vec![0f32; per];
        for (p, v) in &to.pixels {
            if let Some(x) = w.get_mut(*p as usize) {
                *x += v;
            }
        }
        let left_out = w.iter().filter(|v| **v != 1.0).count();
        let change = from.filter(|(_, img)| img.len() == n).map(|(d, img)| (change(d, to), img));
        let direct = to.pixels.len();
        let by_change = change.as_ref().map_or(usize::MAX, |(c, _)| c.len());
        let by_totals = if totals.is_some_and(|t| t.len() == n) { left_out } else { usize::MAX };
        if by_change <= direct && by_change <= by_totals {
            let (c, img) = change.expect("there is a change");
            let mut out = img.to_vec();
            self.add_pixels(&mut out, &c);
            out
        } else if by_totals < direct {
            let mut out = totals.expect("there are totals").to_vec();
            let less: Vec<(u32, f32)> = w.iter().enumerate().filter(|(_, v)| **v != 1.0).map(|(p, v)| (p as u32, v - 1.0)).collect();
            self.add_pixels(&mut out, &less);
            out
        } else {
            let mut out = vec![0f32; n];
            self.add_pixels(&mut out, &to.pixels);
            out
        }
    }

    /// Each detector's scan image. Detector pixels are in binned pattern pixels.
    pub fn images(&self, dets: &[Detector]) -> Vec<Vec<f32>> {
        let refs: Vec<&[(u32, f32)]> = dets.iter().map(|d| d.pixels.as_slice()).collect();
        self.images_while(&refs, &Stop::never()).expect("never stopped")
    }

    /// Each detector's scan image (its pixels and their weights), or an error once `stop` says
    /// so. Full-size frames give them all in one pass.
    pub fn images_while(&self, dets: &[&[(u32, f32)]], stop: &Stop) -> Result<Vec<Vec<f32>>, String> {
        let n = self.n();
        if let HeldData::Full(f) = &self.data {
            let per = (self.det[0] * self.det[1]) as u32;
            let good: Vec<Vec<(u32, f32)>> = dets.iter().map(|d| d.iter().copied().filter(|(p, _)| *p < per).collect()).collect();
            let refs: Vec<&[(u32, f32)]> = good.iter().map(|d| d.as_slice()).collect();
            let mut out = vec![vec![0f32; n]; dets.len()];
            let mut views: Vec<&mut [f32]> = out.iter_mut().map(|v| v.as_mut_slice()).collect();
            full::images_into(f, &mut views, &refs, stop)?;
            return Ok(out);
        }
        let mut out = Vec::with_capacity(dets.len());
        for d in dets {
            stop.check().map_err(|_| "stopped".to_string())?;
            let mut img = vec![0f32; n];
            self.add_pixels(&mut img, d);
            out.push(img);
        }
        Ok(out)
    }

    /// The sum of the patterns at the scan positions in `r`, as [`Held::patterns_sum`] from
    /// nothing, or an error once `stop` says so.
    pub fn patterns_sum_while(&self, r: [usize; 4], stop: &Stop) -> Result<Vec<f64>, String> {
        let mut out = vec![0f64; self.det[0] * self.det[1]];
        let r = clip(r, self.scan);
        if area(r) == 0 {
            return Ok(out);
        }
        match &self.data {
            HeldData::Full(f) => full::add_patterns(f, self.scan[1], &mut out, r, 1.0, stop)?,
            _ => self.add_patterns(&mut out, r, 1.0),
        }
        Ok(out)
    }

    /// Each group of pattern pixels' summed values over the scan, one run of every scan position
    /// after another; or an error once `stop` says so. Full-size frames give them in one pass.
    pub fn runs_of(&self, groups: &[Vec<usize>], stop: &Stop) -> Result<Vec<f32>, String> {
        let n = self.n();
        if let HeldData::Full(f) = &self.data {
            return full::runs_of(f, n, groups, stop);
        }
        let mut out = vec![0f32; groups.len() * n];
        out.par_chunks_mut(n.max(1)).zip(groups.par_iter()).try_for_each(|(run, g)| -> Result<(), String> {
            stop.check().map_err(|_| "stopped".to_string())?;
            for p in g {
                self.add_run(*p, run);
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// The older way of [`Held::images`], one detector at a time.
    #[cfg(test)]
    fn images_one_by_one(&self, dets: &[Detector]) -> Vec<Vec<f32>> {
        dets.iter()
            .map(|d| {
                let mut img = vec![0f32; self.n()];
                self.add_pixels(&mut img, &d.pixels);
                img
            })
            .collect()
    }
}

/// Rectangle `r` (rows `r[0]..r[2]`, columns `r[1]..r[3]`) cut to a scan of `scan` positions.
fn clip(r: [usize; 4], scan: [usize; 2]) -> [usize; 4] {
    [r[0].min(scan[0]), r[1].min(scan[1]), r[2].min(scan[0]), r[3].min(scan[1])]
}

/// The positions in rectangle `r`.
fn area(r: [usize; 4]) -> usize {
    r[2].saturating_sub(r[0]) * r[3].saturating_sub(r[1])
}

/// The parts of rectangle `b` outside rectangle `a`, as up to four rectangles.
fn minus(b: [usize; 4], a: [usize; 4]) -> Vec<[usize; 4]> {
    let [y0, x0, y1, x1] = b;
    let (ay0, ax0, ay1, ax1) = (a[0].clamp(y0, y1), a[1].clamp(x0, x1), a[2].clamp(y0, y1), a[3].clamp(x0, x1));
    let parts = if ay0 >= ay1 || ax0 >= ax1 {
        vec![b]
    } else {
        // Above, below, then left and right of the overlap.
        vec![[y0, x0, ay0, x1], [ay1, x0, y1, x1], [ay0, x0, ay1, ax0], [ay0, ax1, ay1, x1]]
    };
    parts.into_iter().filter(|r| area(*r) > 0).collect()
}

/// The change from detector `from` to detector `to`: pixels `to` gains with their weights, and
/// pixels whose weight changes or goes, with the difference. Applied with `Held::add_pixels`.
pub fn change(from: &Detector, to: &Detector) -> Vec<(u32, f32)> {
    let mut m: std::collections::HashMap<u32, f32> = to.pixels.iter().copied().collect();
    for (p, w) in &from.pixels {
        *m.entry(*p).or_insert(0.0) -= w;
    }
    let mut out: Vec<(u32, f32)> = m.into_iter().filter(|(_, w)| *w != 0.0).collect();
    out.sort_by_key(|(p, _)| *p);
    out
}

/// Undo HDF5's shuffle filter: the first bytes of every element, then the second bytes, and so on.
fn unshuffle(b: &[u8], size: usize) -> Vec<u8> {
    let n = b.len() / size;
    let mut out = vec![0u8; b.len()];
    for k in 0..size {
        for i in 0..n {
            out[i * size + k] = b[k * n + i];
        }
    }
    out
}

/// Little-endian pixels as numbers, into `out`.
fn to_f32_into(b: &[u8], px: Px, out: &mut Vec<f32>) {
    out.clear();
    match px {
        Px::U8 => out.extend(b.iter().map(|v| *v as f32)),
        Px::I8 => out.extend(b.iter().map(|v| *v as i8 as f32)),
        Px::U16 => out.extend(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32)),
        Px::I16 => out.extend(b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)),
        Px::U32 => out.extend(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)),
        Px::I32 => out.extend(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)),
        Px::F32 => out.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
        Px::F64 => out.extend(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)),
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Run heavy 4D work (holding, PCA, NMF, SSB, the 4D filters) on worker threads of its own,
/// two fewer than the cores, so the window's own parallel work (drawing patterns, detector
/// images) never waits behind it. Everything parallel inside `work` stays on these threads.
pub fn in_background<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    in_background_with(None, work)
}

/// As [`in_background`], reporting how far it has got into `progress` (see [`report`]).
pub fn in_background_with<R: Send>(progress: Option<std::sync::Arc<Progress>>, work: impl FnOnce() -> R + Send) -> R {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(4, |v| v.get()).saturating_sub(2).max(1);
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("4d-work-{i}")).build().ok()
    });
    let run = move || {
        CURRENT.with(|c| *c.borrow_mut() = progress);
        let r = work();
        CURRENT.with(|c| *c.borrow_mut() = None);
        r
    };
    match pool {
        Some(p) => p.install(run),
        None => run(),
    }
}

/// Run work the window is waiting to show (a detector's image, the centre of mass) on worker
/// threads of its own, half the cores, apart from the heavy 4D work and from the window's own
/// parallel work, so neither waits behind it.
pub fn for_the_view<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let n = (std::thread::available_parallelism().map_or(4, |v| v.get()) / 2).max(2);
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("4d-view-{i}")).build().ok()
    });
    match pool {
        Some(p) => p.install(work),
        None => work(),
    }
}

/// How far a background job has got (`task::Progress`, which every background task has).
pub use crate::task::Progress;

thread_local! {
    static CURRENT: std::cell::RefCell<Option<std::sync::Arc<Progress>>> = const { std::cell::RefCell::new(None) };
}

/// A way to report on the background job on this thread from any thread: inside a parallel loop
/// `report` reaches nothing, as the job's progress is kept per thread (SSB's bar sat at 0 %).
pub fn reporter() -> impl Fn(f32, &str) + Send + Sync {
    let p = CURRENT.with(|c| c.borrow().clone());
    move |frac: f32, what: &str| {
        if let Some(p) = &p {
            p.set(frac, what);
        }
    }
}

/// Report how far the background job on this thread has got, if it is being watched.
pub fn report(frac: f32, what: &str) {
    CURRENT.with(|c| {
        if let Some(p) = &*c.borrow() {
            p.set(frac, what);
        }
    });
}

/// The bright disc of a mean pattern `det` (rows, columns): its centre (pixel centres at +0.5)
/// and radius, in its own pixels. The disc is every pixel brighter than halfway between the
/// background (the median of the pattern's edge) and the disc's level (the 99.5th percentile), so
/// a few hot pixels don't set it; the centre is that area's centre of mass. The background was
/// the whole pattern's median, which is inside a disc covering over half of it.
pub fn bright_disc(mean: &[f32], det: [usize; 2]) -> Option<([f64; 2], f64)> {
    let mut s: Vec<f32> = mean.iter().copied().filter(|v| v.is_finite()).collect();
    if s.len() < 16 || mean.len() != det[0] * det[1] {
        return None;
    }
    s.sort_by(f32::total_cmp);
    let (h, w) = (det[0], det[1]);
    let mut edge: Vec<f32> = (0..h).flat_map(|y| (0..w).filter(move |&x| y == 0 || y + 1 == h || x == 0 || x + 1 == w).map(move |x| y * w + x)).map(|i| mean[i]).filter(|v| v.is_finite()).collect();
    if edge.is_empty() {
        return None;
    }
    edge.sort_by(f32::total_cmp);
    let (bg, top) = (edge[edge.len() / 2], s[(s.len() - 1) * 995 / 1000]);
    if !(top > bg) {
        return None;
    }
    let t = 0.5 * (bg + top);
    let (mut sx, mut sy, mut w, mut area) = (0.0, 0.0, 0.0, 0usize);
    for (i, v) in mean.iter().enumerate() {
        if *v > t {
            let wt = 1.0;
            sx += ((i % det[1]) as f64 + 0.5) * wt;
            sy += ((i / det[1]) as f64 + 0.5) * wt;
            w += wt;
            area += 1;
        }
    }
    (w > 0.0).then(|| ([sx / w, sy / w], (area as f64 / std::f64::consts::PI).sqrt()))
}

/// What the microscope recorded about a 4D-STEM scan, from the file Diamond's ePSIC writes
/// beside the data (`name.hdf` beside `name_data.mib` or `name_data.hdf5`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Microscope {
    pub volts: Option<f64>,
    /// Probe convergence semi-angle, radians.
    pub semi_angle: Option<f64>,
    /// Scan step, metres.
    pub step_m: Option<f64>,
    /// Defocus, metres.
    pub defocus_m: Option<f64>,
}

/// The microscope's record for the 4D-STEM file at `path`, if there is one beside it.
pub fn microscope(path: &Path) -> Microscope {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let base = stem.strip_suffix("_data").unwrap_or(stem);
    let Some(dir) = path.parent() else { return Microscope::default() };
    for name in [format!("{base}.hdf"), format!("{base}.hdf5")] {
        let p = dir.join(&name);
        // Not one only in the cloud: reading it would download it.
        if p == path || !std::fs::metadata(&p).is_ok_and(|m| m.is_file() && !crate::listing::online_only(&m)) {
            continue;
        }
        let Ok(f) = hdf5_pure::File::open_streaming(&p) else { continue };
        let num = |k: &str| f.dataset(&format!("metadata/{k}")).ok().and_then(|d| d.read_f64().ok()).and_then(|v| v.first().copied()).filter(|v| v.is_finite());
        let m = Microscope {
            volts: num("ht_value(V)").filter(|v| *v > 0.0),
            semi_angle: num("convergence_semi-angle(rad)").filter(|v| *v > 0.0),
            step_m: num("step_size(m)").filter(|v| *v > 0.0),
            defocus_m: num("defocus(nm)").map(|v| v * 1e-9),
        };
        if m != Microscope::default() {
            return m;
        }
    }
    Microscope::default()
}

/// Open a 4D-STEM file: by its format (`crate::formats`), and any other file as HDF5.
pub fn open(path: &Path) -> Result<Cube, String> {
    crate::formats::of(path).and_then(|f| f.open_4d(path)).unwrap_or_else(|| open_hdf5(path))
}

/// One Merlin frame header: its size, the frame's rows and columns, and its pixel type.
fn mib_header(h: &[u8]) -> Result<(u64, [usize; 2], Px, bool), String> {
    let text = String::from_utf8_lossy(h);
    let parts: Vec<&str> = text.split(',').collect();
    if parts.first().map(|s| s.trim()) != Some("MQ1") || parts.len() < 7 {
        return Err("not a Merlin file".into());
    }
    let num = |i: usize| parts[i].trim().parse::<usize>().map_err(|_| format!("Merlin header field {i} reads {:?}", parts[i]));
    let (size, w, h) = (num(2)? as u64, num(4)?, num(5)?);
    let px = match parts[6].trim() {
        "U08" => Px::U8,
        "U16" => Px::U16,
        "U32" => Px::U32,
        other => return Err(format!("Merlin frames of type {other} (raw frames aren't read yet)")),
    };
    let quad = parts.get(7).is_some_and(|l| l.trim().trim_end_matches('G') == "2x2");
    Ok((size, [h, w], px, quad))
}

/// The rows found in the last few MIB files opened (frames before the first row, frames per row,
/// the scan), by path, length and time of change: finding them reads every frame's header (0.2 s
/// for the 65,000 of a 17 GB file, longer on a thumbnail's few threads), and the viewer opens a
/// file for its thumbnail, its first picture and its hold. Only these numbers are kept, not the
/// file: kept open, it couldn't be deleted or renamed.
type MibRows = ((std::path::PathBuf, u64, Option<std::time::SystemTime>), (usize, usize, [usize; 2]));
static MIB_ROWS: std::sync::Mutex<Vec<MibRows>> = std::sync::Mutex::new(Vec::new());
const MIB_ROWS_KEPT: usize = 8;

pub(crate) fn open_mib(path: &Path) -> Result<Cube, String> {
    // The headers through handles: a small read each (through a map, each touched a page of its
    // own: 1.8 s for the 65000 frames of a 16 GB file here, against 0.2 s).
    let data = Data::open(path)?;
    let len = data.len;
    let mut head = Vec::new();
    let (hsize, det, px, quad) = mib_header(data.bytes(0, len.min(2048), &mut head)?)?;
    // Sizes from the header, checked before anything is read with them.
    let pixels = det[0].checked_mul(det[1]).filter(|p| *p > 0 && *p <= u32::MAX as usize).ok_or("Merlin frames of no pixels, or of too many")?;
    if hsize == 0 || hsize > len {
        return Err(format!("a Merlin frame header of {hsize} bytes"));
    }
    let stride = (pixels as u64).checked_mul(px.bytes() as u64).and_then(|b| b.checked_add(hsize)).ok_or("Merlin frames too large")?;
    let n = usize::try_from(len / stride).map_err(err)?;
    if n == 0 {
        return Err("no whole frame in the file".into());
    }
    // The file as it is now: one being written is read again once it has grown.
    let key = (path.to_path_buf(), len, std::fs::metadata(path).and_then(|m| m.modified()).ok());
    let known = MIB_ROWS.lock().unwrap().iter().find(|(k, _)| *k == key).map(|(_, r)| *r);
    let (skip, row, scan) = match known {
        Some(r) => r,
        None => {
            // Each frame's time, from its header, to find the rows.
            let times: Vec<Option<f64>> = (0..n).into_par_iter().map_init(Vec::new, |buf, i| data.bytes(i as u64 * stride, hsize.min(200), buf).ok().and_then(mib_time)).collect();
            let r = match mib_rows(&times) {
                Some((skip, row)) => (skip, row, [(n - skip) / row, row - 1]),
                None => {
                    let side = (n as f64).sqrt().round() as usize;
                    (0, if side * side == n { side } else { n }, if side * side == n { [side, side] } else { [1, n] })
                }
            };
            let mut kept = MIB_ROWS.lock().unwrap();
            kept.retain(|(k, _)| k.0 != key.0);
            kept.insert(0, (key, r));
            kept.truncate(MIB_ROWS_KEPT);
            r
        }
    };
    Ok(Cube { scan, det, px, scan_step: None, det_step: None, mask: None, quad, data, frames: Frames::Strided { first: hsize, stride, big: true, skip, row } })
}

/// A Merlin frame's time of day in seconds, from its header's tenth field
/// (`2024-01-26 09:49:54.409794`).
fn mib_time(h: &[u8]) -> Option<f64> {
    let text = std::str::from_utf8(h).ok()?;
    let t = text.split(',').nth(9)?.trim();
    let clock = t.split(' ').nth(1)?;
    let mut parts = clock.split(':');
    let (hh, mm, ss) = (parts.next()?.parse::<f64>().ok()?, parts.next()?.parse::<f64>().ok()?, parts.next()?.parse::<f64>().ok()?);
    Some(hh * 3600.0 + mm * 60.0 + ss)
}

/// The scan's rows from the frames' times: (frames before the first row, frames per row,
/// including the flyback frame that ends each row). A row ends where the time to the next frame
/// is over three times the usual; the commonest length between such gaps is the row. `None`
/// without regular gaps.
fn mib_rows(times: &[Option<f64>]) -> Option<(usize, usize)> {
    let t: Vec<f64> = times.iter().copied().collect::<Option<Vec<f64>>>()?;
    if t.len() < 8 {
        return None;
    }
    let d: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    let mut sorted = d.clone();
    sorted.sort_by(f64::total_cmp);
    let usual = sorted[sorted.len() / 2];
    if !(usual > 0.0) {
        return None;
    }
    let gaps: Vec<usize> = d.iter().enumerate().filter(|(_, v)| **v > 3.0 * usual).map(|(i, _)| i).collect();
    if gaps.len() < 3 {
        return None;
    }
    let mut lengths: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for w in gaps.windows(2) {
        *lengths.entry(w[1] - w[0]).or_default() += 1;
    }
    let (row, count) = lengths.into_iter().max_by_key(|(len, c)| (*c, *len))?;
    if row < 2 || count < 2 {
        return None;
    }
    // The first gap followed by a regular row: rows start just after it.
    let first = gaps.windows(2).find(|w| w[1] - w[0] == row)?[0] + 1;
    (first + row <= t.len()).then_some((first, row))
}

pub(crate) fn open_hdf5(path: &Path) -> Result<Cube, String> {
    let f = hdf5_pure::File::open_streaming(path).map_err(err)?;
    let groups = f.group("Experiments").map_err(|_| "not a HyperSpy file".to_string())?.groups().map_err(err)?;
    for g in groups {
        let base = format!("Experiments/{g}");
        let Ok(ds) = f.dataset(&format!("{base}/data")) else { continue };
        let Ok(shape) = ds.shape() else { continue };
        if shape.len() != 4 {
            continue;
        }
        let axes: Vec<Option<hspy::Axis>> = (0..4).map(|i| hspy::axis(&f, &format!("{base}/axis-{i}"))).collect();
        // Two scan axes, then two pattern axes; a file without axes is taken to be in that order.
        if !axes.iter().enumerate().all(|(i, a)| a.as_ref().is_none_or(|a| a.navigate == (i < 2))) {
            continue;
        }
        use hdf5_pure::DType as D;
        let px = match ds.dtype().map_err(err)? {
            D::U8 => Px::U8, D::I8 => Px::I8, D::U16 => Px::U16, D::I16 => Px::I16,
            D::U32 => Px::U32, D::I32 => Px::I32, D::F32 => Px::F32, D::F64 => Px::F64,
            d => return Err(format!("4D data of type {d}")),
        };
        if !crate::reader::little_endian(&ds.datatype().map_err(err)?) {
            return Err("big-endian 4D data".into());
        }
        let side = |v: u64| usize::try_from(v).map_err(|_| "too large".to_string());
        let (scan, det) = ([side(shape[0])?, side(shape[1])?], [side(shape[2])?, side(shape[3])?]);
        if scan.contains(&0) || det.contains(&0) {
            return Err("4D data with no frames, or frames of no pixels (an acquisition stopped early, or still being written?)".into());
        }
        let n = scan[0].checked_mul(scan[1]).ok_or("too many 4D frames")?;
        det[0].checked_mul(det[1]).and_then(|p| p.checked_mul(px.bytes())).filter(|b| *b <= u32::MAX as usize).ok_or("4D frames too large")?;
        let chunk = ds.chunk_shape().map_err(err)?.ok_or("4D data that isn't stored a frame at a time")?;
        if chunk != [1, 1, shape[2], shape[3]] {
            return Err(format!("4D data stored in chunks of {chunk:?}, not one frame each"));
        }
        let (mut deflate, mut shuffle) = (false, false);
        for flt in ds.filter_pipeline().map_err(err)? {
            match flt.id() {
                hdf5_pure::FilterId::Deflate => deflate = true,
                hdf5_pure::FilterId::Shuffle => shuffle = true,
                other => return Err(format!("4D data compressed with {other:?}")),
            }
        }
        // Every frame is a chunk of its own: fewer stored than the header's frames means some were
        // never written, found before memory is asked for (a damaged header can declare any size).
        let chunks = ds.chunks().map_err(err)?;
        if chunks.len() < n {
            return Err(format!("{} of {n} frames were never written", n - chunks.len()));
        }
        let mut at = vec![(0u64, 0u64); n];
        let mut seen = vec![false; n];
        for c in chunks {
            if c.filters().bypasses_pipeline() && (deflate || shuffle) {
                return Err("4D data with frames stored both compressed and not".into());
            }
            let (y, x) = (side(c.offset[0])?, side(c.offset[1])?);
            if y < scan[0] && x < scan[1] {
                at[y * scan[1] + x] = (c.address, c.storage_size);
                seen[y * scan[1] + x] = true;
            }
        }
        if let Some(i) = seen.iter().position(|s| !s) {
            return Err(format!("frame {i} of {n} was never written"));
        }
        let step = |a: &Option<hspy::Axis>| a.as_ref().filter(|a| a.scale.is_finite() && a.scale > 0.0 && !a.units.is_empty()).map(|a| Step { size: a.scale, unit: a.units.clone() });
        // pyxem keeps its detector mask beside the data.
        let mask = f.dataset("data/mask").ok().filter(|m| m.shape().is_ok_and(|s| s == [shape[2], shape[3]])).and_then(|m| m.read_raw().ok()).filter(|b| b.len() == det[0] * det[1]).map(|b| b.iter().map(|v| *v != 0).collect());
        return Ok(Cube { scan, det, px, scan_step: step(&axes[1]), det_step: step(&axes[3]), mask, quad: false, data: Data::open(path)?, frames: Frames::Chunks { at, deflate, shuffle } });
    }
    Err("no 4D-STEM data in file".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_reported_from_a_parallel_loop_reaches_the_job() {
        use rayon::prelude::*;
        let p = Progress::new();
        in_background_with(Some(p.clone()), || {
            let rep = reporter();
            (0..64).into_par_iter().for_each(|i| {
                if i == 63 {
                    rep(0.75, "Testing");
                }
            });
        });
        assert_eq!(p.get(), (0.75, "Testing".to_string()));
    }

    #[test]
    fn a_bright_disc_over_half_the_pattern_is_found() {
        let (n, r) = (64usize, 26.0);
        let mean: Vec<f32> = (0..n * n).map(|i| if ((i % n) as f64 + 0.5 - 30.0).hypot((i / n) as f64 + 0.5 - 33.0) < r { 100.0 } else { 1.0 }).collect();
        assert!(mean.iter().filter(|v| **v > 50.0).count() > n * n / 2);
        let (c, got) = bright_disc(&mean, [n, n]).expect("found");
        assert!((c[0] - 30.0).abs() < 0.5 && (c[1] - 33.0).abs() < 0.5, "{c:?}");
        assert!((got - r).abs() < 0.5, "{got}");
        // A small one still is.
        let small: Vec<f32> = (0..n * n).map(|i| if ((i % n) as f64 + 0.5 - 32.0).hypot((i / n) as f64 + 0.5 - 32.0) < 8.0 { 50.0 } else { 2.0 }).collect();
        assert!((bright_disc(&small, [n, n]).unwrap().1 - 8.0).abs() < 0.5);
            // The bright disc is found past a hot pixel.
        {
            // A 60 x 60 pattern: background 1, a disc of radius 10 at (35, 25) at 50, one pixel at 900.
            let mut m: Vec<f32> = (0..3600).map(|i| {
                let (x, y) = ((i % 60) as f64 + 0.5, (i / 60) as f64 + 0.5);
                if (x - 35.0).hypot(y - 25.0) < 10.0 { 50.0 } else { 1.0 }
            }).collect();
            m[5 * 60 + 5] = 900.0;
            let (c, r) = bright_disc(&m, [60, 60]).unwrap();
            assert!((c[0] - 35.0).abs() < 0.3 && (c[1] - 25.0).abs() < 0.3, "{c:?}");
            assert!((r - 10.0).abs() < 0.3, "{r}");
    
        }
    }

    #[test]
    fn a_detector_leaves_out_the_masked_pixels() {
        let disc = Detector::ring([4, 4], 2.0, 2.0, 0.0, 3.0);
        let n = disc.pixels.len();
        let mut mask = vec![false; 16];
        mask[5] = true;
        mask[6] = true;
        let kept = disc.clone().without(Some(&mask));
        assert_eq!(kept.pixels.len(), n - 2);
        assert!(kept.pixels.iter().all(|(i, _)| *i != 5 && *i != 6));
        assert_eq!(disc.clone().without(None).pixels.len(), n);
    }

    #[test]
    fn a_damaged_or_missing_side_file_is_no_record() {
        let dir = std::env::temp_dir().join(format!("stem_side_file_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let data = dir.join("scan_data.mib");
        std::fs::write(&data, b"x").unwrap();
        assert_eq!(microscope(&data), Microscope::default());
        std::fs::write(dir.join("scan.hdf"), b"\x89HDF\r\n\x1a\n not really").unwrap();
        assert_eq!(microscope(&data), Microscope::default());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_coarse_image_reads_no_more_patterns_than_asked() {
        for (sh, sw) in [(254, 255), (1, 65_000), (1, 262_144), (3, 50_000), (64, 64), (1, 1)] {
            let step = coarse_step(sh, sw, 4096);
            let reads = sh.div_ceil(step) * sw.div_ceil(step);
            assert!(reads <= 4096, "{sh} x {sw}: {reads}");
            // And not far fewer: one step less would be too many.
            assert!(step == 1 || sh.div_ceil(step - 1) * sw.div_ceil(step - 1) > 4096, "{sh} x {sw}: step {step}");
        }
    }

    #[test]
    fn an_image_is_the_same_however_it_is_made() {
        // 5 x 7 scan positions of 6 x 6 patterns.
        let (scan, det) = ([5, 7], [6, 6]);
        let n = 35;
        let data: Vec<f32> = (0..36 * n).map(|t| ((t * 37) % 23) as f32).collect();
        let held = Held::from_f32(scan, det, data);
        let totals = held.totals();
        let direct = |d: &Detector| held.images(std::slice::from_ref(d)).remove(0);
        let small = Detector::ring(det, 3.0, 3.0, 0.0, 1.5);
        let mut big = Detector::ring(det, 3.0, 3.0, 0.5, 9.0);
        big.pixels[3].1 = 0.25;
        for (to, from) in [(&small, None), (&big, None), (&big, Some(&small)), (&small, Some(&big))] {
            let want = direct(to);
            let from_img = from.map(|f| direct(f));
            let got = held.image_of(to, from.zip(from_img.as_deref()), Some(&totals));
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-3, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn counts_are_summed_exactly() {
        // Whole-number counts add up as integers: the same as one after another in f32 while the
        // total stays within f32's whole numbers, exact beyond (where f32 rounded).
        let small: Vec<u16> = (0..1000).map(|i| (i * 7 % 300) as u16).collect();
        let f32_sum = small.iter().map(|v| *v as f32).sum::<f32>() as f64;
        assert_eq!(<u16 as Cell>::run_sum(&small), f32_sum);
        let bytes: Vec<u8> = (0..1000).map(|i| (i * 13 % 256) as u8).collect();
        assert_eq!(<u8 as Cell>::run_sum(&bytes), bytes.iter().map(|v| *v as f64).sum::<f64>());
        let large = vec![65535u16; 4097];
        assert_eq!(<u16 as Cell>::run_sum(&large), 65535.0 * 4097.0);
    }

    #[test]
    fn a_region_s_patterns_sum_the_same_however_it_is_made() {
        // 6 x 9 scan positions of 4 x 5 patterns, held as read and rebuilt from two components.
        let (scan, det) = ([6, 9], [4, 5]);
        let n = 54;
        let data: Vec<f32> = (0..20 * n).map(|t| ((t * 37) % 23) as f32).collect();
        let held = Held::from_f32(scan, det, data);
        let maps: Vec<Vec<f32>> = (0..2).map(|k| (0..n).map(|i| ((i * (k + 3)) % 7) as f32 - 2.0).collect()).collect();
        let pats: Vec<Vec<f32>> = (0..2).map(|k| (0..20).map(|p| ((p * (k + 5)) % 9) as f32 * 0.5).collect()).collect();
        let rank = Held::rank(scan, det, 1, (0..20).map(|p| p as f32).collect(), pats, maps);
        for h in [&held, &rank] {
            let brute = |r: [usize; 4]| -> Vec<f64> {
                let mut s = vec![0f64; 20];
                for y in r[0]..r[2].min(6) {
                    for x in r[1]..r[3].min(9) {
                        for (a, v) in s.iter_mut().zip(h.pattern(y, x)) {
                            *a += v as f64;
                        }
                    }
                }
                s
            };
            let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3 * (1.0 + y.abs()));
            // One position, a small region (directly), most of the scan (from the whole), past the
            // edge, and empty.
            for r in [[2, 3, 3, 4], [1, 1, 3, 4], [0, 0, 6, 8], [4, 7, 20, 20], [3, 3, 3, 5]] {
                assert!(close(&h.patterns_sum(r, None), &brute(r)), "{r:?}");
            }
            // A region dragged out a strip at a time, each from the last.
            let mut last = ([1, 1, 2, 2], brute([1, 1, 2, 2]));
            for r in [[1, 1, 3, 2], [1, 1, 3, 4], [1, 1, 5, 7], [2, 1, 5, 6], [0, 0, 1, 1]] {
                let got = h.patterns_sum(r, Some((last.0, &last.1)));
                assert!(close(&got, &brute(r)), "{r:?}");
                last = (r, got);
            }
        }
        assert_eq!(minus([0, 0, 4, 4], [1, 1, 3, 3]).iter().map(|r| area(*r)).sum::<usize>(), 12);
        assert_eq!(minus([0, 0, 4, 4], [5, 5, 6, 6]), vec![[0, 0, 4, 4]]);
        assert!(minus([1, 1, 3, 3], [0, 0, 4, 4]).is_empty());
    }

    #[test]
    fn merlin_rows_are_found_from_the_frame_times() {
        // 21 frames, then rows of 6 frames 0.6 ms apart, each followed by a 40 ms flyback.
        let mut t = Vec::new();
        let mut now = 0.0;
        for i in 0..21 {
            t.push(Some(now));
            now += if i == 9 || i == 20 { 0.04 } else { 0.0006 };
        }
        for _ in 0..5 {
            for k in 0..6 {
                t.push(Some(now));
                now += if k == 5 { 0.04 } else { 0.0006 };
            }
        }
        assert_eq!(mib_rows(&t), Some((21, 6)));
        // Evenly spaced: no rows found.
        assert_eq!(mib_rows(&(0..50).map(|i| Some(i as f64 * 0.001)).collect::<Vec<_>>()), None);
        assert_eq!(mib_time(b"MQ1,000001,00768,04,0512,0512,U08,   2x2,0F,2024-01-26 09:49:54.409794,0.0006"), Some(9.0 * 3600.0 + 49.0 * 60.0 + 54.409794));
    }

    #[test]
    fn a_merlin_scan_with_flyback_frames_is_held_binned_as_its_frames_say() {
        // 8-bit 8 x 8 frames behind 64-byte headers: 3 frames before the scan, then 5 rows of 6
        // with one flyback frame each, so a row's frames are read together and never past it.
        let dir = std::env::temp_dir().join(format!("stem_mib_rows_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rows.mib");
        let (skip, row, sw, sh, side) = (3usize, 7usize, 6usize, 5usize, 8usize);
        let n = skip + sh * row;
        let px = |f: usize, p: usize| ((f * 31 + p * 7 + f * p) % 256) as u8;
        let mut bytes = Vec::new();
        for f in 0..n {
            bytes.extend([b'H'; 64]);
            bytes.extend((0..side * side).map(|p| px(f, p)));
        }
        std::fs::write(&path, bytes).unwrap();
        let c = Cube { scan: [sh, sw], det: [side, side], px: Px::U8, scan_step: None, det_step: None, mask: None, quad: false, data: Data::open(&path).unwrap(), frames: Frames::Strided { first: 64, stride: 64 + 64, big: true, skip, row } };
        for bin in [1, 2, 3, 4, 8] {
            let held = c.hold(bin, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
            let d = side / bin;
            for y in 0..sh {
                for x in 0..sw {
                    let f = skip + y * row + x;
                    let want: Vec<f32> = (0..d * d)
                        .map(|q| {
                            let (oy, ox) = (q / d, q % d);
                            (0..bin * bin).map(|k| px(f, (oy * bin + k / bin) * side + ox * bin + k % bin) as f32).sum()
                        })
                        .collect();
                    assert_eq!(held.pattern(y, x), want, "bin {bin}, scan ({y}, {x})");
                }
            }
        }
        drop(c);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_merlin_file_that_grows_is_read_again() {
        // 8-bit 2 x 2 frames without times: a square scan of them.
        let dir = std::env::temp_dir().join(format!("stem_mib_grow_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("grow.mib");
        let frames = |n: usize| -> Vec<u8> {
            let mut b = Vec::new();
            for f in 0..n {
                let mut h = format!("MQ1,{:06},00064,01,0002,0002,U08,   1x1", f + 1).into_bytes();
                h.resize(64, b' ');
                b.extend(h);
                b.extend([f as u8; 4]);
            }
            b
        };
        std::fs::write(&path, frames(36)).unwrap();
        assert_eq!(open(&path).unwrap().scan, [6, 6]);
        assert_eq!(open(&path).unwrap().scan, [6, 6]);
        std::fs::write(&path, frames(49)).unwrap();
        assert_eq!(open(&path).unwrap().scan, [7, 7]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_merlin_file_reads_frame_by_frame() {
        // Four 3 x 2 frames of big-endian 16-bit pixels, each behind a 64-byte header.
        let dir = std::env::temp_dir().join(format!("stem_mib_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.mib");
        let mut bytes = Vec::new();
        for f in 0..4u16 {
            let mut h = format!("MQ1,{:06},00064,01,0002,0003,U16,   1x1,01,2024-01-26", f + 1).into_bytes();
            h.resize(64, b' ');
            bytes.extend(h);
            for p in 0..6u16 {
                bytes.extend((f * 100 + p * 300).to_be_bytes());
            }
        }
        std::fs::write(&path, bytes).unwrap();
        let c = open(&path).unwrap();
        assert_eq!((c.scan, c.det, c.px.bytes(), c.quad), ([2, 2], [3, 2], 2, false));
        // Read through file handles, then from a map of the file where it is made (Windows, an
        // internal disk), and with handles only, as from a network share: the same frames.
        let frames: Vec<Vec<f32>> = (0..4).map(|i| c.frame(i).unwrap()).collect();
        c.map_now();
        assert_eq!(c.mapped(), c.data.map.is_some());
        set_handles_only(true);
        let h = open(&path);
        set_handles_only(false);
        let h = h.unwrap();
        h.map_now();
        assert!(!h.mapped());
        for (i, f) in frames.iter().enumerate() {
            assert_eq!(&c.frame(i).unwrap(), f);
            assert_eq!(&h.frame(i).unwrap(), f);
        }
        // The cross with a half-width of 1: on these 3 x 2 patterns, rows 0 and 1 and both
        // columns, so every pixel.
        let m = c.mask_binned(1, Some(1)).unwrap();
        assert_eq!(m, vec![true, true, true, true, true, true]);
        assert!(c.mask_binned(1, None).is_none());
        assert_eq!(c.pattern(1, 0).unwrap(), vec![200.0, 500.0, 800.0, 1100.0, 1400.0, 1700.0]);
        // Cut short, as when the drive goes: through the handles, an error, not the end of the
        // program. (A file mapped on Windows can't be cut short.)
        drop(c);
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(64 + 12 + 30).unwrap();
        assert!(h.frame(3).is_err());
        // Held anyway: the frames that can't be read are left at 0 and counted.
        let held = h.hold(1, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
        assert_eq!(held.unread.0, 3);
        assert_eq!(held.pattern(0, 0), frames[0]);
        assert!(held.pattern(1, 1).iter().all(|v| *v == 0.0));
        drop(h);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(mib_header(b"HDR,").is_err());
    }

    #[test]
    fn held_data_gives_the_same_images_and_patterns_as_the_file() {
        // A 3 x 5 scan of 4 x 6 patterns, in a Merlin file: every value different.
        let dir = std::env::temp_dir().join(format!("stem_held_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("held.mib");
        let mut bytes = Vec::new();
        for f in 0..15u32 {
            let mut h = format!("MQ1,{:06},00064,01,0006,0004,U16,   1x1", f + 1).into_bytes();
            h.resize(64, b' ');
            bytes.extend(h);
            for p in 0..24u32 {
                bytes.extend(((f * 31 + p * 7) % 1000).to_be_bytes()[2..].to_vec());
            }
        }
        std::fs::write(&path, bytes).unwrap();
        let mut c = open(&path).unwrap();
        c.set_scan(3, 5, 0);
        let held = c.hold(1, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
        for (y, x) in [(0, 0), (1, 3), (2, 4)] {
            assert_eq!(held.pattern(y, x), c.pattern(y, x).unwrap());
        }
        let d = Detector::ring(c.det, 3.0, 2.0, 0.0, 1.6);
        let pass = c.pass(std::slice::from_ref(&d), &Stop::never()).unwrap();
        let sums = c.sums(&Stop::never()).unwrap();
        assert_eq!(sums[7], c.frame(7).unwrap().iter().sum::<f32>());
        // Coarse: from one pattern in each 2 x 2 square, the middle one.
        let coarse = c.coarse_sums(4, &Stop::never()).unwrap();
        assert_eq!((coarse[0], coarse[6]), (sums[6], sums[6]));
        // Holding writes the exact totals.
        let live: Vec<std::sync::atomic::AtomicU32> = (0..15).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
        c.hold_with(1, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0), Some(&live)).unwrap();
        assert_eq!(f32::from_bits(live[7].load(std::sync::atomic::Ordering::Relaxed)), sums[7]);
        assert_eq!(held.images(std::slice::from_ref(&d))[0], pass.images[0]);
        for (a, b) in held.mean.iter().zip(&pass.mean) {
            assert!((a - b).abs() < 1e-3, "{a} {b}");
        }
        // Moving the detector by its change gives the moved detector's image.
        let moved = Detector::ring(c.det, 3.5, 2.5, 0.5, 2.0);
        let mut img = held.images(std::slice::from_ref(&d))[0].clone();
        held.add_pixels(&mut img, &change(&d, &moved));
        assert_eq!(img, held.images(&[moved])[0]);
        // Binned 2 x 2: each pattern pixel is the sum of four.
        let b2 = c.hold(2, &Stop::never(), &std::sync::atomic::AtomicUsize::new(0)).unwrap();
        let full = c.pattern(1, 2).unwrap();
        assert_eq!(b2.det, [2, 3]);
        assert_eq!(b2.pattern(1, 2)[0], full[0] + full[1] + full[6] + full[7]);
        // The totals and mean added up while holding: as passes over the held data give them.
        for h in [&held, &b2] {
            let pats: Vec<Vec<f32>> = (0..15).map(|i| h.pattern(i / 5, i % 5)).collect();
            let totals: Vec<f32> = pats.iter().map(|p| p.iter().fold(0f32, |a, v| a + v)).collect();
            assert_eq!(h.totals(), totals);
            let mean: Vec<f32> = (0..h.det[0] * h.det[1]).map(|q| (pats.iter().map(|p| p[q] as f64).sum::<f64>() / 15.0) as f32).collect();
            assert_eq!(h.mean, mean);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shuffled_bytes_go_back_in_order() {
        // Two 16-bit numbers, 0x0201 and 0x0403, shuffled: low bytes first, then high bytes.
        assert_eq!(unshuffle(&[1, 3, 2, 4], 2), vec![1, 2, 3, 4]);
    }

    #[test]
    fn a_disc_and_a_ring_collect_the_right_pixels() {
        let disc = Detector::ring([10, 10], 5.0, 5.0, 0.0, 2.0);
        // Centres within 2 of (5, 5): the 4 x 4 block from 3.5 to 6.5, less its corners at 2.12.
        assert_eq!(disc.pixels.len(), 12);
        let ring = Detector::ring([10, 10], 5.0, 5.0, 2.0, 3.0);
        assert!(ring.pixels.iter().all(|(p, _)| !disc.pixels.iter().any(|(q, _)| q == p)));
        // Off the edge, only the pixels inside count.
        let corner = Detector::ring([10, 10], 0.0, 0.0, 0.0, 2.0);
        assert_eq!(corner.pixels.len(), 3);
    }
}
