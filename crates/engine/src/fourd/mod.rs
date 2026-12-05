//! 4D-STEM: a diffraction pattern at every scan position. The data is far larger than an image
//! (one MoS2 scan here is 254 x 255 patterns of 515 x 515, 17 GB), so it is never read whole:
//! frames are read one at a time, and the scan images come from one pass over all of them,
//! spread over every core.
//!
//! Read so far:
//! - HyperSpy and pyxem files (`.hspy`, `.hdf5`, `.h5`) whose signal has two navigation and two
//!   signal axes, with each frame stored as it is or compressed with deflate (and shuffle) or
//!   Blosc.
//! - Merlin `.mib` files of assembled frames (`U08`, `U16`, `U32`): each frame is a text header
//!   and big-endian pixels. The scan's shape isn't in the file. Each header has the frame's time:
//!   a row ends where the time to the next frame is much longer (the beam flying back), and the
//!   frame before that gap, which also collects counts during the flyback, is left out. Frames
//!   before the first regular row are left out too. Without such gaps, the scan is taken as
//!   square when the number of frames is a square, else one row.

use std::path::Path;

use rayon::prelude::*;

mod bin;
mod mib;
pub mod com;
pub mod boxes;
mod full;
pub mod mask;
pub mod packed;
pub mod parallax;
pub mod prep;
pub mod profile;
pub(crate) mod read;
pub mod reduce;
pub mod shapes;
pub mod ssb;

pub use full::{FullParts, Packed};
use bin::{Cell, bin_bytes_into, bin_into};
pub(crate) use mib::open_mib;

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

/// A chunk pipeline with Blosc (HDF5 filter 32001) in it, as written, and for each frame the
/// filters its chunk skipped (bit `k` for the pipeline's filter `k`).
struct Blosc {
    pipeline: rust_hdf5::FilterPipeline,
    skipped: Vec<u32>,
}

/// Where each frame's bytes are.
enum Frames {
    /// One HDF5 chunk per frame, in scan order: its address and stored size, and the filters to
    /// undo (shuffle, then deflate, as applied on writing). A pipeline with Blosc in it is undone
    /// by rust-hdf5's decoders instead (`blosc`).
    Chunks { at: Vec<(u64, u64)>, deflate: bool, shuffle: bool, blosc: Option<Box<Blosc>> },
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

/// Scan positions summed together by one core.
const SPAN: usize = 4096;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// How far a background job has got (`task::Progress`, which every background task has).
pub use crate::task::Progress;

thread_local! {
    static CURRENT: std::cell::RefCell<Option<std::sync::Arc<Progress>>> = const { std::cell::RefCell::new(None) };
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
/// beside the data (`name.hdf` beside `name_data.mib` or `name_data.hdf5`, `name_metadata.hdf`
/// beside `name_4D.hdf5`).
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

/// Open a 4D-STEM file: by its format (`crate::formats`), and any other file as HDF5.
pub fn open(path: &Path) -> Result<Cube, String> {
    crate::formats::of(path).and_then(|f| f.open_4d(path)).unwrap_or_else(|| open_hdf5(path))
}

/// HDF5's filter number for Blosc.
const BLOSC_FILTER: u16 = 32001;

mod data;
mod cube;
mod hold;
mod held;
mod progress;
mod microscope;
mod hdf5;
pub use {held::*, progress::*, microscope::*};
pub(crate) use hdf5::*;
use hold::*;

#[cfg(test)]
mod tests;
