//! The FFT shown beside the image. This is for looking only: nothing here reaches a filter or a
//! saved file.
//!
//! The recipe is the one validated in the Python app: bin large images so that the whole field is
//! used, apply a Hann window, zero-pad to twice the size, and take the magnitude, with no mean
//! removed and no log. Black is the floor, and white is the brightest pixel outside a small disc
//! around the centre. Gamma 0.3 is applied to the data when drawing.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use rayon::prelude::*;

use super::dsp::Res;
use super::{Stop, spectral};
use crate::fft;
use crate::loader::Loaded;
use crate::thumb::ThumbMeta;

/// Lattice work never needs frequencies finer than about 30 pm.
pub const MAX_FREQ_INV_NM: f64 = 1.0 / 0.030;
/// Largest side of the padded FFT.
pub const MAX_PAD: usize = 4096;
/// Largest side of the picture sent to the GPU. A larger FFT is reduced by RMS for display.
pub const MAX_PICTURE: usize = 2048;
/// A calibrated FFT opens showing frequencies up to this, in 1/nm, from the centre to the pane's
/// nearer edge: the same range at every magnification, so spots of one lattice land in one place.
pub const OPEN_PER_NM: f64 = 10.0;
/// An uncalibrated FFT opens showing this fraction of its width either side of the centre.
pub const OPEN_FRACTION: f64 = 0.18;

/// How far an FFT view reaches when it opens, from the centre to the pane's nearer edge: in 1/nm,
/// or 1/px if uncalibrated. `nyquist` is in cycles per image pixel. An image that doesn't reach
/// `OPEN_PER_NM` opens on its whole FFT.
pub fn open_span(nm_per_px: Option<f64>, nyquist: f64) -> f64 {
    match nm_per_px.filter(|nm| *nm > 0.0 && nm.is_finite()) {
        Some(nm) => OPEN_PER_NM.min(nyquist / nm),
        None => OPEN_FRACTION * 2.0 * nyquist,
    }
}
/// Histograms of the FFT are spaced by this power of the normalised value, so that the background
/// doesn't all land in the first bin.
pub const HIST_POWER: f32 = 0.3;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum Window {
    #[default]
    Hann,
    Blackman,
    Off,
}

impl Window {
    pub const ALL: [Window; 3] = [Window::Hann, Window::Blackman, Window::Off];
    pub fn name(self) -> &'static str {
        match self {
            Window::Hann => "Hann",
            Window::Blackman => "Blackman",
            Window::Off => "Off",
        }
    }
    pub(crate) fn weights(self, n: usize) -> Vec<f32> {
        let tau = std::f64::consts::TAU;
        let m = n.saturating_sub(1).max(1) as f64;
        (0..n)
            .map(|i| {
                let t = tau * i as f64 / m;
                (match self {
                    Window::Hann => 0.5 - 0.5 * t.cos(),
                    Window::Blackman => 0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos(),
                    Window::Off => 1.0,
                }) as f32
            })
            .collect()
    }
    /// The window as a function of the distance from the middle, `t` 0 at the centre and 1 at the
    /// edge of the disc: for a round region.
    fn radial(self, t: f64) -> f32 {
        if t > 1.0 {
            return 0.0;
        }
        let a = std::f64::consts::PI * t;
        (match self {
            Window::Hann => 0.5 + 0.5 * a.cos(),
            Window::Blackman => 0.42 + 0.5 * a.cos() + 0.08 * (2.0 * a).cos(),
            Window::Off => 1.0,
        }) as f32
    }
    /// Half-width of the central peak, in bins of the unpadded transform.
    pub(crate) fn lobe(self) -> f64 {
        match self {
            Window::Hann => 2.0,
            Window::Blackman => 3.0,
            Window::Off => 1.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum Padding {
    None,
    #[default]
    Double,
    Quadruple,
}

impl Padding {
    pub const ALL: [Padding; 3] = [Padding::None, Padding::Double, Padding::Quadruple];
    pub fn name(self) -> &'static str {
        match self {
            Padding::None => "None",
            Padding::Double => "2x",
            Padding::Quadruple => "4x",
        }
    }
    fn factor(self) -> usize {
        match self {
            Padding::None => 1,
            Padding::Double => 2,
            Padding::Quadruple => 4,
        }
    }
}

/// How much to bin an image first: down to the frequency cap and so that the padded FFT fits.
pub fn bin_factor(w: usize, h: usize, nm_per_px: Option<f64>) -> usize {
    let by_freq = nm_per_px.filter(|s| *s > 0.0).map_or(1, |s| ((1.0 / (2.0 * s) / MAX_FREQ_INV_NM).floor() as usize).max(1));
    // Never more than the image: a pixel size in metres labelled nm asks for 1e8.
    by_freq.max(w.max(h).div_ceil(MAX_PAD / 2).max(1)).min(w.max(h).max(1))
}

/// The grid of an FFT: the same for the whole image and for any region of it, so that their
/// frequency bins line up.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Grid {
    pub bin: usize,
    /// Side of the padded transform.
    pub n: usize,
}

impl Grid {
    pub fn new(w: usize, h: usize, nm_per_px: Option<f64>, padding: Padding) -> Self {
        let bin = bin_factor(w, h, nm_per_px);
        let side = (w / bin).max(h / bin).max(8);
        let want = (side * padding.factor()).min(MAX_PAD).max(side);
        // Even, with only small prime factors.
        let n = (spectral::fft_size(want.div_ceil(2)) * 2).min(MAX_PAD.max(side + side % 2));
        Grid { bin, n }
    }
}

/// A rectangle of the image, in image pixels.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Area {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
}

/// Pixels to transform: one frame of an image, possibly a reduced copy of it.
#[derive(Clone)]
pub struct Pixels {
    pub data: Arc<Vec<f32>>,
    /// Where the frame starts in `data`.
    pub offset: usize,
    pub w: usize,
    pub h: usize,
    /// Image pixels per pixel of this copy.
    pub step: usize,
    /// Nanometres per image pixel, if calibrated.
    pub nm_per_px: Option<f64>,
}

impl Pixels {
    /// The frame's pixels, `w` x `h`; `None` if `data` doesn't hold that many from `offset`,
    /// which would be pixels labelled with another image's size.
    pub fn frame(&self) -> Option<&[f32]> {
        self.data.get(self.offset..self.offset + self.w * self.h)
    }
}

#[derive(Clone)]
pub struct Request {
    pub pixels: Pixels,
    /// In image pixels. `None` is the whole image.
    pub area: Option<Area>,
    pub window: Window,
    pub padding: Padding,
    /// Only the disc inside the area is used, through a round window.
    pub round: bool,
}

/// The display limits worked out from a picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    /// Normal: the floor, and the brightest value outside the central disc.
    pub min: f32,
    pub max: f32,
    /// Log: log10 of the median and of `max`.
    pub log_min: f32,
    pub log_max: f32,
    /// For a signed difference: the limit either side of zero.
    pub limit: f32,
}

/// An FFT ready to draw.
pub struct FftImage {
    /// The magnitude: `n` x `n`, zero frequency at pixel `n / 2`. For a difference, signed.
    pub mag: Arc<Vec<f32>>,
    pub n: usize,
    /// Cycles per image pixel from one FFT pixel to the next.
    pub df: f64,
    pub nm_per_px: Option<f64>,
    pub bin: usize,
    /// Radius of the central disc left out of the limits, in FFT pixels.
    pub dc_radius: f64,
    /// The picture for the GPU, and how many FFT pixels each of its pixels covers.
    pub picture: Arc<Loaded>,
    pub reduce: usize,
    pub levels: Levels,
    /// Histogram of the picture, for Normal and for Log.
    pub hist: [Vec<u32>; 2],
    /// What the transform covers, in image pixels.
    pub area: Area,
    pub whole: bool,
    /// A signed difference of two FFTs.
    pub signed: bool,
    pub ms: f64,
    /// For finding spots: made the first time one is clicked.
    spots: OnceLock<spectral::SpotMap>,
    /// The log-polar form: made the first time it is shown.
    polar: OnceLock<Option<Arc<Polar>>>,
}

impl FftImage {
    /// Cycles per image pixel at a position in the picture (pixel `i` spans `i` to `i + 1`).
    pub fn freq_at(&self, u: [f64; 2]) -> [f64; 2] {
        let f = |v: f64| (v * self.reduce as f64 - 0.5 - (self.n / 2) as f64) * self.df;
        [f(u[0]), f(u[1])]
    }

    /// The position in the picture of a frequency in cycles per image pixel.
    pub fn pos_of(&self, freq: [f64; 2]) -> [f64; 2] {
        let f = |v: f64| (v / self.df + 0.5 + (self.n / 2) as f64) / self.reduce as f64;
        [f(freq[0]), f(freq[1])]
    }

    /// The log-polar form, if it has been made.
    pub fn polar(&self) -> Option<Arc<Polar>> {
        self.polar.get().cloned().flatten()
    }

    /// A log-polar form was tried and this FFT can't have one: the central disc covers its range.
    pub fn polar_impossible(&self) -> bool {
        matches!(self.polar.get(), Some(None))
    }

    /// The highest frequency in the picture, in cycles per image pixel.
    pub fn nyquist(&self) -> f64 {
        self.n as f64 * 0.5 * self.df
    }
}

/// A spot must have this many times the power of the background at its spatial frequency to count.
pub const SPOT_RATIO: f64 = 10.0;

/// Fringes at a place on the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fringes {
    /// Phase of the wave at the centre, in radians: a bright line is at distance
    /// `(m - phase / 2 pi) * spacing` along the wave's direction, for whole numbers `m`.
    pub phase: f64,
    /// How clearly this wave is present under the ruler: about 1.4 for a pure wave, near 0 if not.
    pub clarity: f64,
}

/// Rows of this many output pixels are filled together, so that the transform is read in short
/// runs rather than a value at a time across it.
const CENTRE_BLOCK: usize = 32;

static NEXT_PICTURE: AtomicU64 = AtomicU64::new(1);

/// A piece of work for the FFT thread.
pub enum Work {
    Transform(Box<Request>),
    Difference(Arc<FftImage>, Arc<FftImage>),
    /// For tests: waits at the barrier, whatever it is told, then works as a transform.
    #[cfg(test)]
    Held(Box<Request>, Arc<std::sync::Barrier>),
}

/// A job, identified by its key.
pub struct Job {
    pub key: u64,
    pub work: Work,
}

/// Angles across a log-polar picture, covering 0 to 180 degrees once.
pub const POLAR_ANGLES: usize = 720;
/// Rows of a log-polar picture.
pub const POLAR_RADII: usize = 512;

/// An FFT in log-polar form: angle across, from 0 up to 180 degrees with no repeat (an FFT of a
/// real image is symmetric), and log |g| up, with the top row the highest frequency.
///
/// Each pixel of the FFT's half-plane is counted exactly once, in the cell it falls in. So a
/// profile is the plain mean over the FFT pixels in its band: the cells of the log scale, which
/// cover more FFT pixels at high frequency, don't change the relative height of peaks.
pub struct Polar {
    /// Radial range, in cycles per image pixel.
    pub r_min: f64,
    pub r_max: f64,
    sum: Vec<f64>,
    count: Vec<u32>,
    /// `POLAR_ANGLES` x `POLAR_RADII`.
    pub picture: Arc<Loaded>,
    pub levels: Levels,
    pub signed: bool,
    pub ms: f64,
}

/// A click on the FFT waiting to be matched to a spot.
struct SpotJob {
    id: u64,
    image: Arc<FftImage>,
    click: [f64; 2],
    reach: f64,
}

#[derive(Default)]
struct WorkerState {
    spot_jobs: Vec<SpotJob>,
    spots: Vec<(u64, Option<[f64; 2]>)>,
    /// FFTs wanted in log-polar form, and how many are being made.
    polar_jobs: Vec<Arc<FftImage>>,
    polar_busy: bool,
    /// FFTs that crashed: not tried again, since the same input would crash again.
    crashed: std::collections::HashSet<u64>,
    queue: Vec<Job>,
    running: Option<(u64, Arc<AtomicBool>)>,
    done: Vec<(u64, Arc<FftImage>)>,
    quit: bool,
}

struct WorkerShared {
    m: Mutex<WorkerState>,
    cv: Condvar,
    pool: rayon::ThreadPool,
    wake: Box<dyn Fn() + Send + Sync>,
}

/// Works out FFTs on one plain thread with a small pool of its own, so that it never competes with
/// reading images. Work no longer wanted is dropped.
pub struct FftWorker {
    sh: Arc<WorkerShared>,
}

mod compute;
mod rulers;
mod polar;
mod worker;
pub use {compute::*, rulers::*};
use {polar::*};

#[cfg(test)]
#[path = "fft_view_tests.rs"]
mod tests;
