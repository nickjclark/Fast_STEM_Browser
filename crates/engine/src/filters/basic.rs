//! The built-in filters. Each is one small `Filter` implementation that calls a kernel; register
//! new ones in `Registry::builtin`.

use rayon::prelude::*;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::dsp::{BandShape, Shape};
use super::tool_data::{Chart, FftMask, Series, Table, ToolData};
use super::{Cx, Filter, FilterError, ImageInfo, Kind, OpensOn, Outputs, ParamDef, Params, Plane, Plot, Stop, Unit, Value, WeakData, dsp, mains, restore, scanline, spectral};
use crate::fmt_len;

type Out = Result<Vec<f32>, FilterError>;

#[allow(clippy::too_many_arguments)]
fn num(label: &'static str, min: f64, max: f64, log: bool, int: bool, unit: Unit, default: f64) -> ParamDef {
    ParamDef { label, kind: Kind::Num { min, max, log, int, unit }, default: Value::Num(default), show_if: None }
}

fn choice(label: &'static str, options: &'static [&'static str], default: usize) -> ParamDef {
    ParamDef { label, kind: Kind::Choice(options), default: Value::Choice(default), show_if: None }
}

fn when(mut d: ParamDef, param: usize, values: &'static [usize]) -> ParamDef {
    d.show_if = Some((param, values));
    d
}

/// A length for display: calibrated when the image is, in pixels otherwise.
pub fn show_len(v: f64, info: &ImageInfo) -> String {
    if info.calibrated() { fmt_len(v, &info.unit) } else { format!("{v:.1} px") }
}

/// A period as a length and a spatial frequency: "0.25 nm · 4.00 /nm".
pub fn show_period(v: f64, info: &ImageInfo) -> String {
    match info.nm_per_px() {
        Some(nm) => {
            let d = v / info.px_len() * nm;
            let text = |x: f64| if x >= 100.0 { format!("{x:.0}") } else if x >= 10.0 { format!("{x:.1}") } else if x >= 1.0 { format!("{x:.2}") } else { format!("{x:.3}") };
            format!("{} nm · {} /nm", text(d), text(1.0 / d))
        }
        None => format!("{v:.1} px · {:.3} /px", 1.0 / v),
    }
}

const SHAPES_2: &[&str] = &["Square", "Circle"];
const SHAPES_3: &[&str] = &["Square", "Circle", "Gaussian"];

/// A radius in pixels of the plane being processed.
fn scaled_radius(r: f64, step: f64) -> usize {
    (r / step).round() as usize
}

/// Window sizes are odd.
fn odd(v: f64) -> usize {
    (v.round() as usize).max(1) | 1
}

// ---------------------------------------------------------------- Gaussian

pub struct Gaussian;

// ---------------------------------------------------------------- median

pub struct Median;

// ---------------------------------------------------------------- local Wiener

/// Wiener filtering in the image rather than its FFT (Nick, 28 Nov): each pixel moves towards its
/// window's mean as far as the window's variance is noise.
/// Local Wiener. Each window's mean and variance, which only Radius changes, are kept between
/// moves of Strength.
#[derive(Default)]
pub struct LocalWiener {
    moments: Kept<dsp::Moments>,
}

// ---------------------------------------------------------------- non-local means

pub struct NonLocalMeans;

// ---------------------------------------------------------------- FFT filter

/// One NaN or infinite pixel would turn a Fourier transform's whole output into NaN.
fn require_finite(p: &Plane) -> Result<(), FilterError> {
    if p.data.par_iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(FilterError::Msg("Image has NaN or infinite values".into()))
    }
}

/// For filters where one bad pixel would reach far beyond its neighbours.
fn require_finite_for(p: &Plane, what: &str) -> Result<(), FilterError> {
    if p.data.par_iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(FilterError::Msg(format!("Image has NaN or infinite values ({what})")))
    }
}

/// Work a filter keeps between moves of its sliders, for the last two images it ran on, newest
/// first: two, because a large image's reduced preview runs before it at every move. Only for
/// the window's work (a video or a save goes through every frame once, and keeping each would
/// push out the window's), only up to [`KEEP_BYTES`], and only while free memory is four times
/// what it takes. Parts of images that are gone are let go.
pub(crate) struct Kept<T> {
    v: Mutex<Vec<(WeakData, (usize, usize), u64, Arc<T>)>>,
}

impl<T> Default for Kept<T> {
    fn default() -> Self {
        Kept { v: Mutex::new(Vec::new()) }
    }
}

/// The most one piece of kept work may take: Strain's at 4096 px is 268 MB.
const KEEP_BYTES: u64 = 320 << 20;

impl<T> Kept<T> {
    /// The work kept for `p`, or `make` run and its result kept; `None` when it may not be kept
    /// (`bytes`, about what it takes, says whether it may), and nothing is made.
    pub(crate) fn get(&self, p: &Plane, bytes: u64, make: impl FnOnce() -> Result<T, FilterError>) -> Result<Option<Arc<T>>, FilterError> {
        self.get_for(p, 0, bytes, make)
    }

    /// As [`Kept::get`], for work that also depends on settings: `key` stands for them.
    pub(crate) fn get_for(&self, p: &Plane, key: u64, bytes: u64, make: impl FnOnce() -> Result<T, FilterError>) -> Result<Option<Arc<T>>, FilterError> {
        {
            let mut kept = self.v.lock().unwrap();
            kept.retain(|(w, ..)| w.alive());
            if let Some(i) = kept.iter().position(|(w, size, k, _)| *k == key && *size == (p.w, p.h) && w.is(&p.data)) {
                let e = kept.remove(i);
                let t = e.3.clone();
                kept.insert(0, e);
                return Ok(Some(t));
            }
            if crate::priority_level() >= 2 || bytes > KEEP_BYTES {
                return Ok(None);
            }
            if crate::memory_free(0).is_some_and(|free| free < 4 * bytes) {
                kept.clear();
                return Ok(None);
            }
            // The oldest let go before this one is made, so no more than two are held.
            kept.truncate(1);
        }
        let t = Arc::new(make()?);
        let mut kept = self.v.lock().unwrap();
        kept.insert(0, (p.data.downgrade(), (p.w, p.h), key, t.clone()));
        kept.truncate(2);
        Ok(Some(t))
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.v.lock().unwrap().len()
    }
}

/// Low-, high- or band-pass through the image's cosine transform, which is kept between moves
/// of the sliders (only the band changes): at 4096 px about half the filter's time.
#[derive(Default)]
pub struct FftFilter {
    coefficients: Kept<Vec<f32>>,
}

const FFT_MODES: &[&str] = &["Low-pass", "High-pass", "Band-pass"];
/// The FFT filter's settings.
const FFT_KEEP: usize = 0;
const FFT_SHARPNESS: usize = 1;
const FFT_FINE: usize = 2;
const FFT_COARSE: usize = 3;
/// Never shown: which part of the image the filter gives, set by the graph's outputs.
const FFT_OUTPUT: usize = 4;
const FFT_OUTPUTS: &[&str] = &["Result", "Low", "Band", "High"];
const FFT_LOW: usize = 1;
const FFT_BAND: usize = 2;
const FFT_HIGH: usize = 3;

// ---------------------------------------------------------------- Wiener / ABSF

/// Wiener and ABSF, one filter (Nick, 28 Nov): both measure the noise in each ring of the FFT and
/// take it off every bin, Wiener from the power (gain `(P - strength x N) / P`), ABSF from the
/// amplitude (`strength x sqrt(pi / 4 x N)` off each amplitude, keeping the phase).
#[derive(Default)]
pub struct FourierNoise {
    /// The part that doesn't depend on Strength (see `spectral::FourierPrep`), so a move of the
    /// slider doesn't make it again.
    kept: Kept<spectral::FourierPrep>,
}

/// Images larger than this many pixels (a little over 4096 x 4096) aren't kept: at 4096 px the
/// kept part is about 150 MB.
pub(crate) const FOURIER_KEEP_PIXELS: usize = 4608 * 4608;

/// The setting choosing Wiener (0) or ABSF (1).
pub const FOURIER_METHOD: usize = 1;
const FOURIER_METHODS: &[&str] = &["Power (Wiener)", "Amplitude (ABSF)"];

// ---------------------------------------------------------------- background flatten

pub struct Flatten;

const FLATTEN_METHODS: &[&str] = &["Fitted plane", "Polynomial", "Large Gaussian", "Rolling ball"];

// ---------------------------------------------------------------- scan lines

/// What the last full-size run measured, for the window. It doesn't keep the image alive.
struct LineFit {
    input: WeakData,
    key: (bool, bool, bool, u32),
    offsets: Arc<Vec<f32>>,
    shifts: Arc<Vec<f32>>,
}

#[derive(Default)]
pub struct ScanLines {
    /// The last few runs' measurements, the latest last: every layer, video run and save shares
    /// this one filter object, and with one kept they threw each other's away.
    last: Mutex<Vec<LineFit>>,
    /// Each line's shift at full Strength, for rows (key 0) or columns (1): a Strength move
    /// needn't measure it again (at 2048 px most of the correction's time).
    shifts: Kept<Vec<f32>>,
}

/// Runs of scan-line correction kept.
const KEPT_LINE_FITS: usize = 3;

const SCAN_DIR: &[&str] = &["Rows", "Columns"];
const OFF_ON: &[&str] = &["Off", "On"];
const SCAN_VIEW: &[&str] = &["Corrected", "What was removed"];

// ---------------------------------------------------------------- mains noise

/// How a measurement ended.
#[derive(Clone)]
enum MainsEnd {
    Measured(Arc<mains::Measured>),
    Stopped,
    Crashed,
}

/// A measurement, running or finished. It carries on when a newer request arrives with the same
/// input, so dragging Strength doesn't keep restarting it and later moves don't repeat it.
#[derive(Clone)]
struct MainsJob {
    input: Plane,
    timing: mains::Timing,
    orders: Vec<u32>,
    cancel: Arc<AtomicBool>,
    progress: Arc<AtomicU32>,
    done: Arc<Mutex<Option<MainsEnd>>>,
    /// Requests waiting for it. It is only ever stopped when there are none.
    waiting: Arc<AtomicUsize>,
}

/// Counts a request as waiting for a job until it returns, however it returns.
struct MainsWait(Arc<AtomicUsize>);

/// Finished measurements kept for reuse when nobody is waiting for them.
const MAINS_KEPT: usize = 2;

/// The window, a video run and a save can all be measuring different images at once, so each
/// input has its own job.
#[derive(Default)]
pub struct Mains {
    jobs: Mutex<Vec<MainsJob>>,
}

const MAINS_HZ: &[&str] = &["50 Hz", "60 Hz"];
/// Mains' dwell time and flyback, and its line sync.
const MAINS_TIMES: [usize; 2] = [5, 6];
const MAINS_SYNC: usize = 7;
const MAINS_DIR: &[&str] = &["Sideways", "Sideways + vertical"];

/// Points along the wobble curve, and at most this many lines in the size plot.
const WOBBLE_POINTS: usize = 1200;
const SCAN_POINTS: usize = 1024;

// ---------------------------------------------------------------- despike

/// Despike. The local median, each pixel's deviation from it and the threshold's scale, which
/// only Radius and the window's shape change, are kept between moves of Threshold.
#[derive(Default)]
pub struct Despike {
    prepared: Kept<dsp::DespikePrep>,
}

/// Images up to this many pixels have Despike's preparation run to its end whatever arrives
/// meanwhile: a reduced preview is about a megapixel.
const PREPARE_THROUGH: usize = 2_000_000;

// ---------------------------------------------------------------- CLAHE

pub struct Clahe;

// ---------------------------------------------------------------- Sobel

pub struct Sobel;

// ---------------------------------------------------------------- local entropy

pub struct Entropy;

// ---------------------------------------------------------------- channel mix

pub struct ChannelMix;

// ---------------------------------------------------------------- joins: Mask and Blend

/// The setting of Mask naming the level it applies to.
pub const MASK_APPLY: usize = 0;
const MASK_THRESHOLD: usize = 1;
const MASK_KEEP: &[&str] = &["Bright", "Dark"];
const MASK_OUTPUT: usize = 5;
const MASK_OUTPUTS: &[&str] = &["Masked", "Mask"];

/// Keeps a level of the stack (Apply to) where this filter's input is bright, or dark, and takes
/// the rest away by Strength: the input decides, so a blurred or smoothed copy below it can mask
/// the original. Threshold in % of the input's range, or Auto (Otsu's split); Softness, also in
/// %, makes the edge a ramp.
pub struct Mask;

/// The setting of Blend naming the level mixed in.
pub const BLEND_WITH: usize = 0;

/// This filter's input mixed with a level of the stack below it: Amount 0 is the input, 1 the
/// level (the original, by default: how much of a filter to keep).
pub struct Blend;

mod smooth;
mod fourier;
mod lines;
mod tone;
mod combine;

#[cfg(test)]
#[path = "basic_tests.rs"]
mod tests;
