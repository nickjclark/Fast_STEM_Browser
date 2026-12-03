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

impl Filter for Gaussian {
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "gaussian"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Gaussian blur"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![num("Sigma", 0.3, 128.0, true, false, Unit::Px, 2.0)]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        format!("σ {:.1} px", v[0].num())
    }
    fn reach(&self, v: &Params, _: &ImageInfo) -> Option<usize> {
        Some((4.0 * v[0].num() + 0.5) as usize)
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        // Decided on the full-size width, so a reduced preview and the full image agree.
        if dsp::gaussian_is_global(v[0].num()) {
            require_finite_for(p, "a Gaussian blur this wide")?;
        }
        Ok(dsp::gaussian(&p.data, p.w, p.h, v[0].num() / cx.step, cx.stop)?)
    }
}

// ---------------------------------------------------------------- median

pub struct Median;

impl Filter for Median {
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "median"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Median"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            num("Radius", 1.0, 25.0, false, true, Unit::Px, 1.0),
            choice("Window", SHAPES_2, 0),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let s = 2 * v[0].num() as usize + 1;
        if v[1].choice() == 1 { format!("circle, {s} px across") } else { format!("{s} × {s} px") }
    }
    fn reach(&self, v: &Params, _: &ImageInfo) -> Option<usize> {
        Some(v[0].num() as usize)
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        Ok(dsp::median_shaped(&p.data, p.w, p.h, scaled_radius(v[0].num(), cx.step), Shape::from_choice(v[1].choice()), cx.stop)?)
    }
}

// ---------------------------------------------------------------- local Wiener

/// Wiener filtering in the image rather than its FFT (Nick, 28 Nov): each pixel moves towards its
/// window's mean as far as the window's variance is noise.
/// Local Wiener. Each window's mean and variance, which only Radius changes, are kept between
/// moves of Strength.
#[derive(Default)]
pub struct LocalWiener {
    moments: Kept<dsp::Moments>,
}

impl Filter for LocalWiener {
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "local_wiener"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Wiener (local)"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![num("Radius", 1.0, 25.0, false, true, Unit::Px, 2.0), num("Strength", 0.0, 3.0, false, false, Unit::None, 1.0)]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let s = 2 * v[0].num() as usize + 1;
        format!("{s} × {s} px, strength {:.2}", v[1].num())
    }
    /// None: the noise level is the mean over the whole image, so a region alone gives another.
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        // The noise is the mean over the whole image: one bad pixel would reach everywhere.
        require_finite_for(p, "Wiener (local)")?;
        let r = scaled_radius(v[0].num(), cx.step);
        Ok(match self.moments.get_for(p, r as u64, 8 * p.data.len() as u64, || Ok(dsp::local_moments(&p.data, p.w, p.h, r, cx.stop)?))? {
            Some(m) => dsp::local_wiener_with(&m, &p.data, v[1].num()),
            None => dsp::local_wiener(&p.data, p.w, p.h, r, v[1].num(), cx.stop)?,
        })
    }
}

// ---------------------------------------------------------------- non-local means

pub struct NonLocalMeans;

impl Filter for NonLocalMeans {
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1, 2]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "nlm"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Non-local means"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            num("Strength", 0.1, 3.0, false, false, Unit::None, 0.8),
            num("Patch", 3.0, 11.0, false, true, Unit::Px, 5.0),
            num("Search", 5.0, 31.0, false, true, Unit::Px, 11.0),
            choice("Patch weighting", &["Even", "Gaussian"], 0),
            choice("Search area", SHAPES_2, 0),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        format!("strength {:.2}, patch {}, search {}", v[0].num(), odd(v[1].num()), odd(v[2].num()))
    }
    /// None: the strength follows the noise measured over the whole input, so a region worked
    /// out by itself would measure different noise and come out at a different strength.
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite_for(p, "Non-local means")?;
        let sigma = restore::estimate_noise(&p.data, p.w, p.h);
        let report = |f: f64| cx.report(f);
        Ok(restore::nlm_shaped(&p.data, p.w, p.h, odd(v[1].num()) / 2, odd(v[2].num()) / 2, v[0].num() * sigma, sigma, v[3].choice() == 1, v[4].choice() == 1, cx.stop, &report)?)
    }
}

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

impl FftFilter {
    /// Cut-off periods in pixels of the full image, and the response shape: Butterworth, whose
    /// order is the Sharpness. A band given the wrong way round is taken in order.
    fn cut(v: &Params, info: &ImageInfo) -> (Option<f64>, Option<f64>, BandShape) {
        let px = info.px_len();
        let mode = v[FFT_KEEP].choice();
        let mut fine = (mode != 1).then(|| v[FFT_FINE].num() / px);
        let mut coarse = (mode != 0).then(|| v[FFT_COARSE].num() / px);
        if let (Some(f), Some(c)) = (fine, coarse) {
            (fine, coarse) = (Some(f.min(c)), Some(f.max(c)));
        }
        let order = v[FFT_SHARPNESS].num().round().clamp(1.0, 8.0) as u32;
        (fine, coarse, BandShape::Butterworth(order))
    }

    /// Which part the settings ask for: 0 the result, or Low, Band or High.
    fn part(v: &Params) -> usize {
        v.get(FFT_OUTPUT).map_or(0, |c| c.choice())
    }

    /// The cut-offs the parts are made at, from the cut-offs of the result: Low is the low-pass at
    /// the first, High is what the low-pass at the second leaves, and Band is the low-pass at
    /// `fine` less the low-pass at `coarse`. With two cut-offs Low is at the coarse one and High
    /// from the fine one; with one, both are at it.
    fn split(fine: Option<f64>, coarse: Option<f64>) -> (Option<f64>, Option<f64>) {
        match (fine, coarse) {
            (Some(_), Some(c)) => (Some(c), fine),
            (d, e) => (d.or(e), d.or(e)),
        }
    }

    /// The gain of a part at a spatial frequency, and which of the settings are its cut-offs.
    /// The result's own gain for the result.
    fn gain(v: &Params, info: &ImageInfo) -> (Arc<dyn Fn(f64) -> f64 + Send + Sync>, Vec<usize>) {
        let (fine, coarse, shape) = Self::cut(v, info);
        // The setting a cut-off is, where there is one cut-off or two.
        let setting = |is_fine: bool| if fine.is_some() && coarse.is_some() { if is_fine { FFT_FINE } else { FFT_COARSE } } else if fine.is_some() { FFT_FINE } else { FFT_COARSE };
        let low = |d: Option<f64>| move |f: f64| dsp::band_gain(f, d, None, shape);
        let (low_at, high_at) = Self::split(fine, coarse);
        let two = fine.is_some() && coarse.is_some();
        match Self::part(v) {
            FFT_LOW => {
                let lp = low(low_at);
                (Arc::new(move |f| lp(f).clamp(0.0, 1.0)), vec![setting(false)])
            }
            FFT_BAND if two => {
                let (a, b) = (low(fine), low(coarse));
                (Arc::new(move |f| (a(f) - b(f)).clamp(0.0, 1.0)), vec![FFT_FINE, FFT_COARSE])
            }
            FFT_HIGH => {
                let lp = low(high_at);
                (Arc::new(move |f| (1.0 - lp(f)).clamp(0.0, 1.0)), vec![setting(true)])
            }
            _ => (Arc::new(move |f| dsp::band_gain(f, fine, coarse, shape).clamp(0.0, 1.0)), [fine.map(|_| FFT_FINE), coarse.map(|_| FFT_COARSE)].into_iter().flatten().collect()),
        }
    }
}

impl Filter for FftFilter {
    fn main_settings(&self) -> &'static [usize] {
        &[FFT_KEEP, FFT_FINE, FFT_COARSE, FFT_SHARPNESS]
    }
    fn range_pairs(&self) -> &'static [(usize, usize)] {
        &[(FFT_FINE, FFT_COARSE)]
    }
    fn plot_in_row(&self) -> bool {
        true
    }
    fn fft_overlay(&self) -> bool {
        true
    }
    /// The filter's gain, for drawing over the FFT. Worked out from the settings alone.
    fn tool_data(&self, _: &Plane, v: &Params, info: &ImageInfo, _: &Stop) -> Result<ToolData, FilterError> {
        let (fine, coarse, _) = Self::cut(v, info);
        let (gain, cutoffs) = Self::gain(v, info);
        // The rings are at the cut-offs of the part shown.
        let rings = cutoffs.iter().filter_map(|s| if *s == FFT_FINE { fine } else { coarse }).filter(|d| *d >= 2.0).map(|d| 1.0 / d).collect();
        Ok(ToolData { fft_mask: Some(FftMask { gain, rings }), ..Default::default() })
    }
    fn id(&self) -> &'static str {
        "fft"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::BesideFft
    }
    fn name(&self) -> &'static str {
        "FFT filter"
    }
    fn group(&self) -> &'static str {
        "FFT"
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let px = info.px_len();
        let side = info.w.max(info.h).max(4) as f64;
        let (min, max) = (2.0 * px, side * px);
        vec![
            choice("Keep", FFT_MODES, 2),
            num("Sharpness", 1.0, 8.0, false, true, Unit::None, 2.0),
            when(num("Smallest feature kept", min, max, true, false, Unit::Period, 4.0 * px), FFT_KEEP, &[0, 2]),
            when(num("Largest feature kept", min, max, true, false, Unit::Period, side / 8.0 * px), FFT_KEEP, &[1, 2]),
            // Never shown: set by the graph's outputs and Save's Each output.
            ParamDef { label: "Output", kind: Kind::Choice(FFT_OUTPUTS), default: Value::Choice(0), show_if: Some((FFT_OUTPUT, &[])) },
        ]
    }
    /// The result, and the parts it is made from: Low and High, and between them Band when
    /// there are two cut-offs.
    fn outputs(&self, v: &Params) -> Option<Outputs> {
        if v.len() <= FFT_OUTPUT {
            return None;
        }
        let mut each = vec![(0, String::new(), "Result".to_string(), String::new()), (FFT_LOW, "_low".to_string(), "Low".to_string(), String::new())];
        if v[FFT_KEEP].choice() == 2 {
            each.push((FFT_BAND, "_band".to_string(), "Band".to_string(), String::new()));
        }
        each.push((FFT_HIGH, "_high".to_string(), "High".to_string(), String::new()));
        Some(Outputs { setting: FFT_OUTPUT, each, save_each: false })
    }
    fn added_settings(&self) -> usize {
        1
    }
    fn summary(&self, v: &Params, info: &ImageInfo) -> String {
        let sharp = v[FFT_SHARPNESS].num().round();
        let d = |x: f64| show_period(x, info).split(" · ").next().unwrap_or("").to_string();
        let (a, b) = (v[FFT_FINE].num(), v[FFT_COARSE].num());
        let two = v[FFT_KEEP].choice() == 2;
        // The cut-off a single one is: the smallest feature for Low-pass, the largest for High-pass.
        let one = if v[FFT_KEEP].choice() == 0 { a } else { b };
        match Self::part(v) {
            FFT_LOW => return format!("Low, above {}", d(if two { a.max(b) } else { one })),
            FFT_BAND if two => return format!("Band, {} to {}", d(a.min(b)), d(a.max(b))),
            FFT_HIGH => return format!("High, below {}", d(if two { a.min(b) } else { one })),
            _ => {}
        }
        match v[FFT_KEEP].choice() {
            0 => format!("keeps above {}, sharpness {sharp}", d(a)),
            1 => format!("keeps below {}, sharpness {sharp}", d(b)),
            _ => format!("keeps {} to {}, sharpness {sharp}", d(a.min(b)), d(a.max(b))),
        }
    }
    fn plot(&self, v: &Params, info: &ImageInfo) -> Option<Plot> {
        let (response, cutoffs) = Self::gain(v, info);
        Some(Plot { cutoffs, response })
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite(p)?;
        let (fine, coarse, shape) = Self::cut(v, cx.info);
        let (fine, coarse) = (fine.map(|d| d / cx.step), coarse.map(|d| d / cx.step));
        let part = Self::part(v);
        let kept = self.coefficients.get(p, 4 * p.data.len() as u64, || Ok(dsp::dct2(&p.data, p.w, p.h, cx.stop)?))?;
        if part == 0 {
            return Ok(match kept {
                Some(c) => dsp::bandpass_from(&c, p.w, p.h, fine, coarse, shape, cx.stop)?,
                None => dsp::bandpass(&p.data, p.w, p.h, fine, coarse, shape, cx.stop)?,
            });
        }
        // The parts are taken from one transform, and the subtractions made on the pixels, so
        // that they add back to the image.
        let c = match kept {
            Some(c) => c,
            None => Arc::new(dsp::dct2(&p.data, p.w, p.h, cx.stop)?),
        };
        let lowpass = |d: f64| dsp::bandpass_from(&c, p.w, p.h, Some(d), None, shape, cx.stop);
        let (low_at, high_at) = Self::split(fine, coarse);
        let (Some(low_at), Some(high_at)) = (low_at, high_at) else { return Err(FilterError::Msg("No cut-off".into())) };
        let minus = |a: &[f32], b: &[f32]| -> Vec<f32> { a.par_iter().zip(b.par_iter()).map(|(x, y)| x - y).collect() };
        Ok(match (part, fine, coarse) {
            (FFT_LOW, ..) => lowpass(low_at)?,
            (FFT_BAND, Some(fine), Some(coarse)) => minus(&lowpass(fine)?, &lowpass(coarse)?),
            (FFT_HIGH, ..) => minus(&p.data, &lowpass(high_at)?),
            _ => return Err(FilterError::Msg("No such part".into())),
        })
    }
}

// ---------------------------------------------------------------- Wiener / ABSF

/// What Wiener / ABSF shows in the settings bar: the radial FFT, the measured noise, and the level the
/// filter takes off at this strength, which is `factor` times the noise power.
fn noise_data(p: &Plane, info: &ImageInfo, factor: f64, stop: &Stop) -> Result<ToolData, FilterError> {
    require_finite(p)?;
    let n = spectral::noise_profile(&p.data, p.w, p.h, stop)?;
    let (per_cycle, unit) = info.nm_per_px().map_or((1.0, "cycles per pixel"), |nm| (1.0 / nm, "1/nm"));
    let line = |y: &[f32], add: f32| n.freq.iter().zip(y).map(|(f, v)| [(*f as f64 * per_cycle) as f32, *v + add]).collect::<Vec<_>>();
    // At a factor of 1 the two levels are one line, and the second would hide the first.
    let same = (factor - 1.0).abs() < 1e-6;
    let noise_name = if same { "Measured noise, taken off" } else { "Measured noise" };
    let mut series = vec![Series { name: "FFT".into(), points: line(&n.power, 0.0) }, Series { name: noise_name.into(), points: line(&n.noise, 0.0) }];
    if factor > 0.0 && !same {
        series.push(Series { name: "Level taken off".into(), points: line(&n.noise, factor.log10() as f32) });
    }
    let chart = Chart { title: "FFT by spatial frequency".into(), x_label: format!("Spatial frequency ({unit})"), y_label: "Power (log10)".into(), series };
    Ok(ToolData { charts: vec![chart], ..Default::default() })
}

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

impl FourierNoise {
    /// The part of the filter that doesn't depend on Strength, for `p`: kept from an earlier call
    /// on the same image, or made and kept. `None` for an image too large to keep.
    fn prepared(&self, p: &Plane, stop: &Stop) -> Result<Option<Arc<spectral::FourierPrep>>, FilterError> {
        if p.w * p.h > FOURIER_KEEP_PIXELS {
            return Ok(None);
        }
        let bytes = spectral::FourierPrep::bytes_for(p.w, p.h) as u64;
        self.kept.get(p, bytes, || Ok(spectral::fourier_prepare(&p.data, p.w, p.h, stop)?))
    }
}

/// The setting choosing Wiener (0) or ABSF (1).
pub const FOURIER_METHOD: usize = 1;
const FOURIER_METHODS: &[&str] = &["Power (Wiener)", "Amplitude (ABSF)"];

impl Filter for FourierNoise {
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn details_tab(&self) -> Option<&'static str> {
        Some("Noise")
    }
    /// The level taken off, as a multiple of the noise power: the strength for Wiener; for ABSF,
    /// whose amplitude subtracted squared is this power, `strength^2 x pi / 4`.
    fn tool_data(&self, p: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let s = v[0].num();
        noise_data(p, info, if v[FOURIER_METHOD].choice() == 1 { s * s * std::f64::consts::FRAC_PI_4 } else { s }, stop)
    }
    fn group(&self) -> &'static str {
        "FFT"
    }
    fn id(&self) -> &'static str {
        "fourier_noise"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::BesideFft
    }
    fn name(&self) -> &'static str {
        "Wiener / ABSF"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![num("Strength", 0.0, 3.0, false, false, Unit::None, 1.0), choice("Method", FOURIER_METHODS, 0)]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let m = if v[FOURIER_METHOD].choice() == 1 { "amplitude" } else { "power" };
        format!("{m}, strength {:.2}", v[0].num())
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite(p)?;
        let s = v[0].num();
        let absf = v[FOURIER_METHOD].choice() == 1;
        Ok(match self.prepared(p, cx.stop)? {
            Some(prep) if absf => spectral::absf_with(&prep, &p.data, s, cx.stop)?,
            Some(prep) => spectral::wiener_with(&prep, &p.data, s, cx.stop)?,
            None if absf => spectral::absf(&p.data, p.w, p.h, s, cx.stop)?,
            None => spectral::wiener(&p.data, p.w, p.h, s, cx.stop)?,
        })
    }
}

// ---------------------------------------------------------------- background flatten

pub struct Flatten;

const FLATTEN_METHODS: &[&str] = &["Fitted plane", "Polynomial", "Large Gaussian", "Rolling ball"];

impl Filter for Flatten {
    /// What it takes away is the background.
    fn removed_name(&self) -> &'static str {
        "Background"
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1, 2, 3]
    }
    fn group(&self) -> &'static str {
        "Background and scan"
    }
    fn id(&self) -> &'static str {
        "flatten"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Removed
    }
    fn name(&self) -> &'static str {
        "Background flatten"
    }
    // Averaged previews hide the dark noise pixels the ball rests on, and the full image is quick.
    fn full_only(&self, v: &Params) -> bool {
        v[0].choice() == 3
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let side = info.w.min(info.h).max(16) as f64;
        let px = info.px_len();
        vec![
            choice("Method", FLATTEN_METHODS, 0),
            when(num("Order", 2.0, 5.0, false, true, Unit::None, 2.0), 0, &[1]),
            when(num("Sigma", 2.0, side, true, false, Unit::Px, (side / 8.0).max(2.0)), 0, &[2]),
            when(num("Ball radius", 2.0 * px, side / 2.0 * px, true, false, Unit::Length, (side / 16.0).max(4.0) * px), 0, &[3]),
        ]
    }
    fn summary(&self, v: &Params, info: &ImageInfo) -> String {
        match v[0].choice() {
            0 => "fitted plane".into(),
            1 => format!("polynomial, order {}", v[1].num() as usize),
            2 => format!("large Gaussian, σ {:.0} px", v[2].num()),
            _ => format!("rolling ball, {}", show_len(v[3].num(), info)),
        }
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        if v[0].choice() >= 2 {
            require_finite_for(p, "this background method")?;
        }
        Ok(match v[0].choice() {
            0 => dsp::flatten_poly(&p.data, p.w, p.h, 1, cx.stop)?,
            1 => dsp::flatten_poly(&p.data, p.w, p.h, v[1].num() as usize, cx.stop)?,
            2 => {
                let bg = dsp::gaussian(&p.data, p.w, p.h, v[2].num() / cx.step, cx.stop)?;
                cx.stop.check()?;
                dsp::subtract_keep_mean(&p.data, &bg)
            }
            _ => {
                // One grey level is 1/255 of the image's range, as for an 8-bit image in ImageJ.
                // The ball's depth is in pixels, so in a reduced preview each counts `step` times.
                let (l, u) = dsp::robust_range(&p.data);
                let z = ((u - l) as f64 / 255.0 * cx.step).max(1e-30);
                let radius = (v[3].num() / (cx.info.px_len() * cx.step)).max(1.0);
                let bg = restore::rolling_ball(&p.data, p.w, p.h, radius, z, cx.stop)?;
                cx.stop.check()?;
                dsp::subtract_keep_mean(&p.data, &bg)
            }
        })
    }
}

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

impl ScanLines {
    fn options(v: &Params) -> (bool, scanline::Options) {
        (v[0].choice() == 1, scanline::Options { brightness: v[1].choice() == 1, shift: v[2].choice() == 1, strength: v[3].num() as f32 })
    }

    fn key(columns: bool, o: &scanline::Options) -> (bool, bool, bool, u32) {
        (columns, o.brightness, o.shift, o.strength.to_bits())
    }

    fn keep(&self, p: &Plane, columns: bool, o: &scanline::Options, c: &scanline::Corrected) {
        // Not for a video or a save's frames, which would push out the window's.
        if crate::priority_level() >= 2 {
            return;
        }
        let key = Self::key(columns, o);
        let mut g = self.last.lock().unwrap();
        g.retain(|f| f.input.alive() && !(f.key == key && f.input.is(&p.data)));
        g.push(LineFit { input: p.data.downgrade(), key, offsets: Arc::new(c.offsets.clone()), shifts: Arc::new(c.shifts.clone()) });
        if g.len() > KEPT_LINE_FITS {
            g.remove(0);
        }
    }

    /// The brightness and shift of each line: from the last run if it was on this image with
    /// these settings, otherwise measured now.
    fn measured(&self, p: &Plane, columns: bool, o: scanline::Options, stop: &Stop) -> Result<(Arc<Vec<f32>>, Arc<Vec<f32>>), FilterError> {
        let key = Self::key(columns, &o);
        if let Some(f) = self.last.lock().unwrap().iter().find(|f| f.key == key && f.input.is(&p.data)) {
            return Ok((f.offsets.clone(), f.shifts.clone()));
        }
        require_finite_for(p, "Scan-line correction")?;
        let c = self.correct(p, columns, o, stop)?;
        self.keep(p, columns, &o, &c);
        Ok((Arc::new(c.offsets), Arc::new(c.shifts)))
    }

    /// The correction, with each line's shift at full Strength kept for the image.
    fn correct(&self, p: &Plane, columns: bool, o: scanline::Options, stop: &Stop) -> Result<scanline::Corrected, FilterError> {
        let full = match o.shift {
            true => self.shifts.get_for(p, columns as u64, 4 * p.w.max(p.h) as u64, || Ok(scanline::line_shifts(&p.data, p.w, p.h, columns, stop)?))?,
            false => None,
        };
        Ok(scanline::correct_with(&p.data, p.w, p.h, columns, o, full.as_deref().map(|v| v.as_slice()), stop)?)
    }
}

/// Largest and typical size of a per-line change, and how many lines it moves.
fn line_stats(v: &[f32], least: f32) -> (f32, f32, usize) {
    let largest = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    let rms = (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt() as f32;
    (largest, rms, v.iter().filter(|x| x.abs() > least).count())
}

/// A number for a table, with more decimals the smaller it is.
fn short_number(v: f64) -> String {
    match v.abs() {
        a if a >= 100.0 => format!("{v:.0}"),
        a if a >= 1.0 => format!("{v:.2}"),
        _ => format!("{v:.3}"),
    }
}

/// What scan-line correction shows in the settings bar: each line's shift and brightness change.
fn scan_data(offsets: &[f32], shifts: &[f32], columns: bool, o: &scanline::Options, info: &ImageInfo) -> ToolData {
    if !o.brightness && !o.shift {
        return ToolData::default();
    }
    let (scale, unit) = info.nm_per_px().map_or((1.0, "px"), |nm| (nm * 1000.0, "pm"));
    let along = if columns { "Column" } else { "Line" };
    let line = |v: &[f32], g: f64| v.iter().enumerate().map(|(i, x)| [i as f32, (*x as f64 * g) as f32]).collect::<Vec<_>>();
    let (mut charts, mut rows) = (Vec::new(), Vec::new());
    let count = |n: usize, of: usize| format!("{n} of {of}");
    if o.shift {
        charts.push(Chart {
            title: format!("Shift removed from each {}", along.to_lowercase()),
            x_label: along.into(),
            y_label: format!("Shift ({unit})"),
            series: vec![Series { name: "Shift".into(), points: line(shifts, scale) }],
        });
        let (most, rms, n) = line_stats(shifts, 1e-3);
        let size = |x: f32| format!("{} {unit}", short_number(x as f64 * scale));
        rows.push(vec!["Shift".to_string(), size(most), size(rms), count(n, shifts.len())]);
    }
    if o.brightness {
        charts.push(Chart {
            title: format!("Brightness removed from each {}", along.to_lowercase()),
            x_label: along.into(),
            y_label: "Brightness (image units)".into(),
            series: vec![Series { name: "Brightness".into(), points: line(offsets, 1.0) }],
        });
        let (most, rms, n) = line_stats(offsets, 0.0);
        rows.push(vec!["Brightness".to_string(), short_number(most as f64), short_number(rms as f64), count(n, offsets.len())]);
    }
    let columns_row = ["Removed", "Largest", "Typical (RMS)", if columns { "Columns changed" } else { "Lines changed" }].map(String::from).to_vec();
    ToolData { charts, table: Some(Table { columns: columns_row, rows }), ..Default::default() }
}

const SCAN_DIR: &[&str] = &["Rows", "Columns"];
const OFF_ON: &[&str] = &["Off", "On"];
const SCAN_VIEW: &[&str] = &["Corrected", "What was removed"];

impl Filter for ScanLines {
    fn output_is_other_quantity(&self, v: &Params) -> bool {
        v[4].choice() == 1
    }
    fn leaves_by_removed(&self, v: &Params) -> bool {
        v[4].choice() == 1
    }
    fn as_box_settings(&self, v: &mut Params) {
        if let Some(show) = v.get_mut(4) {
            *show = Value::Choice(0);
        }
    }
    fn main_settings(&self) -> &'static [usize] {
        &[1, 2, 3]
    }
    fn group(&self) -> &'static str {
        "Background and scan"
    }
    fn details_tab(&self) -> Option<&'static str> {
        Some("Lines")
    }
    /// From the layer's last full-size run, if it matches.
    fn tool_data(&self, p: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let (columns, o) = Self::options(v);
        if !o.brightness && !o.shift {
            return Ok(scan_data(&[], &[], columns, &o, info));
        }
        let (offsets, shifts) = self.measured(p, columns, o, stop)?;
        Ok(scan_data(&offsets, &shifts, columns, &o, info))
    }
    fn id(&self) -> &'static str {
        "scanlines"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Scan-line correction"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            choice("Fast scan", SCAN_DIR, 0),
            choice("Brightness", OFF_ON, 1),
            // Off by default: on real atomic images it helps on some and harms others.
            choice("Shift", OFF_ON, 0),
            num("Strength", 0.0, 1.0, false, false, Unit::None, 1.0),
            choice("Show", SCAN_VIEW, 0),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let parts = match (v[1].choice() == 1, v[2].choice() == 1) {
            (true, true) => "brightness + shift",
            (true, false) => "brightness",
            (false, true) => "shift",
            _ => "nothing",
        };
        let tail = if v[4].choice() == 1 { ", showing what was removed" } else { "" };
        format!("{parts}, {:.0} %{tail}", v[3].num() * 100.0)
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite_for(p, "Scan-line correction")?;
        let (columns, o) = Self::options(v);
        let c = self.correct(p, columns, o, cx.stop)?;
        // A reduced preview's lines aren't the image's lines.
        if cx.step == 1.0 {
            self.keep(p, columns, &o, &c);
        }
        if v[4].choice() == 1 {
            return Ok(p.data.par_iter().zip(c.image.par_iter()).map(|(a, b)| a - b).collect());
        }
        Ok(c.image)
    }
}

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

impl Drop for MainsWait {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Finished measurements kept for reuse when nobody is waiting for them.
const MAINS_KEPT: usize = 2;

/// The window, a video run and a save can all be measuring different images at once, so each
/// input has its own job.
#[derive(Default)]
pub struct Mains {
    jobs: Mutex<Vec<MainsJob>>,
}

impl Mains {
    /// The job for this input and timing, started if needed, with this request counted as
    /// waiting for it.
    fn join(&self, p: &Plane, t: mains::Timing, orders: &[u32]) -> (MainsJob, MainsWait) {
        let mut jobs = self.jobs.lock().unwrap();
        let wait = |j: &MainsJob| {
            j.waiting.fetch_add(1, Ordering::SeqCst);
            MainsWait(j.waiting.clone())
        };
        if let Some(i) = jobs.iter().position(|j| j.input.data.same(&p.data) && j.timing == t && j.orders == orders) {
            let j = jobs.remove(i);
            let w = wait(&j);
            jobs.push(j.clone());
            return (j, w);
        }
        // Drop what nobody is waiting for, except the latest few finished results.
        let mut kept = 0;
        for i in (0..jobs.len()).rev() {
            if jobs[i].waiting.load(Ordering::SeqCst) > 0 {
                continue;
            }
            if jobs[i].done.lock().unwrap().is_some() && kept < MAINS_KEPT {
                kept += 1;
                continue;
            }
            jobs.remove(i).cancel.store(true, Ordering::Relaxed);
        }
        let j = MainsJob {
            input: p.clone(),
            timing: t,
            orders: orders.to_vec(),
            cancel: Arc::new(AtomicBool::new(false)),
            progress: Arc::new(AtomicU32::new(0)),
            done: Arc::new(Mutex::new(None)),
            waiting: Arc::new(AtomicUsize::new(0)),
        };
        let w = wait(&j);
        let r = j.clone();
        // Never on the caller's thread pool. A pool thread waiting inside the measurement can pick
        // up the next request, which would then wait for the measurement beneath it on its own
        // stack, for ever.
        let started = std::thread::Builder::new().name("mains measure".into()).spawn(move || {
            crate::background_priority(1);
            // A crash here would otherwise end the whole program.
            let end = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let stop = Stop::flag(r.cancel.clone());
                let report = |f: f64| r.progress.store((f * 1000.0) as u32, Ordering::Relaxed);
                let measure = || mains::measure(&r.input.data, r.input.w, r.input.h, r.timing, &r.orders, &stop, &report);
                // One pool kept for every measurement: a new one each time made and ended about 30
                // threads for every frame of a video.
                static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
                let pool = POOL.get_or_init(|| {
                    let threads = crate::lanes::threads(crate::lanes::Lane::Picture);
                    rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("mains-{i}")).start_handler(|_| crate::background_priority(1)).build().ok()
                });
                match pool {
                    Some(pool) => pool.install(measure),
                    None => measure(),
                }
            }));
            *r.done.lock().unwrap() = Some(match end {
                Ok(Ok(m)) => MainsEnd::Measured(Arc::new(m)),
                Ok(Err(_)) => MainsEnd::Stopped,
                Err(_) => MainsEnd::Crashed,
            });
        });
        if started.is_err() {
            *j.done.lock().unwrap() = Some(MainsEnd::Crashed);
        }
        jobs.push(j.clone());
        (j, w)
    }

    /// The measurement for this input and timing, starting it if needed.
    fn measured(&self, p: &Plane, t: mains::Timing, orders: &[u32], cx: &Cx) -> Result<Arc<mains::Measured>, FilterError> {
        self.wait_for(p, t, orders, cx.stop, &|f| cx.report(f * 0.8))
    }

    /// Wait for the measurement, which runs on its own thread and pool. `report` gets its progress.
    fn wait_for(&self, p: &Plane, t: mains::Timing, orders: &[u32], stop: &Stop, report: &dyn Fn(f64)) -> Result<Arc<mains::Measured>, FilterError> {
        let (job, _waiting) = self.join(p, t, orders);
        loop {
            if let Some(end) = job.done.lock().unwrap().clone() {
                return match end {
                    MainsEnd::Measured(m) => Ok(m),
                    MainsEnd::Stopped => Err(FilterError::Cancelled),
                    MainsEnd::Crashed => Err(FilterError::Msg("Measurement failed".into())),
                };
            }
            stop.check()?;
            report(job.progress.load(Ordering::Relaxed) as f64 / 1000.0);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

const MAINS_HZ: &[&str] = &["50 Hz", "60 Hz"];
/// Mains' dwell time and flyback, and its line sync.
const MAINS_TIMES: [usize; 2] = [5, 6];
const MAINS_SYNC: usize = 7;
const MAINS_DIR: &[&str] = &["Sideways", "Sideways + vertical"];

/// The timing and harmonics these settings ask for.
fn mains_request(width: usize, v: &Params) -> Result<(mains::Timing, Vec<u32>), FilterError> {
    let dwell = v[5].num() * 1e-6;
    if dwell <= 0.0 {
        return Err(FilterError::Msg("No dwell time in file".into()));
    }
    let orders: Vec<u32> = (0..3).filter(|k| v[1].choice() >> k & 1 == 1).map(|k| k + 1).collect();
    if orders.is_empty() {
        return Err(FilterError::Msg("No harmonic chosen".into()));
    }
    let mains_hz = if v[0].choice() == 1 { 60.0 } else { 50.0 };
    let sync = v[7].choice() == 1;
    let free = width as f64 * dwell + v[6].num() * 1e-6;
    // With line sync, each line starts on the next mains cycle.
    let line_s = if sync { (free * mains_hz).ceil() / mains_hz } else { free };
    Ok((mains::Timing { dwell_s: dwell, line_s, sync, mains_hz }, orders))
}

/// Points along the wobble curve, and at most this many lines in the size plot.
const WOBBLE_POINTS: usize = 1200;
const SCAN_POINTS: usize = 1024;

/// What mains correction shows in the settings bar: the wobble, its size along the scan, and the harmonics.
fn mains_data(m: &mains::Measured, info: &ImageInfo) -> ToolData {
    let (scale, unit) = info.nm_per_px().map_or((1.0, "px"), |nm| (nm * 1000.0, "pm"));
    let len = |px: f64| if unit == "pm" { format!("{:.1} pm", px * scale) } else { format!("{px:.2} px") };
    let mut charts = Vec::new();
    if let Some(c) = m.wobble_curve(WOBBLE_POINTS) {
        let line = |y: &[f32]| c.ms.iter().zip(y).map(|(t, v)| [*t, (*v as f64 * scale) as f32]).collect::<Vec<_>>();
        // Harmonics first, so that each has the same colour on both plots.
        let mut series: Vec<Series> = c.parts.iter().map(|(hz, y)| Series { name: format!("{hz:.0} Hz"), points: line(y) }).collect();
        if c.parts.len() > 1 {
            series.push(Series { name: "Total".into(), points: line(&c.total) });
        }
        let x_label = if m.timing.sync { "Time along a line (ms)" } else { "Time from the middle line (ms)" };
        charts.push(Chart { title: "Measured wobble against time".into(), x_label: x_label.into(), y_label: format!("Sideways shift ({unit})"), series });
    }
    if !m.timing.sync {
        let series: Vec<Series> = m
            .size_along_scan(SCAN_POINTS)
            .into_iter()
            .map(|(hz, q)| Series { name: format!("{hz:.0} Hz"), points: q.into_iter().map(|p| [p[0], (p[1] as f64 * scale) as f32]).collect() })
            .collect();
        if !series.is_empty() {
            charts.push(Chart { title: "Size of the wobble along the scan".into(), x_label: "Line".into(), y_label: format!("Size ({unit})"), series });
        }
    }
    let rows = m
        .harmonics
        .iter()
        .map(|g| {
            vec![
                format!("{:.0} Hz", g.hz),
                if g.usable { "Yes".into() } else { "No".into() },
                len(g.amp_px),
                g.measured_hz.map_or("–".into(), |f| format!("{f:.2} Hz")),
                format!("{:.1} ×", g.score),
                if m.timing.sync { "–".into() } else if g.usable_v { len(g.amp_v_px) } else { "None found".into() },
            ]
        })
        .collect();
    let columns = ["Harmonic", "Corrected", "Sideways size", "Measured at", "Above nearby frequencies", "Vertical size"].map(String::from).to_vec();
    let why: Vec<String> = m.harmonics.iter().filter(|g| !g.usable).map(|g| format!("{:.0} Hz: {}", g.hz, g.why.as_deref().unwrap_or("not measurable"))).collect();
    ToolData { note: (!why.is_empty()).then(|| why.join("\n")), charts, table: Some(Table { columns, rows }), ..Default::default() }
}

fn mains_defaults(info: &ImageInfo) -> (f64, f64, usize) {
    let t = &info.timing;
    let dwell = t.dwell_s.unwrap_or(0.0);
    // With a line time on record, take what is left of it after this image's pixels.
    let fly = match t.line_s {
        Some(l) if dwell > 0.0 => (l - info.w as f64 * dwell).max(0.0),
        _ => t.flyback_s.unwrap_or(0.0),
    };
    (dwell * 1e6, fly * 1e6, t.line_sync.unwrap_or(false) as usize)
}

impl Filter for Mains {
    fn output_is_other_quantity(&self, v: &Params) -> bool {
        v[4].choice() == 1
    }
    fn leaves_by_removed(&self, v: &Params) -> bool {
        v[4].choice() == 1
    }
    fn as_box_settings(&self, v: &mut Params) {
        if let Some(show) = v.get_mut(4) {
            *show = Value::Choice(0);
        }
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1, 2]
    }
    fn details_tab(&self) -> Option<&'static str> {
        Some("Wobble")
    }
    /// Uses the layer's finished measurement. Waits if it is still running.
    fn tool_data(&self, p: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let (t, orders) = mains_request(p.w, v)?;
        let m = self.wait_for(p, t, &orders, stop, &|_| {})?;
        Ok(mains_data(&m, info))
    }
    fn id(&self) -> &'static str {
        "mains"
    }
    /// What the new image's file recorded of its scan timing wins over anything typed for another
    /// file.
    fn carry(&self, _from: &Params, to: &mut Params, info: &ImageInfo) -> bool {
        let defs = self.params(info);
        if to.len() == defs.len() {
            for i in MAINS_TIMES {
                if defs[i].default.num() > 0.0 {
                    to[i] = defs[i].default.clone();
                }
            }
            if info.timing.line_sync.is_some() {
                to[MAINS_SYNC] = defs[MAINS_SYNC].default.clone();
            }
        }
        false
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Mains noise"
    }
    fn group(&self) -> &'static str {
        "Background and scan"
    }
    fn full_only(&self, _: &Params) -> bool {
        true
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let (dwell, fly, sync) = mains_defaults(info);
        let typed = |label, max, suffix, default| ParamDef { label, kind: Kind::Typed { min: 0.0, max, suffix }, default: Value::Num(default), show_if: None };
        vec![
            choice("Mains", MAINS_HZ, 0),
            ParamDef { label: "Harmonics", kind: Kind::Flags(&["× 1", "× 2", "× 3"]), default: Value::Choice(0b111), show_if: None },
            num("Strength", 0.0, 1.0, false, false, Unit::None, 1.0),
            choice("Direction", MAINS_DIR, 0),
            choice("Show", &["Corrected", "What was removed"], 0),
            typed("Dwell time", 10000.0, " µs", dwell),
            typed("Flyback", 100000.0, " µs", fly),
            choice("Line sync", &["Off", "On"], sync),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let hz = if v[0].choice() == 1 { 60 } else { 50 };
        let list: Vec<String> = (0..3).filter(|k| v[1].choice() >> k & 1 == 1).map(|k| format!("{}", hz * (k + 1))).collect();
        let tail = if v[4].choice() == 1 { ", showing what was removed" } else { "" };
        format!("{} Hz, {:.0} %{tail}", list.join(", "), v[2].num() * 100.0)
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let (t, orders) = mains_request(p.w, v)?;
        let m = self.measured(p, t, &orders, cx)?;
        let vertical = v[3].choice() == 1;
        let fixed = mains::resample(&p.data, &m, v[2].num(), vertical, cx.stop)?;
        cx.report(0.9);
        let left = mains::residual(&fixed, &m, cx.stop)?;
        cx.say(mains_note(&m, &left, cx.info, vertical, v[2].num()));
        if v[4].choice() == 1 {
            return Ok(p.data.par_iter().zip(fixed.par_iter()).map(|(a, b)| a - b).collect());
        }
        Ok(fixed)
    }
}

/// What was measured, in words.
fn mains_note(m: &mains::Measured, left: &[f64], info: &ImageInfo, vertical: bool, strength: f64) -> String {
    let len = |px: f64| match info.nm_per_px() {
        Some(nm) => format!("{:.1} pm", px * nm * 1000.0),
        None => format!("{px:.2} px"),
    };
    let t = &m.timing;
    let mut out = if t.sync {
        format!("Line sync · {:.2} ms/line", t.line_s * 1e3)
    } else {
        format!("{:.3} ms/line · {:.3} cycles/line", t.line_s * 1e3, t.line_s * t.mains_hz)
    };
    for (g, l) in m.harmonics.iter().zip(left) {
        out += &format!("\n{:.0} Hz: ", g.hz);
        if g.usable {
            out += &len(g.amp_px);
            if let Some(f) = g.measured_hz {
                out += &format!(" at {f:.2} Hz");
            }
            if strength > 0.0 {
                out += &format!(", {} left", len(*l));
            }
        } else {
            out += &format!("off, {}", g.why.as_deref().unwrap_or("not measurable"));
        }
    }
    if !t.sync {
        let found: Vec<String> = m.harmonics.iter().filter(|g| g.usable_v).map(|g| format!("{:.0} Hz {}", g.hz, len(g.amp_v_px))).collect();
        let most = m.harmonics.iter().map(|g| g.amp_v_px).fold(0.0, f64::max);
        out += &if found.is_empty() {
            format!("\nVertical: none (≤ {})", len(most))
        } else if vertical {
            format!("\nVertical: {}", found.join(", "))
        } else {
            format!("\nVertical, off: {}", found.join(", "))
        };
    }
    out
}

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

impl Filter for Despike {
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1]
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn id(&self) -> &'static str {
        "despike"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Despike"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            num("Threshold", 2.0, 30.0, false, false, Unit::None, 8.0),
            num("Radius", 1.0, 5.0, false, true, Unit::Px, 1.0),
            choice("Window", SHAPES_2, 0),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let s = 2 * v[1].num() as usize + 1;
        format!("threshold {:.1}, {}{s} px", v[0].num(), if v[2].choice() == 1 { "circle " } else { "" })
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        // The threshold comes from the whole image (its median deviation and count levels), so a
        // part of it alone would be despiked with another threshold.
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let (r, shape) = (v[1].num() as usize, Shape::from_choice(v[2].choice()));
        let key = (r as u64) << 8 | v[2].choice() as u64;
        // A preview's preparation is short (about 20 ms at a megapixel) and every later move of
        // Threshold reuses it. A slider move comes every 16 ms, so one that a newer move could
        // stop never finished during a drag. Up to this size it runs to its end and is kept,
        // even when its own result is no longer wanted.
        let never = Stop::never();
        let stop = if p.data.len() <= PREPARE_THROUGH { &never } else { cx.stop };
        Ok(match self.prepared.get_for(p, key, 8 * p.data.len() as u64, || Ok(dsp::despike_prepare(&p.data, p.w, p.h, r, shape, stop)?))? {
            Some(d) => dsp::despike_with(&d, &p.data, v[0].num()),
            None => dsp::despike_shaped(&p.data, p.w, p.h, v[0].num(), r, shape, cx.stop)?,
        })
    }
}

// ---------------------------------------------------------------- CLAHE

pub struct Clahe;

impl Filter for Clahe {
    fn no_removed(&self) -> bool {
        true
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0, 1]
    }
    fn group(&self) -> &'static str {
        "Contrast and edges"
    }
    fn id(&self) -> &'static str {
        "clahe"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "CLAHE (local contrast)"
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let side = info.w.min(info.h).max(16) as f64;
        vec![
            num("Tile size", 8.0, side, true, true, Unit::Px, (side / 8.0).floor().max(8.0)),
            num("Clip limit", 0.001, 0.2, true, false, Unit::None, 0.01),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        format!("tiles {} px, clip {:.3}", v[0].num() as usize, v[1].num())
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let k = ((v[0].num() / cx.step).round() as usize).clamp(2, p.w.min(p.h).max(2));
        let (l, u) = dsp::robust_range(&p.data);
        let eq = restore::clahe(&p.data, p.w, p.h, l, u, k, k, v[1].num(), 256, cx.stop)?;
        // Back to the image's own value range.
        Ok(eq.par_iter().map(|t| l + t * (u - l)).collect())
    }
}

// ---------------------------------------------------------------- Sobel

pub struct Sobel;

impl Filter for Sobel {
    fn output_is_other_quantity(&self, _: &Params) -> bool {
        true
    }
    fn group(&self) -> &'static str {
        "Contrast and edges"
    }
    fn id(&self) -> &'static str {
        "sobel"
    }
    fn name(&self) -> &'static str {
        "Sobel edges"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![]
    }
    fn summary(&self, _: &Params, _: &ImageInfo) -> String {
        "edge strength".into()
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(1)
    }
    fn apply(&self, p: &Plane, _: &Params, cx: &Cx) -> Out {
        // A reduced preview has steeper steps per pixel: keep values comparable.
        Ok(dsp::sobel(&p.data, p.w, p.h, 1.0 / cx.step as f32, cx.stop)?)
    }
}

// ---------------------------------------------------------------- local entropy

pub struct Entropy;

impl Filter for Entropy {
    fn output_is_other_quantity(&self, _: &Params) -> bool {
        true
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn group(&self) -> &'static str {
        "Contrast and edges"
    }
    fn id(&self) -> &'static str {
        "entropy"
    }
    fn name(&self) -> &'static str {
        "Local entropy"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            num("Window", 3.0, 51.0, false, true, Unit::Px, 9.0),
            choice("Shape", SHAPES_3, 0),
            choice("Grey levels", &["32", "64", "128", "256"], 3),
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let s = odd(v[0].num()).max(3);
        format!("{} {s} px, {} levels", SHAPES_3[v[1].choice()].to_lowercase(), 32usize << v[2].choice())
    }
    /// None: the grey levels are set by the range of the whole input, so a region worked out by
    /// itself would be binned differently.
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let r = (odd(v[0].num()).max(3) / 2) as f64;
        let r = ((r / cx.step).round() as usize).max(1);
        Ok(dsp::entropy_shaped(&p.data, p.w, p.h, r, Shape::from_choice(v[1].choice()), 32usize << v[2].choice(), cx.stop)?)
    }
}

// ---------------------------------------------------------------- channel mix

pub struct ChannelMix;

impl Filter for ChannelMix {
    fn output_is_other_quantity(&self, _: &Params) -> bool {
        true
    }
    fn main_settings(&self) -> &'static [usize] {
        &[0]
    }
    fn group(&self) -> &'static str {
        "Channels"
    }
    fn id(&self) -> &'static str {
        "channel_mix"
    }
    fn name(&self) -> &'static str {
        "Channel mix"
    }
    fn available(&self, info: &ImageInfo) -> bool {
        info.channels.len() > 1
    }
    fn offered(&self) -> bool {
        false
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let mut w = vec![0.0; info.channels.len().max(1)];
        w[info.channel.min(info.channels.len().saturating_sub(1))] = 1.0;
        vec![ParamDef { label: "Weights", kind: Kind::Weights, default: Value::Weights(w), show_if: None }]
    }
    fn summary(&self, v: &Params, info: &ImageInfo) -> String {
        let Value::Weights(w) = &v[0] else { return String::new() };
        let parts: Vec<String> = w
            .iter()
            .enumerate()
            .filter(|(_, x)| **x != 0.0)
            .map(|(k, x)| format!("{x:.2} {}", info.channels.get(k).map_or("?", |s| s.as_str())))
            .collect();
        if parts.is_empty() { "nothing".into() } else { parts.join(" + ") }
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(0)
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let Value::Weights(ws) = &v[0] else { return Err(FilterError::Msg("bad settings".into())) };
        let mut out = vec![0f32; p.w * p.h];
        for (k, &g) in ws.iter().enumerate() {
            if g == 0.0 {
                continue;
            }
            cx.stop.check()?;
            let g = g as f32;
            // This image's own channel is the layer's input, so earlier layers count.
            let other;
            let src: &[f32] = if k == cx.info.channel {
                &p.data
            } else {
                other = cx.channels.get(k).map_err(FilterError::Msg)?;
                if (other.w, other.h) != (p.w, p.h) {
                    let name = cx.info.channels.get(k).map_or("That channel", |s| s.as_str());
                    return Err(FilterError::Msg(format!("{name} is {} × {} px, this image is {} × {}", other.w, other.h, p.w, p.h)));
                }
                &other.data
            };
            out.par_chunks_mut(p.w.max(1)).zip(src.par_chunks(p.w.max(1))).for_each(|(o, s)| {
                for (a, b) in o.iter_mut().zip(s) {
                    *a += g * *b;
                }
            });
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------- joins: Mask and Blend

/// The setting of Mask naming the level it applies to.
pub const MASK_APPLY: usize = 0;
const MASK_THRESHOLD: usize = 1;
const MASK_KEEP: &[&str] = &["Bright", "Dark"];
const MASK_OUTPUT: usize = 5;
const MASK_OUTPUTS: &[&str] = &["Masked", "Mask"];

/// The finite range of `v`, and the threshold that best splits it in two (Otsu's), on 256 levels.
fn split_level(v: &[f32]) -> Option<(f32, f32, f32)> {
    let none = || (f32::INFINITY, f32::NEG_INFINITY);
    let (lo, hi) = v.par_iter().filter(|x| x.is_finite()).fold(none, |(a, b), x| (a.min(*x), b.max(*x))).reduce(none, |p, q| (p.0.min(q.0), p.1.max(q.1)));
    if !(hi > lo) {
        return None;
    }
    let scale = 255.0 / (hi - lo);
    let hist = v
        .par_chunks(1 << 16)
        .map(|c| {
            let mut h = [0u64; 256];
            for x in c.iter().filter(|x| x.is_finite()) {
                h[(((x - lo) * scale) as usize).min(255)] += 1;
            }
            h
        })
        .reduce(|| [0u64; 256], |mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        });
    let total = hist.iter().sum::<u64>() as f64;
    let all: f64 = hist.iter().enumerate().map(|(i, c)| i as f64 * *c as f64).sum();
    let (mut below, mut below_sum, mut best, mut at) = (0f64, 0f64, -1f64, 0usize);
    for (i, c) in hist.iter().enumerate().take(255) {
        below += *c as f64;
        below_sum += i as f64 * *c as f64;
        let above = total - below;
        if below == 0.0 || above == 0.0 {
            continue;
        }
        let d = below_sum / below - (all - below_sum) / above;
        let between = below * above * d * d;
        if between > best {
            (best, at) = (between, i);
        }
    }
    Some((lo, hi, lo + (at as f32 + 1.0) / scale))
}

/// Keeps a level of the stack (Apply to) where this filter's input is bright, or dark, and takes
/// the rest away by Strength: the input decides, so a blurred or smoothed copy below it can mask
/// the original. Threshold in % of the input's range, or Auto (Otsu's split); Softness, also in
/// %, makes the edge a ramp.
pub struct Mask;

impl Mask {
    fn threshold(p: &Plane, v: &Params) -> Option<(f32, f32, f32)> {
        let (lo, hi, auto) = split_level(&p.data)?;
        let t = v[MASK_THRESHOLD].num();
        Some((lo, hi, if t.is_nan() { auto } else { lo + (t / 100.0) as f32 * (hi - lo) }))
    }
}

impl Filter for Mask {
    fn no_removed(&self) -> bool {
        true
    }
    fn input_name(&self) -> &'static str {
        "Mask from"
    }
    /// The image with the mask applied, and the mask itself: how much of each pixel is kept, 0 to 1.
    fn outputs(&self, v: &Params) -> Option<Outputs> {
        if v.len() <= MASK_OUTPUT {
            return None;
        }
        Some(Outputs { setting: MASK_OUTPUT, each: vec![(0, String::new(), "Masked".to_string(), String::new()), (1, "_mask".to_string(), "Mask".to_string(), String::new())], save_each: false })
    }
    fn added_settings(&self) -> usize {
        1
    }
    fn output_is_other_quantity(&self, v: &Params) -> bool {
        v.get(MASK_OUTPUT).is_some_and(|c| c.choice() == 1)
    }
    fn group(&self) -> &'static str {
        "Combine"
    }
    fn id(&self) -> &'static str {
        "mask"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Mask"
    }
    fn main_settings(&self) -> &'static [usize] {
        &[MASK_THRESHOLD, 4]
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Apply to", kind: Kind::Level, default: Value::Choice(0), show_if: None },
            ParamDef { label: "Threshold", kind: Kind::Auto { min: 0.0, max: 100.0, log: false, int: false, unit: Unit::None }, default: Value::Num(f64::NAN), show_if: None },
            num("Softness", 0.0, 50.0, false, false, Unit::None, 5.0),
            choice("Keep", MASK_KEEP, 0),
            num("Strength", 0.0, 1.0, false, false, Unit::None, 1.0),
            // Never shown: set by the graph's outputs.
            ParamDef { label: "Output", kind: Kind::Choice(MASK_OUTPUTS), default: Value::Choice(0), show_if: Some((MASK_OUTPUT, &[])) },
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let t = v[MASK_THRESHOLD].num();
        let at = if t.is_nan() { "Auto".to_string() } else { format!("{t:.0} %") };
        let keep = if v[3].choice() == 0 { "above" } else { "below" };
        format!("keeps {keep} {at}, strength {:.2}", v[4].num())
    }
    fn second_input(&self, v: &Params) -> Option<usize> {
        Some(v[MASK_APPLY].choice())
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        // Auto's threshold comes from the whole input.
        None
    }
    fn live_tool_data(&self) -> bool {
        true
    }
    fn tool_data(&self, input: &Plane, v: &Params, _: &ImageInfo, _: &Stop) -> Result<ToolData, FilterError> {
        let values = Mask::threshold(input, v).map(|(lo, hi, t)| vec![(MASK_THRESHOLD, (100.0 * (t - lo) / (hi - lo)) as f64)]).unwrap_or_default();
        Ok(ToolData { values, ..Default::default() })
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        require_finite_for(p, "Mask")?;
        let target = cx.second.unwrap_or(p);
        if (target.w, target.h) != (p.w, p.h) {
            return Err(FilterError::Msg("The level it applies to is another size: a crop, bin or rotate lies between".into()));
        }
        let mask_only = v.get(MASK_OUTPUT).is_some_and(|c| c.choice() == 1);
        let Some((lo, hi, t)) = Mask::threshold(p, v) else { return Ok(if mask_only { vec![1.0; p.data.len()] } else { target.data.to_vec() }) };
        let soft = (v[2].num() / 100.0) as f32 * (hi - lo);
        let (bright, s) = (v[3].choice() == 0, v[4].num() as f32);
        if mask_only {
            return Ok(p
                .data
                .par_iter()
                .map(|m| {
                    let x = if bright { m - t } else { t - m };
                    if soft > 0.0 { (0.5 + x / soft).clamp(0.0, 1.0) } else if x >= 0.0 { 1.0 } else { 0.0 }
                })
                .collect());
        }
        Ok(target
            .data
            .par_iter()
            .zip(p.data.par_iter())
            .map(|(a, m)| {
                let x = if bright { m - t } else { t - m };
                let keep = if soft > 0.0 { (0.5 + x / soft).clamp(0.0, 1.0) } else if x >= 0.0 { 1.0 } else { 0.0 };
                a * (1.0 - s * (1.0 - keep))
            })
            .collect())
    }
}

/// The setting of Blend naming the level mixed in.
pub const BLEND_WITH: usize = 0;

/// This filter's input mixed with a level of the stack below it: Amount 0 is the input, 1 the
/// level (the original, by default: how much of a filter to keep).
pub struct Blend;

impl Filter for Blend {
    fn no_removed(&self) -> bool {
        true
    }
    fn group(&self) -> &'static str {
        "Combine"
    }
    fn id(&self) -> &'static str {
        "blend"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    fn name(&self) -> &'static str {
        "Blend"
    }
    fn main_settings(&self) -> &'static [usize] {
        &[1]
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![ParamDef { label: "With", kind: Kind::Level, default: Value::Choice(0), show_if: None }, num("Amount", 0.0, 1.0, false, false, Unit::None, 0.5)]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        // What it is mixed with is the wire into its second input, which the settings don't know.
        format!("{:.0} % mixed in", 100.0 * v[1].num())
    }
    fn second_input(&self, v: &Params) -> Option<usize> {
        Some(v[BLEND_WITH].choice())
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        Some(0)
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Out {
        let other = cx.second.unwrap_or(p);
        if (other.w, other.h) != (p.w, p.h) {
            return Err(FilterError::Msg("That level is another size: a crop, bin or rotate lies between".into()));
        }
        let t = v[1].num() as f32;
        Ok(p.data.par_iter().zip(other.data.par_iter()).map(|(a, b)| a + t * (b - a)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::super::NoChannels;
    use super::*;

    fn timing() -> mains::Timing {
        mains::Timing { dwell_s: 1e-5, line_s: 128.0 * 1e-5 + 1e-4, sync: false, mains_hz: 50.0 }
    }

    fn noise(seed: u32) -> Plane {
        let mut x = seed.wrapping_mul(2654435761) | 1;
        let d = (0..128 * 128)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 16) as f32
            })
            .collect();
        Plane::new(128, 128, d)
    }

    /// A job that is not running, in a given state.
    fn parked(seed: u32, waiting: usize, finished: bool) -> MainsJob {
        MainsJob {
            input: noise(seed),
            timing: timing(),
            orders: vec![1],
            cancel: Arc::new(AtomicBool::new(false)),
            progress: Arc::new(AtomicU32::new(0)),
            done: Arc::new(Mutex::new(finished.then_some(MainsEnd::Stopped))),
            waiting: Arc::new(AtomicUsize::new(waiting)),
        }
    }

    #[test]
    fn wiener_keeps_the_preview_and_the_full_image_apart() {
        let f = FourierNoise::default();
        let stop = Stop::never();
        let (full, preview) = (noise(21), noise(22));
        let first = f.prepared(&full, &stop).unwrap().unwrap();
        f.prepared(&preview, &stop).unwrap().unwrap();
        // The full image's part is still there after the preview's, and used again.
        assert!(Arc::ptr_eq(&first, &f.prepared(&full, &stop).unwrap().unwrap()));
        // A third image pushes out the oldest; an image that is gone is let go.
        drop(preview);
        f.prepared(&noise(23), &stop).unwrap().unwrap();
        assert_eq!(f.kept.len(), 2);
        assert!(Arc::ptr_eq(&first, &f.prepared(&full, &stop).unwrap().unwrap()));
    }

    #[test]
    fn a_new_image_stops_only_what_nobody_is_waiting_for() {
        let m = Mains::default();
        let (wanted, unwanted, result) = (parked(1, 1, false), parked(2, 0, false), parked(3, 0, true));
        m.jobs.lock().unwrap().extend([wanted.clone(), unwanted.clone(), result.clone()]);
        let (new, _w) = m.join(&noise(4), timing(), &[1]);
        assert!(!wanted.cancel.load(Ordering::Relaxed), "a job someone is waiting for was stopped");
        assert!(unwanted.cancel.load(Ordering::Relaxed), "a job nobody wants kept running");
        let jobs = m.jobs.lock().unwrap();
        let has = |j: &MainsJob| jobs.iter().any(|x| Arc::ptr_eq(&x.cancel, &j.cancel));
        assert!(has(&wanted) && has(&result) && has(&new) && !has(&unwanted));
            // Only a few finished results are kept.
        {
            let m = Mains::default();
            let old: Vec<MainsJob> = (0..5).map(|k| parked(k + 1, 0, true)).collect();
            m.jobs.lock().unwrap().extend(old.iter().cloned());
            let _new = m.join(&noise(9), timing(), &[1]);
            assert_eq!(m.jobs.lock().unwrap().len(), MAINS_KEPT + 1);
            // The newest are the ones kept.
            assert!(!old[4].cancel.load(Ordering::Relaxed) && !old[3].cancel.load(Ordering::Relaxed) && old[2].cancel.load(Ordering::Relaxed));
    
        }
            // Asking again for the same image reuses its job.
        {
            let m = Mains::default();
            let p = noise(5);
            let (a, wa) = m.join(&p, timing(), &[1]);
            let (b, wb) = m.join(&p, timing(), &[1]);
            assert!(Arc::ptr_eq(&a.cancel, &b.cancel));
            assert_eq!(a.waiting.load(Ordering::SeqCst), 2);
            drop((wa, wb));
            assert_eq!(a.waiting.load(Ordering::SeqCst), 0);
    
        }
    }

    /// A lattice whose lines are moved and brightened by known, irregular amounts.
    fn jittered() -> Plane {
        let (w, h) = (160usize, 160usize);
        let mut x = 77u32;
        let mut rand = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let jitter: Vec<(f32, f32)> = (0..h).map(|_| (2.0 * rand(), 8.0 * rand())).collect();
        let tau = std::f32::consts::TAU;
        let d = (0..h).flat_map(|y| {
            let (s, b) = jitter[y];
            (0..w).map(move |i| 100.0 + b + 30.0 * ((i as f32 - s) * tau / 14.0).cos() + 12.0 * (y as f32 * tau / 23.0).cos())
        });
        Plane::new(w, h, d.collect())
    }

    fn scan_cx<'a>(info: &'a ImageInfo, step: f64, stop: &'a Stop, progress: &'a AtomicU32, note: &'a Mutex<Option<String>>) -> Cx<'a> {
        Cx { info, step, stop, channels: &NoChannels, progress, note, slow: None, second: None }
    }

    /// The defaults with Shift on (it is off by default).
    fn shift_on(f: &ScanLines, info: &ImageInfo) -> Params {
        let mut v: Params = f.params(info).into_iter().map(|d| d.default).collect();
        v[2] = Value::Choice(1);
        v
    }

    #[test]
    fn the_lines_window_shows_what_the_filter_measured() {
        let f = ScanLines::default();
        let info = ImageInfo { w: 160, h: 160, scale: Some(0.02), unit: "nm".into(), ..Default::default() };
        let p = jittered();
        let v = shift_on(&f, &info);
        let (columns, o) = ScanLines::options(&v);
        let want = scanline::correct(&p.data, p.w, p.h, columns, o, &Stop::never()).unwrap();
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        f.apply(&p, &v, &scan_cx(&info, 1.0, &stop, &progress, &note)).unwrap();
        let d = f.tool_data(&p, &v, &info, &stop).unwrap();
        assert_eq!(d.charts.len(), 2);
        let (shift, bright) = (&d.charts[0].series[0].points, &d.charts[1].series[0].points);
        assert_eq!((shift.len(), bright.len()), (160, 160));
        for y in 0..160 {
            // 20 pm per pixel.
            assert!((shift[y][1] - want.shifts[y] * 20.0).abs() < 1e-3);
            assert_eq!(bright[y][1], want.offsets[y]);
        }
        assert!(want.shifts.iter().any(|v| v.abs() > 0.05), "the test image should have shifts");
        assert!(d.charts[0].y_label.contains("pm"));
        let t = d.table.unwrap();
        assert_eq!((t.rows[0][0].as_str(), t.rows[1][0].as_str()), ("Shift", "Brightness"));
    }

    #[test]
    fn the_lines_window_reuses_the_last_run() {
        let f = ScanLines::default();
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let p = jittered();
        let v = shift_on(&f, &info);
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        f.apply(&p, &v, &scan_cx(&info, 1.0, &stop, &progress, &note)).unwrap();
        // Mark the stored result: if the window measured again, the mark would be gone.
        f.last.lock().unwrap().last_mut().unwrap().shifts = Arc::new(vec![7.5; 160]);
        let d = f.tool_data(&p, &v, &info, &stop).unwrap();
        assert!(d.charts[0].series[0].points.iter().all(|q| q[1] == 7.5));
        // A reduced preview must not replace it.
        let small = Plane::new(80, 80, dsp::box_down(&p.data, 160, 160, 2).0);
        f.apply(&small, &v, &scan_cx(&info, 2.0, &stop, &progress, &note)).unwrap();
        let d = f.tool_data(&p, &v, &info, &stop).unwrap();
        assert!(d.charts[0].series[0].points.iter().all(|q| q[1] == 7.5));
        // Nor another image run in between (a second pass, a video, a save).
        let other = jittered();
        f.apply(&other, &v, &scan_cx(&info, 1.0, &stop, &progress, &note)).unwrap();
        let d = f.tool_data(&p, &v, &info, &stop).unwrap();
        assert!(d.charts[0].series[0].points.iter().all(|q| q[1] == 7.5));
        // Another strength doesn't match, so it is measured.
        let mut w = v.clone();
        w[3] = Value::Num(0.5);
        let d = f.tool_data(&p, &w, &info, &stop).unwrap();
        assert!(d.charts[0].series[0].points.iter().any(|q| q[1] != 7.5));
            // A freed image is not taken for a new one.
        {
            let f = ScanLines::default();
            let info = ImageInfo { w: 160, h: 160, ..Default::default() };
            let v = shift_on(&f, &info);
            let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
            let p = jittered();
            f.apply(&p, &v, &scan_cx(&info, 1.0, &stop, &progress, &note)).unwrap();
            f.last.lock().unwrap().last_mut().unwrap().shifts = Arc::new(vec![7.5; 160]);
            drop(p);
            let other = jittered();
            let d = f.tool_data(&other, &v, &info, &stop).unwrap();
            assert!(d.charts[0].series[0].points.iter().any(|q| q[1] != 7.5));
    
        }
    }

    #[test]
    fn a_strength_move_uses_the_kept_shifts_and_matches_a_fresh_correction() {
        let f = ScanLines::default();
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let p = jittered();
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        for columns in [0, 1] {
            let mut v = shift_on(&f, &info);
            v[0] = Value::Choice(columns);
            f.apply(&p, &v, &scan_cx(&info, 1.0, &stop, &progress, &note)).unwrap();
            for strength in [0.5, 0.2] {
                v[3] = Value::Num(strength);
                let got = f.apply(&p, &v, &scan_cx(&info, 1.0, &stop, &progress, &note)).unwrap();
                let (c, o) = ScanLines::options(&v);
                assert_eq!(got, scanline::correct(&p.data, p.w, p.h, c, o, &stop).unwrap().image);
            }
        }
        assert_eq!(f.shifts.len(), 2);
    }

    #[test]
    fn the_lines_window_follows_its_settings() {
        let f = ScanLines::default();
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let p = jittered();
        let mut v = shift_on(&f, &info);
        let stop = Stop::never();
        v[0] = Value::Choice(1);
        let d = f.tool_data(&p, &v, &info, &stop).unwrap();
        assert_eq!(d.charts[0].x_label, "Column");
        v[2] = Value::Choice(0);
        let d = f.tool_data(&p, &v, &info, &stop).unwrap();
        assert_eq!(d.charts.len(), 1);
        assert_eq!(d.charts[0].series[0].name, "Brightness");
        v[1] = Value::Choice(0);
        let d = f.tool_data(&p, &v, &info, &stop).unwrap();
        assert!(d.charts.is_empty() && d.note.is_none());
    }

    #[test]
    fn the_noise_window_shows_the_level_each_filter_takes_off() {
        let info = ImageInfo { w: 128, h: 128, scale: Some(0.05), unit: "nm".into(), ..Default::default() };
        let p = noise(21);
        let stop = Stop::never();
        let level = |d: &ToolData, s: usize, i: usize| d.charts[0].series[s].points[i][1];
        let wiener = FourierNoise::default().tool_data(&p, &vec![Value::Num(2.0), Value::Choice(0)], &info, &stop).unwrap();
        assert_eq!(wiener.charts[0].series.len(), 3);
        assert!((level(&wiener, 2, 10) - level(&wiener, 1, 10) - 2f32.log10()).abs() < 1e-4);
        let absf = FourierNoise::default().tool_data(&p, &vec![Value::Num(2.0), Value::Choice(1)], &info, &stop).unwrap();
        assert!((level(&absf, 2, 10) - level(&absf, 1, 10) - std::f32::consts::PI.log10()).abs() < 1e-4);
        // At strength 1 the Wiener level is the noise level: one line, named as both.
        let one = FourierNoise::default().tool_data(&p, &vec![Value::Num(1.0), Value::Choice(0)], &info, &stop).unwrap();
        assert_eq!(one.charts[0].series.len(), 2);
        assert_eq!(one.charts[0].series[1].name, "Measured noise, taken off");
        // At no strength nothing is taken off.
        assert_eq!(FourierNoise::default().tool_data(&p, &vec![Value::Num(0.0), Value::Choice(0)], &info, &stop).unwrap().charts[0].series.len(), 2);
        // The highest frequency is one cycle per two pixels, here 10 per nm.
        let last = *wiener.charts[0].series[0].points.last().unwrap();
        assert!((last[0] - 10.0).abs() < 1e-3);
        assert!(wiener.charts[0].x_label.contains("1/nm"));
    }

    #[test]
    fn the_fft_mask_is_what_the_filter_does() {
        let f = FftFilter::default();
        let (w, h) = (256usize, 256usize);
        let info = ImageInfo { w, h, ..Default::default() };
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        for (mode, shape) in [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)] {
            let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
            v[0] = Value::Choice(mode);
            v[1] = Value::Choice(shape);
            v[2] = Value::Num(6.0);
            v[3] = Value::Num(40.0);
            let empty = Plane::new(w, h, vec![0.0; w * h]);
            let d = f.tool_data(&empty, &v, &info, &stop).unwrap();
            let mask = d.fft_mask.unwrap();
            assert_eq!(mask.rings.len(), if mode == 2 { 2 } else { 1 });
            // A wave that fits the filter's mirrored edges exactly: only its height changes.
            for k in [6usize, 20, 45, 90] {
                let freq = k as f64 / (2.0 * w as f64);
                let wave: Vec<f32> = (0..h).flat_map(|_| (0..w).map(move |x| (std::f64::consts::PI * k as f64 * (x as f64 + 0.5) / w as f64).cos() as f32)).collect();
                let out = f.apply(&Plane::new(w, h, wave.clone()), &v, &Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None }).unwrap();
                let top: f64 = wave.iter().zip(&out).map(|(a, b)| (*a * *b) as f64).sum();
                let bottom: f64 = wave.iter().map(|a| (*a * *a) as f64).sum();
                let measured = top / bottom;
                assert!((measured - (mask.gain)(freq)).abs() < 0.01, "mode {mode} shape {shape} at {freq}: filter {measured}, mask {}", (mask.gain)(freq));
            }
        }
    }

    #[test]
    fn the_fft_filter_keeps_its_transform_with_the_same_result() {
        let f = FftFilter::default();
        let p = noise(5);
        let info = ImageInfo { w: p.w, h: p.h, ..Default::default() };
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        for (mode, fine) in [(0, 6.0), (2, 9.0), (1, 6.0)] {
            let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
            v[0] = Value::Choice(mode);
            v[2] = Value::Num(fine);
            let (a, b, shape) = FftFilter::cut(&v, &info);
            assert_eq!(f.apply(&p, &v, &cx).unwrap(), dsp::bandpass(&p.data, p.w, p.h, a, b, shape, &stop).unwrap());
        }
        assert_eq!(f.coefficients.len(), 1);
    }

    #[test]
    fn despike_and_local_wiener_keep_their_windows_with_the_same_result() {
        let mut p = noise(9);
        let mut d = p.data.to_vec();
        d[300] = 1e9;
        p = Plane::new(p.w, p.h, d);
        let info = ImageInfo { w: p.w, h: p.h, ..Default::default() };
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let (lw, ds) = (LocalWiener::default(), Despike::default());
        for (r, s) in [(2.0, 0.5), (2.0, 1.5), (3.0, 1.0)] {
            let mut v: Params = lw.params(&info).into_iter().map(|d| d.default).collect();
            (v[0], v[1]) = (Value::Num(r), Value::Num(s));
            assert_eq!(lw.apply(&p, &v, &cx).unwrap(), dsp::local_wiener(&p.data, p.w, p.h, r as usize, s, &stop).unwrap());
            let mut v: Params = ds.params(&info).into_iter().map(|d| d.default).collect();
            (v[0], v[1]) = (Value::Num(s * 4.0), Value::Num(r));
            assert_eq!(ds.apply(&p, &v, &cx).unwrap(), dsp::despike_shaped(&p.data, p.w, p.h, s * 4.0, r as usize, Shape::from_choice(v[2].choice()), &stop).unwrap());
        }
        // One kept for each radius, the last two.
        assert_eq!((lw.moments.len(), ds.prepared.len()), (2, 2));
    }

    #[test]
    fn despikes_preparation_for_a_preview_is_kept_though_a_newer_move_has_arrived() {
        let p = noise(11);
        let info = ImageInfo { w: p.w, h: p.h, ..Default::default() };
        // A request already overtaken, as every one is during a drag faster than the preparation.
        let (overtaken, progress, note) = (Stop::flag(Arc::new(AtomicBool::new(true))), AtomicU32::new(0), Mutex::new(None));
        assert!(overtaken.stale());
        let cx = Cx { info: &info, step: 1.0, stop: &overtaken, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let ds = Despike::default();
        let v: Params = ds.params(&info).into_iter().map(|d| d.default).collect();
        assert_eq!(ds.apply(&p, &v, &cx).unwrap(), dsp::despike_shaped(&p.data, p.w, p.h, v[0].num(), 1, Shape::Square, &Stop::never()).unwrap());
        assert_eq!(ds.prepared.len(), 1);
        // The plain function, which keeps nothing, still stops.
        assert!(dsp::despike_shaped(&p.data, p.w, p.h, v[0].num(), 1, Shape::Square, &overtaken).is_err());
    }

    fn mains_params(info: &ImageInfo) -> Params {
        let mut v: Params = Mains::default().params(info).into_iter().map(|d| d.default).collect();
        v[5] = Value::Num(10.0);
        v[6] = Value::Num(100.0);
        v
    }

    #[test]
    fn the_window_uses_the_finished_measurement() {
        let m = Mains::default();
        let info = ImageInfo { w: 128, h: 128, ..Default::default() };
        let (p, v) = (noise(7), mains_params(&info));
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        m.apply(&p, &v, &cx).unwrap();
        let job = m.jobs.lock().unwrap()[0].clone();
        let before = match job.done.lock().unwrap().clone() {
            Some(MainsEnd::Measured(x)) => x,
            _ => panic!("no measurement"),
        };
        let d = m.tool_data(&p, &v, &info, &stop).unwrap();
        let jobs = m.jobs.lock().unwrap();
        assert_eq!(jobs.len(), 1, "the window started another measurement");
        assert!(Arc::ptr_eq(&jobs[0].cancel, &job.cancel));
        match jobs[0].done.lock().unwrap().clone() {
            Some(MainsEnd::Measured(x)) => assert!(Arc::ptr_eq(&x, &before)),
            _ => panic!("the measurement is gone"),
        }
        let t = d.table.unwrap();
        assert_eq!(t.rows.len(), 3);
        assert_eq!((t.rows[0][0].as_str(), t.rows[2][0].as_str()), ("50 Hz", "150 Hz"));
        // Random noise has no wobble: each harmonic says why it isn't corrected.
        assert_eq!(d.note.unwrap().lines().count(), before.harmonics.iter().filter(|g| !g.usable).count());
    }

    #[test]
    fn the_window_reports_settings_the_filter_cant_use() {
        let m = Mains::default();
        let info = ImageInfo { w: 128, h: 128, ..Default::default() };
        let mut v = mains_params(&info);
        v[5] = Value::Num(0.0);
        assert!(matches!(m.tool_data(&noise(8), &v, &info, &Stop::never()), Err(FilterError::Msg(_))));
        assert!(m.jobs.lock().unwrap().is_empty());
    }

    #[test]
    fn a_stopped_window_request_returns_and_leaves_the_measurement_running_for_others() {
        let m = Mains::default();
        let info = ImageInfo { w: 128, h: 128, ..Default::default() };
        let (p, v) = (noise(9), mains_params(&info));
        let stopped = Stop::flag(Arc::new(AtomicBool::new(true)));
        // Stopped from the start: it returns whether or not the measurement has finished.
        match m.tool_data(&p, &v, &info, &stopped) {
            Err(FilterError::Cancelled) | Ok(_) => {}
            Err(FilterError::Msg(e)) => panic!("{e}"),
        }
        let job = m.jobs.lock().unwrap()[0].clone();
        assert!(!job.cancel.load(Ordering::Relaxed));
        assert_eq!(job.waiting.load(Ordering::SeqCst), 0);
        assert!(m.tool_data(&p, &v, &info, &Stop::never()).is_ok());
    }

    /// The window's plain thread and a rayon pool ask for one image at once, which is how the two
    /// meet in the program.
    #[test]
    fn the_window_and_the_pool_share_a_measurement() {
        let m = Mains::default();
        let info = ImageInfo { w: 128, h: 128, ..Default::default() };
        let (p, v) = (noise(10), mains_params(&info));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| assert!(m.tool_data(&p, &v, &info, &Stop::never()).is_ok()));
            }
            pool.install(|| {
                (0..4).into_par_iter().for_each(|_| {
                    let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
                    let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
                    assert!(m.apply(&p, &v, &cx).is_ok());
                });
            });
        });
        assert_eq!(m.jobs.lock().unwrap().len(), 1);
    }

    #[test]
    fn requests_on_different_images_all_finish() {
        let m = Mains::default();
        let info = ImageInfo { w: 128, h: 128, ..Default::default() };
        let images: Vec<Plane> = (1..=4).map(noise).collect();
        std::thread::scope(|s| {
            for p in &images {
                let (m, info) = (&m, &info);
                s.spawn(move || {
                    let stop = Stop::flag(Arc::new(AtomicBool::new(false)));
                    let (progress, note) = (AtomicU32::new(0), Mutex::new(None));
                    let cx = Cx { info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
                    assert!(m.measured(p, timing(), &[1], &cx).is_ok(), "a request was cancelled by another");
                });
            }
        });
    }
}
