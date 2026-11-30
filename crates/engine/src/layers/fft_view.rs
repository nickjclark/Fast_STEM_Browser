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

/// The spot nearest a click, if one stands out from the noise: in cycles per image pixel, as the
/// one of its mirror pair with positive x. `reach` is in FFT pixels.
pub fn find_spot(im: &FftImage, click: [f64; 2], reach: f64) -> Option<[f64; 2]> {
    let map = im.spots.get_or_init(|| spectral::SpotMap::from_magnitude(&im.mag, im.n, im.dc_radius));
    let (b, ratio) = map.snap_with_ratio(click[0] / im.df, click[1] / im.df, [reach, reach]).or_else(|| {
        // The mirror of a click on the other half is the same spot.
        map.snap_with_ratio(-click[0] / im.df, -click[1] / im.df, [reach, reach])
    })?;
    if ratio < SPOT_RATIO {
        return None;
    }
    // Between FFT pixels: a parabola through the log of the peak and its neighbours.
    let n = im.n as isize;
    let at = |x: isize, y: isize| -> f64 {
        let (px, py) = (x + n / 2, y + n / 2);
        if px < 0 || py < 0 || px >= n || py >= n { 1e-30 } else { (im.mag[(py * n + px) as usize] as f64).max(1e-30).ln() }
    };
    let (kx, ky) = (b[0] as isize, b[1] as isize);
    let vertex = |a: f64, m: f64, c: f64| {
        let d = a - 2.0 * m + c;
        if d < 0.0 { (0.5 * (a - c) / d).clamp(-1.0, 1.0) } else { 0.0 }
    };
    let dx = vertex(at(kx - 1, ky), at(kx, ky), at(kx + 1, ky));
    let dy = vertex(at(kx, ky - 1), at(kx, ky), at(kx, ky + 1));
    Some([(b[0] + dx) * im.df, (b[1] + dy) * im.df])
}

/// The direction of a spot from the image's horizontal, anticlockwise, in degrees from 0 up to 180.
/// A spot and its mirror give the same angle.
pub fn angle_deg(f: [f64; 2]) -> f64 {
    let a = (-f[1]).atan2(f[0]).to_degrees().rem_euclid(180.0);
    // Adding zero turns a negative zero into a plain one.
    if a >= 180.0 { 0.0 } else { a + 0.0 }
}

/// The angle between two lattice directions, from 0 to 90 degrees.
pub fn angle_between(a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = (angle_deg(a) - angle_deg(b)).abs();
    d.min(180.0 - d)
}

/// Fringes at a place on the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fringes {
    /// Phase of the wave at the centre, in radians: a bright line is at distance
    /// `(m - phase / 2 pi) * spacing` along the wave's direction, for whole numbers `m`.
    pub phase: f64,
    /// How clearly this wave is present under the ruler: about 1.4 for a pure wave, near 0 if not.
    pub clarity: f64,
}

/// Find the phase of the wave `f` (cycles per pixel) in the pixels around `centre`, within about
/// four and a half spacings. Pixel `i` is centred at `i + 0.5`. `None` if that is off the image.
pub fn fringes_at(frame: &[f32], w: usize, h: usize, centre: [f64; 2], f: [f64; 2]) -> Option<Fringes> {
    let size = f[0].hypot(f[1]);
    if size <= 0.0 {
        return None;
    }
    let reach = (4.5 / size).max(3.0);
    let (x0, x1) = (((centre[0] - reach).floor().max(0.0)) as usize, ((centre[0] + reach).ceil().min(w as f64)) as usize);
    let (y0, y1) = (((centre[1] - reach).floor().max(0.0)) as usize, ((centre[1] + reach).ceil().min(h as f64)) as usize);
    if x1 <= x0 + 1 || y1 <= y0 + 1 {
        return None;
    }
    // At most about 128 samples across: still many per fringe, and cheap enough for every frame.
    let step = ((x1 - x0).max(y1 - y0) / 128).max(1);
    let tau = std::f64::consts::TAU;
    let weight = |x: usize, y: usize| {
        let (dx, dy) = ((x as f64 + 0.5 - centre[0]) / reach, (y as f64 + 0.5 - centre[1]) / reach);
        let r = dx.hypot(dy);
        if r >= 1.0 { 0.0 } else { 0.5 + 0.5 * (std::f64::consts::PI * r).cos() }
    };
    let (mut sw, mut sv) = (0f64, 0f64);
    for y in (y0..y1).step_by(step) {
        for x in (x0..x1).step_by(step) {
            let g = weight(x, y);
            let v = frame[y * w + x] as f64;
            if g > 0.0 && v.is_finite() {
                sw += g;
                sv += g * v;
            }
        }
    }
    if sw <= 0.0 {
        return None;
    }
    let mean = sv / sw;
    let (mut re, mut im, mut power) = (0f64, 0f64, 0f64);
    for y in (y0..y1).step_by(step) {
        for x in (x0..x1).step_by(step) {
            let g = weight(x, y);
            let v = frame[y * w + x] as f64 - mean;
            if g > 0.0 && v.is_finite() {
                let t = tau * (f[0] * (x as f64 + 0.5 - centre[0]) + f[1] * (y as f64 + 0.5 - centre[1]));
                let (s, c) = t.sin_cos();
                re += g * v * c;
                im -= g * v * s;
                power += g * v * v;
            }
        }
    }
    if power <= 0.0 {
        return None;
    }
    Some(Fringes { phase: im.atan2(re), clarity: 2.0 * re.hypot(im) / sw / (power / sw).sqrt() })
}

/// Distances from the ruler's centre, along the wave's direction, of `count` bright lines around
/// it, in pixels.
pub fn line_offsets(phase: f64, spacing: f64, count: usize) -> Vec<f64> {
    let first = -phase / std::f64::consts::TAU;
    let first = first - first.round();
    let k0 = -((count as isize - 1) / 2);
    (0..count as isize).map(|i| (first + (k0 + i) as f64) * spacing).collect()
}

/// The binned pixels of `a` (given in pixels of this copy), as `bw` x `bh`.
fn binned(p: &Pixels, a: Area, bin: usize) -> (Vec<f32>, usize, usize) {
    let frame = &p.data[p.offset..p.offset + p.w * p.h];
    let (bw, bh) = ((a.w / bin).max(1), (a.h / bin).max(1));
    let mut out = vec![0f32; bw * bh];
    out.par_chunks_mut(bw).enumerate().for_each(|(j, o)| {
        for k in 0..bin {
            let y = a.y0 + j * bin + k;
            if y >= p.h {
                break;
            }
            let row = &frame[y * p.w..(y + 1) * p.w];
            for (i, v) in o.iter_mut().enumerate() {
                for x in a.x0 + i * bin..(a.x0 + (i + 1) * bin).min(p.w) {
                    *v += row[x];
                }
            }
        }
        let g = 1.0 / (bin * bin) as f32;
        for v in o.iter_mut() {
            *v = if v.is_finite() { *v * g } else { 0.0 };
        }
    });
    (out, bw, bh)
}

/// The magnitude of the windowed, padded transform, centred.
fn magnitude(src: &[f32], bw: usize, bh: usize, n: usize, window: Window, round: bool, stop: &Stop) -> Res<Vec<f32>> {
    let mut c = src.to_vec();
    if round {
        // The disc (an ellipse, on an area that isn't square) touching the area's edges.
        let (hx, hy) = (((bw.max(2) - 1) as f64 / 2.0), ((bh.max(2) - 1) as f64 / 2.0));
        c.par_chunks_mut(bw).enumerate().for_each(|(y, o)| {
            let dy = (y as f64 - hy) / hy;
            for (x, v) in o.iter_mut().enumerate() {
                let dx = (x as f64 - hx) / hx;
                *v *= window.radial(dx.hypot(dy));
            }
        });
    } else {
        let (wx, wy) = (window.weights(bw), window.weights(bh));
        c.par_chunks_mut(bw).zip(wy.par_iter()).for_each(|(o, b)| {
            for (v, a) in o.iter_mut().zip(&wx) {
                *v *= a * b;
            }
        });
    }
    let sp = spectral::rfft2_padded(&c, bw, bh, n, stop)?;
    drop(c);
    stop.check()?;
    Ok(centred(&sp.data, n))
}

/// Rows of this many output pixels are filled together, so that the transform is read in short
/// runs rather than a value at a time across it.
const CENTRE_BLOCK: usize = 32;

/// The magnitude of a real transform with zero frequency moved to the middle. `data` is as
/// `rfft2_padded` leaves it: one row per x frequency from 0 to n / 2, each holding every y
/// frequency. Negative x frequencies are the mirror images of positive ones.
fn centred(data: &[spectral::C], n: usize) -> Vec<f32> {
    let half = (n / 2) as isize;
    let mut out = vec![0f32; n * n];
    out.par_chunks_mut(CENTRE_BLOCK * n).enumerate().for_each(|(b, block)| {
        let rows = block.len() / n;
        let y0 = (b * CENTRE_BLOCK) as isize - half;
        for px in 0..n {
            let fx = px as isize - half;
            let (kx, sign) = if fx < 0 { (-fx, -1) } else { (fx, 1) };
            let col = &data[kx as usize * n..(kx as usize + 1) * n];
            for r in 0..rows {
                let ky = (sign * (y0 + r as isize)).rem_euclid(n as isize) as usize;
                block[r * n + px] = col[ky].norm();
            }
        }
    });
    out
}

/// The picture for display: at most `MAX_PICTURE` across. Each pixel is the RMS of the FFT pixels
/// it covers, so that a spot keeps its strength.
fn reduced(mag: &Arc<Vec<f32>>, n: usize) -> (Arc<Vec<f32>>, usize, usize) {
    let f = n.div_ceil(MAX_PICTURE).max(1);
    if f == 1 {
        return (mag.clone(), n, 1);
    }
    let m = n / f;
    let mut out = vec![0f32; m * m];
    out.par_chunks_mut(m).enumerate().for_each(|(j, o)| {
        for (i, v) in o.iter_mut().enumerate() {
            let mut sum = 0f32;
            for y in j * f..(j + 1) * f {
                for x in i * f..(i + 1) * f {
                    let a = mag[y * n + x];
                    sum += a * a;
                }
            }
            *v = (sum / (f * f) as f32).sqrt();
        }
    });
    (Arc::new(out), m, f)
}

/// Whether picture pixel (x, y) is outside the central disc.
#[inline]
fn outside(x: usize, y: usize, centre: f64, r2: f64) -> bool {
    let (dx, dy) = (x as f64 - centre, y as f64 - centre);
    dx * dx + dy * dy > r2
}

/// The limits of a magnitude picture of side `m`, leaving out a disc of radius `dc` around the
/// centre so that the central peak can't set the scale.
pub fn levels(d: &[f32], m: usize, centre: f64, dc: f64) -> Levels {
    let r2 = dc * dc;
    let (min, max) = d
        .par_chunks(m)
        .enumerate()
        .map(|(y, row)| {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for (x, v) in row.iter().enumerate() {
                lo = lo.min(*v);
                if *v > hi && outside(x, y, centre, r2) {
                    hi = *v;
                }
            }
            (lo, hi)
        })
        .reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    let (min, max) = if min.is_finite() && max.is_finite() && max > min { (min, max) } else { (0.0, 1.0) };
    // Log: black at the median, from a sample.
    let step = (m / 512).max(1);
    let mut s: Vec<f32> = (0..m).step_by(step).flat_map(|y| (0..m).step_by(step).filter(move |x| outside(*x, y, centre, r2)).map(move |x| d[y * m + x])).filter(|v| *v > 0.0).collect();
    let log_max = max.max(1e-30).log10();
    let log_min = if s.is_empty() {
        log_max - 1.0
    } else {
        let mid = s.len() / 2;
        s.select_nth_unstable_by(mid, f32::total_cmp).1.log10()
    };
    let log_min = if log_min < log_max { log_min } else { log_max - 1.0 };
    Levels { min, max, log_min, log_max, limit: max.abs().max(min.abs()).max(1e-30) }
}

/// Histograms of a picture, between its Normal limits and between its Log limits.
fn histograms(d: &[f32], l: &Levels) -> [Vec<u32>; 2] {
    let step = (d.len() >> 18).max(1);
    let (mut a, mut b) = (vec![0u32; 256], vec![0u32; 256]);
    let (span, log_span) = ((l.max - l.min).max(1e-30), (l.log_max - l.log_min).max(1e-30));
    for v in d.iter().step_by(step) {
        let t = ((v - l.min) / span).clamp(0.0, 1.0).powf(HIST_POWER);
        a[((t * 255.0) as usize).min(255)] += 1;
        if *v > 0.0 {
            let t = (v.log10() - l.log_min) / log_span;
            if (0.0..=1.0).contains(&t) {
                b[((t * 255.0) as usize).min(255)] += 1;
            }
        }
    }
    [a, b]
}

static NEXT_PICTURE: AtomicU64 = AtomicU64::new(1);

/// A picture as an image the GPU view can draw. Marked so it can't be confused with a file.
fn as_loaded(data: Arc<Vec<f32>>, m: usize) -> Arc<Loaded> {
    let key = 3u64 << 62 | NEXT_PICTURE.fetch_add(1, Ordering::Relaxed);
    Arc::new(Loaded {
        key,
        channel: 0,
        path: PathBuf::new(),
        meta: ThumbMeta { w: m, h: m, frames: 1, dtype: "FFT".into(), ..Default::default() },
        data,
        nframes: 1,
        small: Vec::new(),
        small_wh: (0, 0),
        complete: true,
        shown_now: false,
        sorted: Vec::new(),
        hist: Vec::new(),
        hist_range: (0.0, 1.0),
        read_ms: 0.0,
        stats_ms: 0.0,
        version: 0,
    })
}

/// Work out an FFT for display.
pub fn compute(r: &Request, stop: &Stop) -> Res<FftImage> {
    let t = Instant::now();
    let p = &r.pixels;
    let step = p.step.max(1);
    let grid = Grid::new(p.w, p.h, p.nm_per_px.map(|s| s * step as f64), r.padding);
    let whole = Area { x0: 0, y0: 0, w: p.w * step, h: p.h * step };
    let area = r.area.unwrap_or(whole);
    let here = Area {
        x0: (area.x0 / step).min(p.w.saturating_sub(1)),
        y0: (area.y0 / step).min(p.h.saturating_sub(1)),
        w: (area.w / step).clamp(1, p.w),
        h: (area.h / step).clamp(1, p.h),
    };
    let here = Area { w: here.w.min(p.w - here.x0), h: here.h.min(p.h - here.y0), ..here };
    let (src, bw, bh) = binned(p, here, grid.bin);
    stop.check()?;
    let n = grid.n.max(bw).max(bh);
    let mag = Arc::new(magnitude(&src, bw, bh, n, r.window, r.round && r.area.is_some(), stop)?);
    drop(src);
    stop.check()?;
    // In bins of the unpadded transform: the central peak and its first side lobes.
    let dc_radius = ((r.window.lobe() + 2.5) * n as f64 / bw.min(bh).max(1) as f64).max(3.0);
    Ok(finish(mag, n, 1.0 / (n * grid.bin * step) as f64, p.nm_per_px, grid.bin, dc_radius, area, r.area.is_none(), false, t))
}

#[allow(clippy::too_many_arguments)]
fn finish(mag: Arc<Vec<f32>>, n: usize, df: f64, nm_per_px: Option<f64>, bin: usize, dc_radius: f64, area: Area, whole: bool, signed: bool, t: Instant) -> FftImage {
    let (pic, m, reduce) = reduced_any(&mag, n, signed);
    let centre = (n / 2) as f64 / reduce as f64;
    let lv = if signed { signed_levels(&pic, m, centre, dc_radius / reduce as f64) } else { levels(&pic, m, centre, dc_radius / reduce as f64) };
    let hist = if signed { signed_histogram(&pic, lv.limit) } else { histograms(&pic, &lv) };
    let picture = as_loaded(pic, m);
    FftImage { mag, n, df, nm_per_px, bin, dc_radius, picture, reduce, levels: lv, hist, area, whole, signed, ms: t.elapsed().as_secs_f64() * 1e3, spots: OnceLock::new(), polar: OnceLock::new() }
}

/// As [`reduced`], for a signed picture: each pixel is the mean, so that opposite signs can cancel.
fn reduced_any(mag: &Arc<Vec<f32>>, n: usize, signed: bool) -> (Arc<Vec<f32>>, usize, usize) {
    if !signed {
        return reduced(mag, n);
    }
    let f = n.div_ceil(MAX_PICTURE).max(1);
    if f == 1 {
        return (mag.clone(), n, 1);
    }
    let m = n / f;
    let mut out = vec![0f32; m * m];
    out.par_chunks_mut(m).enumerate().for_each(|(j, o)| {
        for (i, v) in o.iter_mut().enumerate() {
            let mut sum = 0f32;
            for y in j * f..(j + 1) * f {
                sum += mag[y * n + i * f..y * n + (i + 1) * f].iter().sum::<f32>();
            }
            *v = sum / (f * f) as f32;
        }
    });
    (Arc::new(out), m, f)
}

/// The limit of a signed picture: symmetric, from the largest size outside the central disc. A
/// removed spot is only a few pixels, so this is the maximum rather than a percentile.
pub fn signed_levels(d: &[f32], m: usize, centre: f64, dc: f64) -> Levels {
    let r2 = dc * dc;
    let limit = d
        .par_chunks(m)
        .enumerate()
        .map(|(y, row)| row.iter().enumerate().filter(|(x, v)| v.is_finite() && outside(*x, y, centre, r2)).fold(0f32, |a, (_, v)| a.max(v.abs())))
        .reduce(|| 0.0, f32::max);
    let limit = if limit > 0.0 { limit } else { 1.0 };
    Levels { min: -limit, max: limit, log_min: -limit, log_max: limit, limit }
}

fn signed_histogram(d: &[f32], limit: f32) -> [Vec<u32>; 2] {
    let step = (d.len() >> 18).max(1);
    let mut a = vec![0u32; 256];
    for v in d.iter().step_by(step) {
        let t = (v / limit).clamp(-1.0, 1.0) * 0.5 + 0.5;
        a[((t * 255.0) as usize).min(255)] += 1;
    }
    [a.clone(), a]
}

/// |FFT before| minus |FFT after|. Both must have the same grid.
pub fn difference(before: &FftImage, after: &FftImage) -> Option<FftImage> {
    if before.n != after.n || before.df != after.df {
        return None;
    }
    let t = Instant::now();
    let n = before.n;
    let mut out = vec![0f32; n * n];
    out.par_iter_mut().zip(before.mag.par_iter().zip(after.mag.par_iter())).for_each(|(o, (a, b))| *o = a - b);
    Some(finish(Arc::new(out), n, before.df, before.nm_per_px, before.bin, before.dc_radius, before.area, before.whole, true, t))
}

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

impl Polar {
    /// log(r_max / r_min).
    pub fn span(&self) -> f64 {
        (self.r_max / self.r_min).ln()
    }

    /// The row holding this frequency (cycles per pixel).
    fn row_of(&self, r: f64) -> f64 {
        (self.r_max / r).ln() / self.span() * POLAR_RADII as f64
    }

    /// The mean magnitude at each angle, over the FFT pixels with |g| in this band (cycles per
    /// pixel; `None` is the whole range). An angle with no pixels in the band gives `None`.
    pub fn angle_profile(&self, band: Option<(f64, f64)>) -> Vec<Option<f64>> {
        let (r0, r1) = band.unwrap_or((self.r_min, self.r_max));
        let rows = self.row_of(r1.min(self.r_max)).floor().max(0.0) as usize..(self.row_of(r0.max(self.r_min)).ceil() as usize).clamp(1, POLAR_RADII);
        // Row by row, as the sums are stored (column by column took 3 times as long): the same
        // sums, in the same order for each angle.
        let (mut s, mut n) = (vec![0f64; POLAR_ANGLES], vec![0u64; POLAR_ANGLES]);
        for j in rows {
            let row = j * POLAR_ANGLES..(j + 1) * POLAR_ANGLES;
            for ((s, n), (v, c)) in s.iter_mut().zip(n.iter_mut()).zip(self.sum[row.clone()].iter().zip(&self.count[row])) {
                *s += v;
                *n += *c as u64;
            }
        }
        s.into_iter().zip(n).map(|(s, n)| (n > 0).then(|| s / n as f64)).collect()
    }

    /// The mean magnitude in each row, over the FFT pixels with an angle in this band (degrees;
    /// `None` is the whole range). A row with no pixels gives `None`. Row 0 is the highest |g|.
    pub fn radial_profile(&self, band: Option<(f64, f64)>) -> Vec<Option<f64>> {
        let (a0, a1) = band.unwrap_or((0.0, 180.0));
        let k = POLAR_ANGLES as f64 / 180.0;
        let cols = (a0 * k).floor().max(0.0) as usize..((a1 * k).ceil() as usize).clamp(1, POLAR_ANGLES);
        (0..POLAR_RADII)
            .map(|j| {
                let (mut s, mut n) = (0f64, 0u64);
                for a in cols.clone() {
                    s += self.sum[j * POLAR_ANGLES + a];
                    n += self.count[j * POLAR_ANGLES + a] as u64;
                }
                (n > 0).then(|| s / n as f64)
            })
            .collect()
    }

    /// The frequency at the middle of a row, in cycles per pixel.
    pub fn r_of_row(&self, j: f64) -> f64 {
        self.r_max * (-(j + 0.5) / POLAR_RADII as f64 * self.span()).exp()
    }

    /// The angle at the middle of a column, in degrees.
    pub fn angle_of_column(a: usize) -> f64 {
        (a as f64 + 0.5) * 180.0 / POLAR_ANGLES as f64
    }
}

/// Make the log-polar form of an FFT, from its picture.
fn make_polar(im: &FftImage) -> Option<Polar> {
    let t = Instant::now();
    let m = im.picture.meta.w;
    let d: &[f32] = &im.picture.data;
    let df = im.df;
    let at = |j: usize| ((j as f64 + 0.5) * im.reduce as f64 - 0.5 - (im.n / 2) as f64) * df;
    let freq: Vec<f64> = (0..m).map(at).collect();
    let r_min = (im.dc_radius * df).max(df);
    let r_max = im.nyquist() * std::f64::consts::SQRT_2;
    if r_max <= r_min * 1.01 {
        return None;
    }
    let log_min = r_min.ln();
    let scale = POLAR_RADII as f64 / (r_max.ln() - log_min);
    let to_a = POLAR_ANGLES as f64 / std::f64::consts::PI;
    let cells = POLAR_ANGLES * POLAR_RADII;
    let signed = im.signed;
    // Which cell each pixel falls in, worked out in parallel, then added up in one pass.
    const NOWHERE: u32 = u32::MAX;
    let mut cell = vec![NOWHERE; m * m];
    cell.par_chunks_mut(m).enumerate().for_each(|(y, row)| {
        let fy = freq[y];
        // The half-plane from 0 up to 180 degrees: each spot once, never its mirror too.
        if fy > 0.0 {
            return;
        }
        for (x, o) in row.iter_mut().enumerate() {
            let fx = freq[x];
            if fy == 0.0 && fx <= 0.0 {
                continue;
            }
            let r2 = fx * fx + fy * fy;
            if r2 < r_min * r_min {
                continue;
            }
            let rb = ((0.5 * r2.ln() - log_min) * scale) as usize;
            if rb >= POLAR_RADII {
                continue;
            }
            let a = (((-fy).atan2(fx) * to_a) as usize).min(POLAR_ANGLES - 1);
            *o = ((POLAR_RADII - 1 - rb) * POLAR_ANGLES + a) as u32;
        }
    });
    let (mut sum, mut sq, mut count) = (vec![0f64; cells], vec![0f64; cells], vec![0u32; cells]);
    for (c, v) in cell.iter().zip(d) {
        if *c != NOWHERE {
            let (i, v) = (*c as usize, *v as f64);
            sum[i] += v;
            sq[i] += v * v;
            count[i] += 1;
        }
    }
    drop(cell);
    // The picture: RMS in a cell keeps a small spot visible, and a signed picture takes the mean.
    // Near the centre a cell can be smaller than an FFT pixel, so it reads the FFT directly.
    let sample = |fx: f64, fy: f64| -> Option<f32> {
        let u = ((fx / df + 0.5 + (im.n / 2) as f64) / im.reduce as f64 - 0.5, (fy / df + 0.5 + (im.n / 2) as f64) / im.reduce as f64 - 0.5);
        if u.0 < 0.0 || u.1 < 0.0 || u.0 >= (m - 1) as f64 || u.1 >= (m - 1) as f64 {
            return None;
        }
        let (x, y) = (u.0 as usize, u.1 as usize);
        let (tx, ty) = ((u.0 - x as f64) as f32, (u.1 - y as f64) as f32);
        let row = |j: usize| d[j * m + x] * (1.0 - tx) + d[j * m + x + 1] * tx;
        Some(row(y) * (1.0 - ty) + row(y + 1) * ty)
    };
    let span = r_max.ln() - log_min;
    let mut pic = vec![f32::NAN; cells];
    pic.par_chunks_mut(POLAR_ANGLES).enumerate().for_each(|(j, row)| {
        let r = r_max * (-(j as f64 + 0.5) / POLAR_RADII as f64 * span).exp();
        for (a, o) in row.iter_mut().enumerate() {
            let i = j * POLAR_ANGLES + a;
            *o = if count[i] > 0 {
                let n = count[i] as f64;
                (if signed { sum[i] / n } else { (sq[i] / n).sqrt() }) as f32
            } else {
                let th = Polar::angle_of_column(a).to_radians();
                sample(r * th.cos(), -r * th.sin()).unwrap_or(f32::NAN)
            };
        }
    });
    let floor = pic.iter().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min);
    let floor = if floor.is_finite() { floor } else { 0.0 };
    let fill = if signed { 0.0 } else { floor };
    pic.iter_mut().filter(|v| !v.is_finite()).for_each(|v| *v = fill);
    let levels = polar_levels(&pic, signed);
    let picture = polar_loaded(pic);
    Some(Polar { r_min, r_max, sum, count, picture, levels, signed, ms: t.elapsed().as_secs_f64() * 1e3 })
}

fn polar_levels(d: &[f32], signed: bool) -> Levels {
    if signed {
        let limit = d.par_iter().fold(|| 0f32, |a, v| a.max(v.abs())).reduce(|| 0.0, f32::max);
        let limit = if limit > 0.0 { limit } else { 1.0 };
        return Levels { min: -limit, max: limit, log_min: -limit, log_max: limit, limit };
    }
    let (min, max) = d.par_iter().fold(|| (f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v))).reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    let (min, max) = if max > min { (min, max) } else { (0.0, 1.0) };
    let mut s: Vec<f32> = d.iter().step_by(7).copied().filter(|v| *v > 0.0).collect();
    let log_max = max.max(1e-30).log10();
    let log_min = if s.is_empty() {
        log_max - 1.0
    } else {
        let mid = s.len() / 2;
        s.select_nth_unstable_by(mid, f32::total_cmp).1.log10()
    };
    let log_min = if log_min < log_max { log_min } else { log_max - 1.0 };
    Levels { min, max, log_min, log_max, limit: max.abs().max(min.abs()).max(1e-30) }
}

fn polar_loaded(data: Vec<f32>) -> Arc<Loaded> {
    let key = 3u64 << 62 | NEXT_PICTURE.fetch_add(1, Ordering::Relaxed);
    Arc::new(Loaded {
        key,
        channel: 0,
        path: PathBuf::new(),
        meta: ThumbMeta { w: POLAR_ANGLES, h: POLAR_RADII, frames: 1, dtype: "FFT log-polar".into(), ..Default::default() },
        data: Arc::new(data),
        nframes: 1,
        small: Vec::new(),
        small_wh: (0, 0),
        complete: true,
        shown_now: false,
        sorted: Vec::new(),
        hist: Vec::new(),
        hist_range: (0.0, 1.0),
        read_ms: 0.0,
        stats_ms: 0.0,
        version: 0,
    })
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

impl FftWorker {
    pub fn new(threads: Option<usize>, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let cores = threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads((cores / 2).clamp(1, 8))
            .thread_name(|i| format!("fft{i}"))
            .start_handler(|_| crate::background_priority(1))
            .build()
            .expect("thread pool");
        let sh = Arc::new(WorkerShared { m: Mutex::new(WorkerState::default()), cv: Condvar::new(), pool, wake });
        let s2 = sh.clone();
        std::thread::Builder::new().name("fft".into()).spawn(move || worker(s2)).expect("fft thread");
        FftWorker { sh }
    }

    /// These jobs are what is wanted now, most important first. Anything else is dropped, and a
    /// job already running carries on if it is still in the list.
    pub fn want(&self, jobs: Vec<Job>) {
        self.ask(jobs, false);
    }

    /// As [`FftWorker::want`], but a job already running is allowed to finish even if it is no
    /// longer wanted. While something is being dragged, a new request every frame would otherwise
    /// cancel each FFT before it was done, and none would ever appear.
    pub fn want_live(&self, jobs: Vec<Job>) {
        self.ask(jobs, true);
    }

    fn ask(&self, jobs: Vec<Job>, finish_running: bool) {
        let mut st = self.sh.m.lock().unwrap();
        if let Some((k, stop)) = &st.running {
            if !finish_running && !jobs.iter().any(|j| j.key == *k) {
                stop.store(true, Ordering::Relaxed);
            }
        }
        // A job told to stop will throw its result away, so asking for it again has to queue it.
        let running = st.running.as_ref().filter(|r| !r.1.load(Ordering::Relaxed)).map(|r| r.0);
        st.queue = jobs.into_iter().filter(|j| Some(j.key) != running && !st.crashed.contains(&j.key)).collect();
        drop(st);
        self.sh.cv.notify_all();
    }

    /// Look for the spot nearest a click. The answer comes from [`FftWorker::take_spots`].
    pub fn find_spot(&self, id: u64, image: Arc<FftImage>, click: [f64; 2], reach: f64) {
        self.sh.m.lock().unwrap().spot_jobs.push(SpotJob { id, image, click, reach });
        self.sh.cv.notify_all();
    }

    /// These FFTs are wanted in log-polar form. Any others still waiting are dropped.
    pub fn want_polar(&self, images: Vec<Arc<FftImage>>) {
        let mut st = self.sh.m.lock().unwrap();
        st.polar_jobs = images.into_iter().filter(|m| m.polar.get().is_none()).collect();
        drop(st);
        self.sh.cv.notify_all();
    }

    /// Answers to clicks since the last call.
    pub fn take_spots(&self) -> Vec<(u64, Option<[f64; 2]>)> {
        std::mem::take(&mut self.sh.m.lock().unwrap().spots)
    }

    /// Finished FFTs since the last call.
    pub fn take(&self) -> Vec<(u64, Arc<FftImage>)> {
        std::mem::take(&mut self.sh.m.lock().unwrap().done)
    }

    /// Something is queued or running.
    pub fn busy(&self) -> bool {
        let st = self.sh.m.lock().unwrap();
        st.running.is_some() || !st.queue.is_empty() || !st.done.is_empty() || !st.spot_jobs.is_empty() || !st.spots.is_empty() || !st.polar_jobs.is_empty() || st.polar_busy
    }
}

impl Drop for FftWorker {
    fn drop(&mut self) {
        let mut st = self.sh.m.lock().unwrap();
        st.quit = true;
        if let Some((_, stop)) = &st.running {
            stop.store(true, Ordering::Relaxed);
        }
        drop(st);
        self.sh.cv.notify_all();
    }
}

fn worker(sh: Arc<WorkerShared>) {
    crate::background_priority(1);
    loop {
        let (job, stop) = {
            let mut st = sh.m.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if !st.spot_jobs.is_empty() {
                    let j = st.spot_jobs.remove(0);
                    drop(st);
                    let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sh.pool.install(|| find_spot(&j.image, j.click, j.reach)))).unwrap_or(None);
                    sh.m.lock().unwrap().spots.push((j.id, found));
                    (sh.wake)();
                    st = sh.m.lock().unwrap();
                    continue;
                }
                if !st.polar_jobs.is_empty() {
                    let image = st.polar_jobs.remove(0);
                    st.polar_busy = true;
                    drop(st);
                    sh.pool.install(|| {
                        image.polar.get_or_init(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make_polar(&image))).unwrap_or(None).map(Arc::new));
                    });
                    sh.m.lock().unwrap().polar_busy = false;
                    (sh.wake)();
                    st = sh.m.lock().unwrap();
                    continue;
                }
                if !st.queue.is_empty() {
                    let job = st.queue.remove(0);
                    let stop = Arc::new(AtomicBool::new(false));
                    st.running = Some((job.key, stop.clone()));
                    break (job, stop);
                }
                st = sh.cv.wait(st).unwrap();
            }
        };
        let flag = Stop::flag(stop);
        // This is a plain thread, so waiting here for the pool is safe.
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sh.pool.install(|| match &job.work {
                Work::Transform(r) => compute(r, &flag).ok(),
                Work::Difference(a, b) => difference(a, b),
                #[cfg(test)]
                Work::Held(r, b) => {
                    b.wait();
                    compute(r, &flag).ok()
                }
            })
        }));
        let mut st = sh.m.lock().unwrap();
        st.running = None;
        let made = made.unwrap_or_else(|_| {
            st.crashed.insert(job.key);
            None
        });
        if let Some(m) = made.filter(|_| !flag.stale()) {
            st.done.push((job.key, Arc::new(m)));
        }
        drop(st);
        (sh.wake)();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absurd_calibrations_and_flat_images_stay_usable() {
        // A pixel size in metres labelled nm would bin a 100 px image 1e8 times.
        assert!(bin_factor(100, 80, Some(1e-10)) <= 100);
        assert_eq!(bin_factor(100, 80, Some(f64::MAX)), 1);
        // One value everywhere: a range f32 can tell apart, even above 2^24.
        for lo in [0.0f32, -5.0, 3.0e9, 1.0e-9] {
            let hi = crate::layers::engine::flat_top(lo);
            assert!(hi > lo && (hi - lo).is_finite(), "{lo}");
        }
        assert_eq!(crate::layers::engine::flat_top(0.0), 1.0);
        // A result of the wrong size is the filter's own error.
        assert!(crate::layers::whole(vec![0.0; 6], 3, 2).is_ok());
        assert!(crate::layers::whole(vec![0.0; 5], 3, 2).is_err());
    }

    #[test]
    fn centring_in_blocks_gives_the_same_picture_and_is_quicker() {
        // Any n: also one that isn't a multiple of the block.
        for n in [8usize, 40, 2048] {
            let nx = n / 2 + 1;
            let data: Vec<spectral::C> = (0..nx * n).map(|i| spectral::C::new((i % 97) as f32, (i % 31) as f32 - 15.0)).collect();
            let t = Instant::now();
            let blocks = centred(&data, n);
            let fast = t.elapsed();
            // One value at a time, straight from the definition.
            let t = Instant::now();
            let half = (n / 2) as isize;
            let mut plain = vec![0f32; n * n];
            for py in 0..n {
                for px in 0..n {
                    let (fx, fy) = (px as isize - half, py as isize - half);
                    let (kx, ky) = if fx < 0 { (-fx, -fy) } else { (fx, fy) };
                    plain[py * n + px] = data[kx as usize * n + ky.rem_euclid(n as isize) as usize].norm();
                }
            }
            let slow = t.elapsed();
            assert_eq!(blocks, plain, "n = {n}");
            if n == 2048 {
                println!("centring 2048²: {:.1} ms in blocks, {:.1} ms one at a time", fast.as_secs_f64() * 1e3, slow.as_secs_f64() * 1e3);
            }
        }
    }

    fn wave(w: usize, h: usize, f: [f64; 2], phase: f64) -> Vec<f32> {
        let tau = std::f64::consts::TAU;
        (0..h).flat_map(|y| (0..w).map(move |x| (10.0 + (tau * (f[0] * (x as f64 + 0.5) + f[1] * (y as f64 + 0.5)) + phase).cos()) as f32)).collect()
    }

    fn pixels(data: Vec<f32>, w: usize, h: usize) -> Pixels {
        Pixels { data: Arc::new(data), offset: 0, w, h, step: 1, nm_per_px: None }
    }

    /// The strongest pixel of the FFT outside its central disc, as a frequency.
    fn peak(m: &FftImage) -> [f64; 2] {
        let n = m.n;
        let c = (n / 2) as f64;
        let mut best = (0f32, 0, 0);
        for y in 0..n {
            for x in 0..n {
                if outside(x, y, c, m.dc_radius * m.dc_radius) && m.mag[y * n + x] > best.0 {
                    best = (m.mag[y * n + x], x, y);
                }
            }
        }
        [(best.1 as f64 - c) * m.df, (best.2 as f64 - c) * m.df]
    }

    #[test]
    fn ffts_open_on_the_same_frequency_range_at_any_magnification() {
        // Nyquist is half a cycle per pixel: 25/nm at 0.02 nm/px, 10/nm at 0.05, 5/nm at 0.1.
        assert_eq!(open_span(Some(0.02), 0.5), OPEN_PER_NM);
        assert_eq!(open_span(Some(0.01), 0.5), OPEN_PER_NM);
        // An image that doesn't reach that far opens on its whole FFT.
        assert!((open_span(Some(0.1), 0.5) - 5.0).abs() < 1e-12);
        // Uncalibrated: a fraction of the FFT, in 1/px.
        assert!((open_span(None, 0.5) - OPEN_FRACTION).abs() < 1e-12);
        assert!((open_span(Some(0.0), 0.5) - OPEN_FRACTION).abs() < 1e-12);
    }

    #[test]
    fn a_crash_in_an_fft_does_not_stop_the_worker() {
        let w = FftWorker::new(Some(2), Box::new(|| {}));
        // Claims more pixels than it holds, so the transform panics.
        let bad = Request { pixels: pixels(vec![1.0; 16], 64, 64), area: None, window: Window::Hann, padding: Padding::Double, round: false };
        w.want(vec![Job { key: 1, work: Work::Transform(Box::new(bad)) }]);
        let t = std::time::Instant::now();
        while w.busy() {
            assert!(t.elapsed().as_secs() < 15, "the worker is stuck");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(w.take().is_empty());
        let good = Request { pixels: pixels(wave(64, 64, [0.125, 0.0], 0.0), 64, 64), area: None, window: Window::Hann, padding: Padding::Double, round: false };
        w.want(vec![Job { key: 2, work: Work::Transform(Box::new(good)) }]);
        let t = std::time::Instant::now();
        let got = loop {
            let d = w.take();
            if !d.is_empty() {
                break d;
            }
            assert!(t.elapsed().as_secs() < 15, "the worker stopped after the crash");
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        assert_eq!(got[0].0, 2);
        // The job that crashed isn't tried again.
        let bad = Request { pixels: pixels(vec![1.0; 16], 64, 64), area: None, window: Window::Hann, padding: Padding::Double, round: false };
        w.want(vec![Job { key: 1, work: Work::Transform(Box::new(bad)) }]);
        assert!(!w.busy());
    }

    #[test]
    fn large_images_are_binned_as_in_the_python_app() {
        assert_eq!(bin_factor(1024, 1024, None), 1);
        assert_eq!(bin_factor(2048, 2048, None), 1);
        assert_eq!(bin_factor(4096, 4096, None), 2);
        assert_eq!(bin_factor(5000, 1000, None), 3);
        // A very fine pixel is binned down to the frequency cap of about 30 pm.
        assert_eq!(bin_factor(1024, 1024, Some(0.005)), 3);
        assert_eq!(Grid::new(4096, 4096, None, Padding::Double), Grid { bin: 2, n: 4096 });
        assert_eq!(Grid::new(1024, 1024, None, Padding::Double).n, 2048);
        assert_eq!(Grid::new(1024, 1024, None, Padding::Quadruple).n, 4096);
        // Four times the padding would be over the cap.
        assert!(Grid::new(2048, 2048, None, Padding::Quadruple).n <= MAX_PAD);
    }

    #[test]
    fn a_wave_appears_at_its_frequency_on_a_non_square_image() {
        let f = [0.125, -0.0625];
        for padding in Padding::ALL {
            let r = Request { pixels: pixels(wave(320, 200, f, 0.7), 320, 200), area: None, window: Window::Hann, padding, round: false };
            let m = compute(&r, &Stop::never()).unwrap();
            let q = peak(&m);
            // Either of the mirror pair.
            let err = (q[0] - f[0]).hypot(q[1] - f[1]).min((q[0] + f[0]).hypot(q[1] + f[1]));
            assert!(err <= 1.5 * m.df, "{padding:?}: found {q:?}");
        }
    }

    #[test]
    fn positions_and_frequencies_are_inverse() {
        let r = Request { pixels: pixels(wave(4096, 4096, [0.1, 0.05], 0.0), 4096, 4096), area: None, window: Window::Hann, padding: Padding::Double, round: false };
        let m = compute(&r, &Stop::never()).unwrap();
        assert_eq!((m.n, m.reduce), (4096, 2));
        let q = m.freq_at(m.pos_of([0.123, -0.2]));
        assert!((q[0] - 0.123).abs() < 1e-12 && (q[1] + 0.2).abs() < 1e-12);
        // Zero frequency is at the middle of FFT pixel n / 2.
        let centre = m.pos_of([0.0, 0.0]);
        assert!((centre[0] * 2.0 - (2048.0 + 0.5)).abs() < 1e-9);
    }

    #[test]
    fn the_central_peak_does_not_set_the_limits() {
        let m = 256;
        let mut d = vec![1f32; m * m];
        let c = m / 2;
        // A huge centre, a spot, and a floor.
        d[c * m + c] = 1e6;
        d[c * m + c + 1] = 1e5;
        d[40 * m + 60] = 50.0;
        d[3] = 0.25;
        let l = levels(&d, m, c as f64, 3.0);
        assert_eq!(l.min, 0.25);
        assert_eq!(l.max, 50.0, "white is the spot, not the centre");
        assert!(l.log_max > l.log_min);
    }

    #[test]
    fn the_central_disc_grows_with_padding_and_covers_the_peak() {
        // A plain bright image: everything in the FFT is the central peak and its window.
        let data = vec![5f32; 128 * 128];
        for padding in Padding::ALL {
            let r = Request { pixels: pixels(data.clone(), 128, 128), area: None, window: Window::Hann, padding, round: false };
            let m = compute(&r, &Stop::never()).unwrap();
            let top = m.mag.iter().cloned().fold(0f32, f32::max);
            assert!(m.levels.max < top * 0.02, "{padding:?}: white {} against a peak of {top}", m.levels.max);
        }
    }

    #[test]
    fn a_region_and_the_whole_image_share_their_bins() {
        let (w, h) = (800, 600);
        let f = [0.1, 0.05];
        let d = wave(w, h, f, 0.3);
        let whole = compute(&Request { pixels: pixels(d.clone(), w, h), area: None, window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap();
        let area = Area { x0: 123, y0: 77, w: 256, h: 256 };
        let part = compute(&Request { pixels: pixels(d, w, h), area: Some(area), window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap();
        assert_eq!((whole.n, whole.df), (part.n, part.df));
        let (a, b) = (peak(&whole), peak(&part));
        let same = (a[0] - b[0]).hypot(a[1] - b[1]).min((a[0] + b[0]).hypot(a[1] + b[1]));
        assert!(same <= 2.0 * whole.df, "whole {a:?}, region {b:?}");
    }

    #[test]
    fn the_signed_difference_shows_a_removed_spot() {
        let (w, h) = (256, 256);
        let (f1, f2) = ([0.125, 0.0], [0.0, 0.25]);
        let tau = std::f64::consts::TAU;
        let both: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (10.0 + (tau * f1[0] * x as f64).cos() + (tau * f2[1] * y as f64).cos()) as f32)).collect();
        let one: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |_| (10.0 + (tau * f2[1] * y as f64).cos()) as f32)).collect();
        let make = |d: Vec<f32>| compute(&Request { pixels: pixels(d, w, h), area: None, window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap();
        let (before, after) = (make(both), make(one));
        let d = difference(&before, &after).unwrap();
        assert!(d.signed);
        let at = |q: [f64; 2]| {
            let n = d.n as isize;
            let x = (q[0] / d.df).round() as isize + n / 2;
            let y = (q[1] / d.df).round() as isize + n / 2;
            d.mag[(y * n + x) as usize]
        };
        // The removed spot is strongly positive; the one left alone has gone to about zero.
        assert!(at(f1) > 0.5 * before.levels.max, "removed spot {}", at(f1));
        assert!(at(f2).abs() < 0.01 * at(f1), "kept spot {}", at(f2));
        assert_eq!(d.levels.min, -d.levels.max, "the limits are symmetric");
        assert!(d.levels.limit > 0.0);
    }

    #[test]
    fn signed_limits_are_symmetric_and_ignore_the_centre() {
        let m = 128;
        let mut d = vec![0f32; m * m];
        d[64 * m + 64] = 1e6;
        d[10 * m + 10] = -7.0;
        d[20 * m + 90] = 3.0;
        let l = signed_levels(&d, m, 64.0, 3.0);
        assert_eq!(l.limit, 7.0);
        assert_eq!((l.min, l.max), (-7.0, 7.0));
    }

    /// Asks for an FFT of `d` and finds the spot near `f`.
    #[test]
    fn a_round_area_uses_only_its_disc() {
        // A wave everywhere, and a bright block in one corner of the area: the square sees the
        // block, the disc doesn't.
        let (w, h) = (256, 256);
        let mut d = wave(w, h, [0.125, 0.0], 0.0);
        // 12 px from the corner is outside the disc, whose radius is 63.5 px.
        for y in 0..12 {
            for x in 0..12 {
                d[y * w + x] += 50.0;
            }
        }
        let area = Some(Area { x0: 0, y0: 0, w: 128, h: 128 });
        let run = |round: bool, d: &[f32]| compute(&Request { pixels: pixels(d.to_vec(), w, h), area, window: Window::Off, padding: Padding::None, round }, &Stop::never()).unwrap();
        let plain = wave(w, h, [0.125, 0.0], 0.0);
        let diff = |a: &FftImage, b: &FftImage| a.mag.iter().zip(b.mag.iter()).map(|(x, y)| (x - y).abs() as f64).sum::<f64>();
        assert!(diff(&run(true, &d), &run(true, &plain)) < 1e-3 * diff(&run(false, &d), &run(false, &plain)), "the corner block is outside the disc");
        assert!(run(true, &d).mag.iter().copied().fold(0.0f32, f32::max) > 0.0);
    }

    fn spot(d: Vec<f32>, w: usize, h: usize, f: [f64; 2], padding: Padding, area: Option<Area>) -> (FftImage, [f64; 2]) {
        let m = compute(&Request { pixels: pixels(d, w, h), area, window: Window::Hann, padding, round: false }, &Stop::never()).unwrap();
        let reach = 6.0 * m.n as f64 / w.max(h) as f64 + 3.0;
        let q = find_spot(&m, f, reach).expect("a spot");
        (m, q)
    }

    /// Every line of a ruler at `c` must lie on a maximum of the wave `f`, phase `phase`.
    fn assert_on_maxima(frame: &[f32], w: usize, h: usize, c: [f64; 2], found: [f64; 2], f: [f64; 2], phase: f64) {
        let r = fringes_at(frame, w, h, c, found).expect("fringes");
        let size = found[0].hypot(found[1]);
        let u = [found[0] / size, found[1] / size];
        let tau = std::f64::consts::TAU;
        for t in line_offsets(r.phase, 1.0 / size, 9) {
            let q = [c[0] + u[0] * t, c[1] + u[1] * t];
            let v = (tau * (f[0] * q[0] + f[1] * q[1]) + phase).cos();
            assert!(v > 0.97, "line at {q:?} has cos {v}");
        }
    }

    #[test]
    fn a_ruler_lies_on_the_maxima_of_a_wave() {
        let tau = std::f64::consts::TAU;
        let cases: [(usize, usize, f64, f64, f64, Padding); 4] = [
            (512, 512, 1.0 / 9.3, 20f64.to_radians(), 0.0, Padding::None),
            (640, 400, 1.0 / 7.7, 75f64.to_radians(), 1.1, Padding::Double),
            (400, 640, 1.0 / 11.2, 130f64.to_radians(), -2.0, Padding::Quadruple),
            // Over the 2048 px limit, so it is binned.
            (2400, 1300, 1.0 / 13.4, 40f64.to_radians(), 0.6, Padding::Double),
        ];
        for (w, h, size, a, phase, padding) in cases {
            // The angle is anticlockwise on screen, where y points down.
            let f = [size * a.cos(), -size * a.sin()];
            let d: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (5.0 + (tau * (f[0] * (x as f64 + 0.5) + f[1] * (y as f64 + 0.5)) + phase).cos()) as f32)).collect();
            let (_, q) = spot(d.clone(), w, h, f, padding, None);
            let (mirror_a, mirror_b) = ((q[0] - f[0]).hypot(q[1] - f[1]), (q[0] + f[0]).hypot(q[1] + f[1]));
            assert!(mirror_a.min(mirror_b) < size * 0.01, "found {q:?} for {f:?}");
            assert!((angle_deg(q) - a.to_degrees()).abs() < 0.6, "angle {} for {}", angle_deg(q), a.to_degrees());
            for c in [[w as f64 * 0.5, h as f64 * 0.5], [w as f64 * 0.3, h as f64 * 0.7], [w as f64 * 0.77, h as f64 * 0.21]] {
                assert_on_maxima(&d, w, h, c, q, f, phase);
            }
        }
    }

    #[test]
    fn a_ruler_follows_a_wave_whose_phase_changes_across_the_image() {
        // The right half of the lattice is shifted, as with a drifting or distorted lattice.
        let (w, h) = (800, 400);
        let tau = std::f64::consts::TAU;
        let f = [0.1, 0.04];
        let (left, right) = (0.2, 2.4);
        let d: Vec<f32> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let phase = if x < w / 2 { left } else { right };
                    (3.0 + (tau * (f[0] * (x as f64 + 0.5) + f[1] * (y as f64 + 0.5)) + phase).cos()) as f32
                })
            })
            .collect();
        let (_, q) = spot(d.clone(), w, h, f, Padding::Double, None);
        assert_on_maxima(&d, w, h, [200.0, 200.0], q, f, left);
        assert_on_maxima(&d, w, h, [600.0, 200.0], q, f, right);
    }

    #[test]
    fn a_ruler_works_from_a_region_fft() {
        let (w, h) = (900, 700);
        let tau = std::f64::consts::TAU;
        let f = [0.09, -0.06];
        let d: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (2.0 + (tau * (f[0] * (x as f64 + 0.5) + f[1] * (y as f64 + 0.5)) + 0.9).cos()) as f32)).collect();
        let (m, q) = spot(d.clone(), w, h, f, Padding::Double, Some(Area { x0: 200, y0: 150, w: 256, h: 256 }));
        assert!(!m.whole);
        assert_on_maxima(&d, w, h, [640.0, 500.0], q, f, 0.9);
    }

    #[test]
    fn noise_alone_marks_nothing() {
        let (w, h) = (256, 256);
        let mut x = 7u32;
        let d: Vec<f32> = (0..w * h)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 8) as f32 / (1u32 << 24) as f32
            })
            .collect();
        let m = compute(&Request { pixels: pixels(d, w, h), area: None, window: Window::Hann, padding: Padding::Double, round: false }, &Stop::never()).unwrap();
        let mut marked = 0;
        for k in 1..30 {
            let c = [0.013 * k as f64, -0.009 * k as f64];
            if find_spot(&m, c, 4.0).is_some() {
                marked += 1;
            }
        }
        assert!(marked <= 1, "{marked} false spots");
    }

    #[test]
    fn angles_read_from_the_horizontal_and_fold_to_a_half_turn() {
        assert!((angle_deg([1.0, 0.0]) - 0.0).abs() < 1e-9);
        assert!((angle_deg([0.0, -1.0]) - 90.0).abs() < 1e-9);
        assert!((angle_deg([1.0, -1.0]) - 45.0).abs() < 1e-9);
        assert!((angle_deg([-1.0, 1.0]) - 45.0).abs() < 1e-9, "a mirror spot is the same direction");
        assert!((angle_between([1.0, 0.0], [0.0, 1.0]) - 90.0).abs() < 1e-9);
        assert!((angle_between([1.0, -0.02], [1.0, 0.02]) - 2.0 * 0.02f64.atan().to_degrees()).abs() < 1e-9);
    }

    /// Two waves, as (spacing in px, angle in degrees).
    fn two_waves(w: usize, h: usize, a: (f64, f64), b: (f64, f64)) -> Vec<f32> {
        let tau = std::f64::consts::TAU;
        let f = |q: (f64, f64)| [q.1.to_radians().cos() / q.0, -q.1.to_radians().sin() / q.0];
        let (fa, fb) = (f(a), f(b));
        (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                    (10.0 + (tau * (fa[0] * px + fa[1] * py)).cos() + 0.6 * (tau * (fb[0] * px + fb[1] * py) + 1.0).cos()) as f32
                })
            })
            .collect()
    }

    fn polar_of(d: Vec<f32>, w: usize, h: usize, padding: Padding, area: Option<Area>) -> Arc<Polar> {
        let m = compute(&Request { pixels: pixels(d, w, h), area, window: Window::Hann, padding, round: false }, &Stop::never()).unwrap();
        Arc::new(make_polar(&m).expect("polar"))
    }

    /// The angle of the strongest peak of the angle profile within a band of |g|.
    fn angle_peak(p: &Polar, band: (f64, f64)) -> f64 {
        let prof = p.angle_profile(Some(band));
        let best = prof.iter().enumerate().filter_map(|(i, v)| v.map(|x| (i, x))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        Polar::angle_of_column(best.0)
    }

    /// The frequency of the strongest peak of the radial profile within a band of angle.
    fn radial_peak(p: &Polar, band: (f64, f64)) -> f64 {
        let prof = p.radial_profile(Some(band));
        let best = prof.iter().enumerate().filter_map(|(i, v)| v.map(|x| (i, x))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        p.r_of_row(best.0 as f64)
    }

    fn same_angle(a: f64, b: f64) -> f64 {
        let d = (a - b).abs();
        d.min(180.0 - d)
    }

    #[test]
    fn log_polar_finds_two_waves_at_their_angles_and_spacings() {
        for (w, h, padding, area) in [
            (512, 512, Padding::Double, None),
            (640, 400, Padding::Double, None),
            (400, 640, Padding::Quadruple, None),
            (800, 600, Padding::Double, Some(Area { x0: 100, y0: 90, w: 384, h: 384 })),
        ] {
            let (a, b) = ((9.0, 25.0), (5.5, 118.0));
            let p = polar_of(two_waves(w, h, a, b), w, h, padding, area);
            for q in [a, b] {
                let g = 1.0 / q.0;
                let found = angle_peak(&p, (g * 0.93, g * 1.07));
                assert!(same_angle(found, q.1) < 1.0, "{w}x{h}: angle {found} for {}", q.1);
                let r = radial_peak(&p, (q.1 - 3.0, q.1 + 3.0));
                assert!((r / g - 1.0).abs() < 0.03, "{w}x{h}: |g| {r} for {g}");
            }
        }
    }

    #[test]
    fn a_wave_near_zero_or_180_degrees_is_found_once() {
        for angle in [0.6, 179.4] {
            let (w, h) = (512, 512);
            let p = polar_of(two_waves(w, h, (8.0, angle), (6.0, 90.0)), w, h, Padding::Double, None);
            let g = 1.0 / 8.0;
            let band = (g * 0.93, g * 1.07);
            let found = angle_peak(&p, band);
            assert!(same_angle(found, angle) < 1.5, "angle {found} for {angle}");
            // Away from the wrap there is nothing at that frequency: no duplicate of the spot.
            let prof = p.angle_profile(Some(band));
            let top = prof.iter().flatten().cloned().fold(0f64, f64::max);
            for (i, v) in prof.iter().enumerate() {
                let at = Polar::angle_of_column(i);
                if same_angle(at, angle) > 8.0 {
                    assert!(v.unwrap_or(0.0) < 0.25 * top, "a second peak at {at} degrees");
                }
            }
        }
    }

    #[test]
    fn the_fold_counts_each_fft_pixel_once() {
        let (w, h) = (128, 128);
        let m = compute(&Request { pixels: pixels(two_waves(w, h, (9.0, 40.0), (5.0, 130.0)), w, h), area: None, window: Window::Hann, padding: Padding::None, round: false }, &Stop::never()).unwrap();
        let p = make_polar(&m).unwrap();
        let total: u64 = p.count.iter().map(|c| *c as u64).sum();
        // Every pixel of the picture beyond the central disc and on the half-plane.
        let n = m.picture.meta.w;
        let mut expected = 0u64;
        for y in 0..n {
            for x in 0..n {
                let (fx, fy) = (m.freq_at([x as f64 + 0.5, y as f64 + 0.5])[0], m.freq_at([x as f64 + 0.5, y as f64 + 0.5])[1]);
                let r = fx.hypot(fy);
                let half = fy < 0.0 || (fy == 0.0 && fx > 0.0);
                if half && r >= p.r_min && r < p.r_max {
                    expected += 1;
                }
            }
        }
        assert_eq!(total, expected);
    }

    #[test]
    fn log_spacing_does_not_change_the_relative_heights_of_two_peaks() {
        // Two equal waves at different |g|, both inside one band. Each FFT pixel counts once, so
        // the area under each peak of the angle profile is the same, although the log scale gives
        // the higher frequency far fewer rows per FFT pixel.
        let (w, h) = (1024, 1024);
        let tau = std::f64::consts::TAU;
        let f = |d: f64, a: f64| [a.to_radians().cos() / d, -a.to_radians().sin() / d];
        let (fa, fb) = (f(12.0, 30.0), f(4.5, 120.0));
        let data: Vec<f32> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                    (10.0 + (tau * (fa[0] * px + fa[1] * py)).cos() + (tau * (fb[0] * px + fb[1] * py)).cos()) as f32
                })
            })
            .collect();
        let p = polar_of(data, w, h, Padding::Double, None);
        let prof: Vec<f64> = p.angle_profile(Some((1.0 / 12.0 * 0.9, 1.0 / 4.5 * 1.1))).into_iter().map(|v| v.unwrap_or(0.0)).collect();
        let mut sorted = prof.clone();
        sorted.sort_by(f64::total_cmp);
        let base = sorted[sorted.len() / 2];
        let area = |a: f64| -> f64 {
            let i = (a / 180.0 * POLAR_ANGLES as f64) as isize;
            (i - 24..=i + 24).map(|k| prof[k.rem_euclid(POLAR_ANGLES as isize) as usize] - base).sum()
        };
        let ratio = area(30.0) / area(120.0);
        assert!((ratio - 1.0).abs() < 0.2, "areas differ by a factor {ratio}");
    }

    #[test]
    fn the_worker_drops_what_is_no_longer_wanted() {
        let w = FftWorker::new(Some(2), Box::new(|| {}));
        let req = |f: f64| Request { pixels: pixels(wave(128, 128, [f, 0.0], 0.0), 128, 128), area: None, window: Window::Hann, padding: Padding::None, round: false };
        w.want(vec![Job { key: 1, work: Work::Transform(Box::new(req(0.1))) }, Job { key: 2, work: Work::Transform(Box::new(req(0.2))) }]);
        w.want(vec![Job { key: 3, work: Work::Transform(Box::new(req(0.3))) }]);
        let t = Instant::now();
        let mut got = Vec::new();
        while w.busy() && t.elapsed().as_secs() < 10 {
            got.extend(w.take().into_iter().map(|x| x.0));
            std::thread::yield_now();
        }
        got.extend(w.take().into_iter().map(|x| x.0));
        assert!(got.contains(&3));
        assert!(!got.contains(&2), "the queued job was dropped");
    }

    #[test]
    fn a_very_narrow_image_is_known_to_have_no_log_polar_form() {
        let m = compute(&Request { pixels: pixels(wave(2000, 4, [0.1, 0.0], 0.0), 2000, 4), area: None, window: Window::Hann, padding: Padding::None, round: false }, &Stop::never()).unwrap();
        assert!(!m.polar_impossible(), "not tried yet");
        m.polar.get_or_init(|| make_polar(&m).map(Arc::new));
        assert!(m.polar_impossible());
        assert!(m.polar().is_none());
    }

    #[test]
    fn a_stopped_job_asked_for_again_is_worked_out() {
        let w = FftWorker::new(Some(2), Box::new(|| {}));
        let req = || Box::new(Request { pixels: pixels(wave(128, 128, [0.1, 0.0], 0.0), 128, 128), area: None, window: Window::Hann, padding: Padding::None, round: false });
        let gate = Arc::new(std::sync::Barrier::new(2));
        w.want(vec![Job { key: 7, work: Work::Held(req(), gate.clone()) }]);
        let t = Instant::now();
        while w.sh.m.lock().unwrap().running.is_none() {
            assert!(t.elapsed().as_secs() < 10, "the job never started");
            std::thread::yield_now();
        }
        // Moved away and straight back, while the job is still held and can't have ended.
        w.want(Vec::new());
        w.want(vec![Job { key: 7, work: Work::Transform(req()) }]);
        gate.wait();
        let t = Instant::now();
        let mut got = Vec::new();
        while got.is_empty() && t.elapsed().as_secs() < 5 {
            got.extend(w.take().into_iter().map(|x| x.0));
            std::thread::yield_now();
        }
        assert_eq!(got, vec![7], "the job asked for again was lost");
    }
}
