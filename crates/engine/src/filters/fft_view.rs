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
    let sp = fft::rfft2_padded(&c, bw, bh, n, stop)?;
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
fn centred(data: &[fft::C], n: usize) -> Vec<f32> {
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
        let cores = threads.unwrap_or_else(crate::lanes::cores);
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
#[path = "fft_view_tests.rs"]
mod tests;
