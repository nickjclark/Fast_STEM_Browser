//! Fitting crystal lattices to the spots of an FFT. No window code.
//!
//! Start from one or two spots and a lattice type. The fit predicts where the other reflections
//! should be, finds each one's true position in the FFT, drops those that don't stand above their
//! local background, and fits the two reciprocal basis vectors to the rest by least squares. It
//! works outward from the lowest orders, so a small error in the starting spots can't lock on to
//! the wrong spot further out.
//!
//! Several lattices can be fitted together, as in a twisted bilayer. Each FFT pixel belongs to the
//! lattice whose predicted spot is nearest. A spot that two lattices both predict, too close to
//! tell apart, is labelled as shared and is used by neither fit.
//!
//! Frequencies are in cycles per calibrated unit (nm⁻¹ for a calibrated image), with x along the
//! image's columns and y down its rows. A real image's FFT is mirror-symmetric, so each reflection
//! is listed once, as the one of (h k) and (-h -k) with h > 0, or h = 0 and k > 0.
//!
//! For a hexagonal lattice the labels are the usual ones: the reciprocal basis vectors are 60
//! degrees apart and the real-space ones 120 degrees apart, so d(1 0) = a * sqrt(3) / 2 and
//! d(1 1) = a / 2.
//!
//! The stated uncertainties come from how well the spots agree with the fitted lattice. They don't
//! include the error of the image's calibration, or distortion that varies across the image.

use rayon::prelude::*;

use crate::layers::Stop;
use crate::layers::fft_view::{Grid, Padding, Window};
use crate::layers::spectral;
use crate::measure::Scale;

/// A pair of reciprocal basis vectors.
type Basis = [[f64; 2]; 2];

/// A spot must reach this many times the local background's power, at least.
pub const MIN_SPOT_RATIO: f64 = 10.0;
/// Chance allowed per reflection of noise passing for a spot inside the search area.
const FALSE_SPOT_CHANCE: f64 = 1e-3;
/// Weights stop growing here, so that a few very strong spots can't decide the whole fit.
const MAX_WEIGHT: f64 = 400.0;
/// Fewest accepted reflections that can be called a fit.
const MIN_SPOTS: usize = 3;
/// Peak positions between FFT pixels aren't trusted to better than this many pixels.
const POSITION_FLOOR_PX: f64 = 0.02;
/// Spots of two lattices closer than this many spot half-widths pull on each other's measured
/// positions, so they count as shared.
const RESOLVE: f64 = 1.6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LatticeKind {
    /// Hexagonal or triangular.
    #[default]
    Hexagonal,
    Rectangular,
    /// Any two basis vectors.
    Oblique,
}

impl LatticeKind {
    /// The lattice looks the same after turning by this many degrees.
    pub fn symmetry_deg(self) -> f64 {
        match self {
            LatticeKind::Hexagonal => 60.0,
            _ => 180.0,
        }
    }
}

/// The FFT power of an image, centred, ready for fitting.
pub struct FftMap {
    nx: usize,
    ny: usize,
    power: Vec<f32>,
    /// Frequency from one FFT pixel to the next, in each direction.
    df: [f64; 2],
    /// Half-width of a spot, in FFT pixels, in each direction.
    lobe: [f64; 2],
    /// The same half-width in bins of the unpadded transform.
    lobe_bins: f64,
    /// Radius of the central peak, in spot half-widths.
    centre: f64,
    /// Strongest side lobe to expect, as a fraction of its spot's power.
    side_lobe: f32,
    unit: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FftOptions {
    pub window: Window,
    pub padding: Padding,
}

impl Default for FftOptions {
    fn default() -> Self {
        FftOptions { window: Window::Hann, padding: Padding::Double }
    }
}

fn window_weights(window: Window, n: usize) -> Vec<f32> {
    let tau = std::f64::consts::TAU;
    let m = n.saturating_sub(1).max(1) as f64;
    (0..n)
        .map(|i| {
            let t = tau * i as f64 / m;
            (match window {
                Window::Hann => 0.5 - 0.5 * t.cos(),
                Window::Blackman => 0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos(),
                Window::Off => 1.0,
            }) as f32
        })
        .collect()
}

fn window_lobe(window: Window) -> f64 {
    match window {
        Window::Hann => 2.0,
        Window::Blackman => 3.0,
        Window::Off => 1.0,
    }
}

/// A little above each window's first side lobe (-31 dB Hann, -58 dB Blackman, -13 dB none).
fn window_side_lobe(window: Window) -> f32 {
    match window {
        Window::Hann => 0.005,
        Window::Blackman => 0.002,
        Window::Off => 0.1,
    }
}

impl FftMap {
    /// The FFT of an image, on the same grid as the viewer's FFT: large images are binned, the
    /// image is windowed and padded into a square. NaN pixels count as the image's mean.
    pub fn from_image(data: &[f32], w: usize, h: usize, scale: &Scale, opts: FftOptions, stop: &Stop) -> Result<Self, String> {
        if w < 16 || h < 16 || data.len() != w * h {
            return Err("the image is too small, or its size does not match its data".into());
        }
        if !(scale.x.is_finite() && scale.y.is_finite() && scale.x > 0.0 && scale.y > 0.0) {
            return Err("the pixel size is not usable".into());
        }
        let nm = (scale.unit == "nm").then_some(scale.x.max(scale.y));
        let grid = Grid::new(w, h, nm, opts.padding);
        let bin = grid.bin.max(1);
        let (bw, bh) = (w / bin, h / bin);
        let n = grid.n.max(bw).max(bh);
        let (sum, count) = data
            .par_chunks(w)
            .map(|r| r.iter().filter(|v| v.is_finite()).fold((0f64, 0u64), |a, v| (a.0 + *v as f64, a.1 + 1)))
            .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        if count == 0 {
            return Err("the image has no valid pixels".into());
        }
        let mean = sum / count as f64;
        let (wx, wy) = (window_weights(opts.window, bw), window_weights(opts.window, bh));
        let mut src = vec![0f32; bw * bh];
        src.par_chunks_mut(bw).enumerate().for_each(|(y, out)| {
            for (x, o) in out.iter_mut().enumerate() {
                let mut t = 0f64;
                for j in 0..bin {
                    let row = &data[(y * bin + j) * w..(y * bin + j + 1) * w];
                    for v in &row[x * bin..(x + 1) * bin] {
                        if v.is_finite() {
                            t += *v as f64 - mean;
                        }
                    }
                }
                *o = (t / (bin * bin) as f64) as f32 * wx[x] * wy[y];
            }
        });
        let sp = spectral::rfft2_padded(&src, bw, bh, n, stop).map_err(|_| "stopped".to_string())?;
        drop(src);
        let half = (n / 2) as isize;
        let norm = 1.0 / (bw * bh) as f32;
        let mut power = vec![0f32; n * n];
        power.par_chunks_mut(n).enumerate().for_each(|(py, row)| {
            let fy = py as isize - half;
            for (px, o) in row.iter_mut().enumerate() {
                let fx = px as isize - half;
                let (kx, ky) = if fx < 0 { (-fx, -fy) } else { (fx, fy) };
                *o = (sp.data[kx as usize * n + ky.rem_euclid(n as isize) as usize] * norm).norm_sqr();
            }
        });
        let l = window_lobe(opts.window);
        Ok(FftMap {
            nx: n,
            ny: n,
            power,
            df: [1.0 / (n * bin) as f64 / scale.x, 1.0 / (n * bin) as f64 / scale.y],
            lobe: [l * n as f64 / bw as f64, l * n as f64 / bh as f64],
            lobe_bins: l,
            centre: (l + 2.5) / l,
            side_lobe: window_side_lobe(opts.window),
            unit: scale.unit.clone(),
        })
    }

    /// From a centred FFT magnitude picture, `nx` x `ny`, with zero frequency at pixel
    /// (`nx / 2`, `ny / 2`). `df` is the frequency per FFT pixel, and `lobe` the half-width of a
    /// spot in FFT pixels (for a Hann window: 2 x padded size / image size). The picture is taken
    /// to have been made with a Hann window.
    pub fn from_magnitude(mag: &[f32], nx: usize, ny: usize, df: [f64; 2], lobe: [f64; 2], unit: &str) -> Result<Self, String> {
        if nx < 16 || ny < 16 || mag.len() != nx * ny {
            return Err("the FFT is too small, or its size does not match its data".into());
        }
        if !df.iter().chain(&lobe).all(|v| v.is_finite() && *v > 0.0) {
            return Err("the FFT's scale is not usable".into());
        }
        let power = mag.par_iter().map(|v| if v.is_finite() { v * v } else { 0.0 }).collect();
        Ok(FftMap { nx, ny, power, df, lobe, lobe_bins: 2.0, centre: 2.25, side_lobe: window_side_lobe(Window::Hann), unit: unit.to_string() })
    }

    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Frequency per FFT pixel, in x and y.
    pub fn df(&self) -> [f64; 2] {
        self.df
    }

    /// The highest frequency in the FFT along each axis.
    pub fn nyquist(&self) -> [f64; 2] {
        [self.df[0] * (self.nx / 2) as f64, self.df[1] * (self.ny / 2) as f64]
    }

    /// Half-width of a spot, as a frequency, in each direction.
    pub fn spot_width(&self) -> [f64; 2] {
        [self.lobe[0] * self.df[0], self.lobe[1] * self.df[1]]
    }

    /// The spot a click at frequency `at` means: the tallest peak within `rho` spot half-widths,
    /// at its centre between pixels, if it stands at least `min_ratio` times above its local
    /// background. Never the central peak.
    pub fn snap(&self, at: [f64; 2], rho: f64, min_ratio: f64) -> Option<Peak> {
        let f = self.find(self.to_px(at), rho.max(0.5), &[])?;
        if f.ratio < min_ratio {
            return None;
        }
        let freq = [f.px[0] * self.df[0], f.px[1] * self.df[1]];
        let d = 1.0 / freq[0].hypot(freq[1]);
        Some(Peak { freq, d, ratio: f.ratio, angle_deg: screen_angle(freq).rem_euclid(180.0) })
    }

    #[inline]
    fn at(&self, x: isize, y: isize) -> Option<f32> {
        let (px, py) = (x + (self.nx / 2) as isize, y + (self.ny / 2) as isize);
        (px >= 0 && py >= 0 && (px as usize) < self.nx && (py as usize) < self.ny).then(|| self.power[py as usize * self.nx + px as usize])
    }

    fn to_px(&self, q: [f64; 2]) -> [f64; 2] {
        [q[0] / self.df[0], q[1] / self.df[1]]
    }

    fn in_centre(&self, x: f64, y: f64) -> bool {
        (x / self.lobe[0]).powi(2) + (y / self.lobe[1]).powi(2) < self.centre * self.centre
    }

    fn fits(&self, p: [f64; 2]) -> bool {
        let m = 2.0;
        p[0].abs() < (self.nx / 2) as f64 - m && p[1].abs() < (self.ny / 2) as f64 - m
    }

    fn is_peak(&self, x: isize, y: isize, v: f32) -> bool {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if (dx != 0 || dy != 0) && self.at(x + dx, y + dy).is_some_and(|o| o > v) {
                    return false;
                }
            }
        }
        true
    }

    /// True if a peak is only a side lobe of a much stronger spot next to it. The window sets how
    /// strong a side lobe can be.
    fn is_side_lobe(&self, x: isize, y: isize, v: f32) -> bool {
        let [lx, ly] = self.lobe;
        let (rx, ry) = ((4.0 * lx).ceil() as isize, (4.0 * ly).ceil() as isize);
        let limit = v / self.side_lobe;
        for j in -ry..=ry {
            for i in -rx..=rx {
                if (i as f64 / lx).powi(2) + (j as f64 / ly).powi(2) > 16.0 || self.in_centre((x + i) as f64, (y + j) as f64) {
                    continue;
                }
                if self.at(x + i, y + j).is_some_and(|o| o > limit) {
                    return true;
                }
            }
        }
        false
    }

    /// Mean background power around a pixel, from the median of a ring 2.5 to 5 spot half-widths
    /// out, so that other spots in the ring don't raise it. For random noise the median of the
    /// power is ln 2 of the mean.
    fn background(&self, x: isize, y: isize) -> Option<f64> {
        let [lx, ly] = self.lobe;
        let (rx, ry) = ((5.0 * lx).ceil() as isize, (5.0 * ly).ceil() as isize);
        // Padded pixels are not independent, so there is no need to read them all.
        let (sx, sy) = (((lx / 2.0) as isize).max(1), ((ly / 2.0) as isize).max(1));
        let mut ring = Vec::with_capacity(256);
        let mut j = -ry;
        while j <= ry {
            let mut i = -rx;
            while i <= rx {
                let t = (i as f64 / lx).powi(2) + (j as f64 / ly).powi(2);
                if (6.25..=25.0).contains(&t) && !self.in_centre((x + i) as f64, (y + j) as f64) {
                    if let Some(v) = self.at(x + i, y + j) {
                        ring.push(v);
                    }
                }
                i += sx;
            }
            j += sy;
        }
        if ring.len() < 8 {
            return None;
        }
        let m = ring.len() / 2;
        let (_, med, _) = ring.select_nth_unstable_by(m, f32::total_cmp);
        Some(*med as f64 / std::f64::consts::LN_2)
    }

    /// The peak's centre between pixels: a surface fitted to the log of the power above the
    /// background, over the top of the peak.
    fn centre_of(&self, x: isize, y: isize, bg: f64) -> [f64; 2] {
        let kx = ((0.5 * self.lobe[0]).round() as isize).clamp(1, 3);
        let ky = ((0.5 * self.lobe[1]).round() as isize).clamp(1, 3);
        let top = self.at(x, y).unwrap_or(0.0) as f64;
        let floor = ((top - bg) * 1e-3).max(1e-300);
        let mx: f64 = (-kx..=kx).map(|i| (i * i) as f64).sum::<f64>() / (2 * kx + 1) as f64;
        let my: f64 = (-ky..=ky).map(|j| (j * j) as f64).sum::<f64>() / (2 * ky + 1) as f64;
        let (mut sx, mut sy, mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut nx, mut ny, mut nxy, mut nxx, mut nyy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for j in -ky..=ky {
            for i in -kx..=kx {
                let Some(v) = self.at(x + i, y + j) else { return [x as f64, y as f64] };
                let f = (v as f64 - bg).max(floor).ln();
                let (a, b) = (i as f64, j as f64);
                let (ca, cb) = (a * a - mx, b * b - my);
                sx += a * f;
                nx += a * a;
                sy += b * f;
                ny += b * b;
                sxy += a * b * f;
                nxy += a * a * b * b;
                sxx += ca * f;
                nxx += ca * ca;
                syy += cb * f;
                nyy += cb * cb;
            }
        }
        let (a, b, g, d, e) = (sx / nx, sy / ny, sxy / nxy, sxx / nxx, syy / nyy);
        let det = 4.0 * d * e - g * g;
        if d >= 0.0 || e >= 0.0 || det <= 0.0 {
            return [x as f64, y as f64];
        }
        let dx = (-2.0 * e * a + g * b) / det;
        let dy = (g * a - 2.0 * d * b) / det;
        if dx.abs() > 1.5 || dy.abs() > 1.5 {
            return [x as f64, y as f64];
        }
        [x as f64 + dx, y as f64 + dy]
    }

    /// The tallest peak within `rho` spot half-widths of `at`, in pixels nearer to `at` than to
    /// any of `others`.
    fn find(&self, at: [f64; 2], rho: f64, others: &[[f64; 2]]) -> Option<Found> {
        let [lx, ly] = self.lobe;
        let (rx, ry) = (rho * lx, rho * ly);
        let reach = (2.0 * rho + 1.0).powi(2);
        let near: Vec<[f64; 2]> = others.iter().filter(|o| ((o[0] - at[0]) / lx).powi(2) + ((o[1] - at[1]) / ly).powi(2) <= reach).copied().collect();
        let mut best: Option<(f32, isize, isize)> = None;
        for y in (at[1] - ry).ceil() as isize..=(at[1] + ry).floor() as isize {
            for x in (at[0] - rx).ceil() as isize..=(at[0] + rx).floor() as isize {
                let (fx, fy) = (x as f64, y as f64);
                let d0 = ((fx - at[0]) / lx).powi(2) + ((fy - at[1]) / ly).powi(2);
                if d0 > rho * rho || self.in_centre(fx, fy) {
                    continue;
                }
                let Some(v) = self.at(x, y) else { continue };
                if best.is_some_and(|b| v <= b.0) || !self.is_peak(x, y, v) {
                    continue;
                }
                if near.iter().any(|o| ((fx - o[0]) / lx).powi(2) + ((fy - o[1]) / ly).powi(2) < d0) {
                    continue;
                }
                best = Some((v, x, y));
            }
        }
        let (v, x, y) = best?;
        if self.is_side_lobe(x, y, v) {
            return None;
        }
        let bg = self.background(x, y)?;
        let ratio = if bg > 0.0 { (v as f64 / bg).min(1e12) } else { 1e12 };
        Some(Found { px: self.centre_of(x, y, bg), ratio })
    }

    /// How high a spot must stand above the background, for a search this wide.
    fn threshold(&self, rho: f64, min_ratio: f64) -> f64 {
        let cells = (std::f64::consts::PI * (rho * self.lobe_bins).powi(2)).max(1.0);
        min_ratio.max((cells / FALSE_SPOT_CHANCE).ln())
    }

    /// The strongest spots with a frequency between `min_freq` and `max_freq`, strongest first,
    /// one of each mirror pair. For offering starting spots.
    pub fn strongest(&self, min_freq: f64, max_freq: f64, count: usize) -> Vec<Peak> {
        let (hx, hy) = ((self.nx / 2) as isize, (self.ny / 2) as isize);
        let mut found: Vec<(f32, isize, isize)> = (0..=hy - 2)
            .into_par_iter()
            .flat_map_iter(|y| {
                let mut row = Vec::new();
                for x in (-hx + 2)..(hx - 1) {
                    if y == 0 && x <= 0 {
                        continue;
                    }
                    let f = (x as f64 * self.df[0]).hypot(y as f64 * self.df[1]);
                    if f < min_freq || f > max_freq || self.in_centre(x as f64, y as f64) {
                        continue;
                    }
                    if let Some(v) = self.at(x, y) {
                        if self.is_peak(x, y, v) {
                            row.push((v, x, y));
                        }
                    }
                }
                row
            })
            .collect();
        found.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        found.truncate(count.saturating_mul(20).max(64));
        let mut peaks: Vec<Peak> = found
            .par_iter()
            .filter_map(|&(v, x, y)| {
                let bg = self.background(x, y)?;
                let ratio = if bg > 0.0 { (v as f64 / bg).min(1e12) } else { 1e12 };
                if ratio < MIN_SPOT_RATIO || self.is_side_lobe(x, y, v) {
                    return None;
                }
                let c = self.centre_of(x, y, bg);
                let freq = [c[0] * self.df[0], c[1] * self.df[1]];
                let f = freq[0].hypot(freq[1]);
                Some(Peak { freq, d: 1.0 / f, ratio, angle_deg: screen_angle(freq).rem_euclid(180.0) })
            })
            .collect();
        peaks.sort_by(|a, b| b.ratio.total_cmp(&a.ratio));
        let mut kept: Vec<Peak> = Vec::with_capacity(count);
        for p in peaks {
            let clash = kept.iter().any(|k| {
                let u = ((p.freq[0] - k.freq[0]) / self.df[0] / self.lobe[0], (p.freq[1] - k.freq[1]) / self.df[1] / self.lobe[1]);
                u.0 * u.0 + u.1 * u.1 < 2.25
            });
            if !clash {
                kept.push(p);
                if kept.len() == count {
                    break;
                }
            }
        }
        kept
    }
}

struct Found {
    px: [f64; 2],
    ratio: f64,
}

/// A spot found in the FFT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peak {
    pub freq: [f64; 2],
    /// Spacing: 1 / frequency.
    pub d: f64,
    /// Power compared with the local background.
    pub ratio: f64,
    /// Direction on screen, anticlockwise from horizontal, 0 to 180 degrees.
    pub angle_deg: f64,
}

/// Direction of a vector on screen, anticlockwise from horizontal (y runs down the image).
fn screen_angle(v: [f64; 2]) -> f64 {
    (-v[1]).atan2(v[0]).to_degrees()
}

/// Where the fit starts.
#[derive(Clone, Debug, PartialEq)]
pub struct Seed {
    pub kind: LatticeKind,
    /// One spot (hexagonal only) or two, as frequencies.
    pub spots: Vec<[f64; 2]>,
    /// What the two spots are, if known, such as (2 -1) and (1 1). Without this they are taken
    /// as the lowest orders that fit.
    pub indices: Option<[(i32, i32); 2]>,
}

impl Seed {
    pub fn new(kind: LatticeKind, spots: Vec<[f64; 2]>) -> Self {
        Seed { kind, spots, indices: None }
    }

    /// Two spots whose reflections are known.
    pub fn indexed(kind: LatticeKind, a: ([f64; 2], (i32, i32)), b: ([f64; 2], (i32, i32))) -> Self {
        Seed { kind, spots: vec![a.0, b.0], indices: Some([a.1, b.1]) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitOptions {
    /// Hold a hexagonal lattice to perfect symmetry, or a rectangular one to a right angle.
    pub constrain: bool,
    /// Highest order tried, as the largest index.
    pub max_order: i32,
    /// How far a starting spot may be from the real one, as a fraction of the shortest basis
    /// vector.
    pub seed_tolerance: f64,
    /// A spot must reach this many times the local background's power.
    pub min_ratio: f64,
    /// Ignore reflections above this frequency.
    pub max_freq: Option<f64>,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions { constrain: false, max_order: 6, seed_tolerance: 0.06, min_ratio: MIN_SPOT_RATIO, max_freq: None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpotStatus {
    /// Found, and used in the fit.
    Used,
    /// Nothing there stands above the local background.
    NotFound,
    /// Found, but too far from where the lattice puts it.
    Outlier,
    /// Another lattice predicts a spot at the same place, so it is used by neither.
    Shared,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Reflection {
    pub h: i32,
    pub k: i32,
    /// Where the fitted lattice puts it.
    pub predicted: [f64; 2],
    /// Where it was found.
    pub measured: Option<[f64; 2]>,
    /// Spacing from the fitted lattice.
    pub d: f64,
    /// Power compared with the local background. 0 if nothing was found.
    pub strength: f64,
    /// Distance from measured to predicted, in frequency.
    pub residual: Option<f64>,
    /// The same in FFT pixels.
    pub residual_px: Option<f64>,
    pub status: SpotStatus,
    /// The other lattices, by index, that predict this spot.
    pub shared_with: Vec<usize>,
}

/// A real-space unit cell with uncertainties (one standard error).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub a: f64,
    pub b: f64,
    pub gamma_deg: f64,
    pub a_err: f64,
    pub b_err: f64,
    pub gamma_err: f64,
}

/// How far a free fit is from a perfect hexagon: the signature of scan distortion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HexDeparture {
    /// How much longer the lattice is in its longest direction than its shortest, in percent, in
    /// reciprocal space. Always positive, so compare it with `anisotropy_err`.
    pub anisotropy_percent: f64,
    pub anisotropy_err: f64,
    /// On-screen direction of the longest reciprocal axis (0 to 180 degrees). The real-space
    /// lattice is most compressed along this direction.
    pub axis_deg: f64,
    /// |g2| / |g1| of the free fit.
    pub length_ratio: f64,
    /// Angle between g1 and g2 of the free fit. 60 for a perfect hexagon.
    pub angle_deg: f64,
    /// RMS distance of the spots from a perfect hexagon, in FFT pixels.
    pub rms_px_if_perfect: f64,
    /// Side of the perfect hexagonal cell with the same area as the fitted one. A distortion that
    /// lengthens one direction and shortens another largely cancels here, so this is the value
    /// to compare with a known lattice parameter.
    pub equal_area_a: f64,
    pub equal_area_a_err: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Plenty of spots, in close agreement with the lattice.
    Good,
    /// Usable, with the reservations listed.
    Fair,
    /// Don't rely on it, for the reasons listed.
    Poor,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Quality {
    pub verdict: Verdict,
    /// Plain statements of what limits the fit.
    pub notes: Vec<String>,
    /// Reflections used.
    pub used: usize,
    /// Reflections predicted inside the FFT.
    pub predicted: usize,
    /// Reflections predicted at orders up to the highest one found.
    pub predicted_to_highest: usize,
    /// RMS distance of used spots from the lattice, in frequency.
    pub rms: f64,
    pub rms_px: f64,
    /// The same as a fraction of a spot's half-width.
    pub rms_of_spot: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LatticeFit {
    pub kind: LatticeKind,
    /// True if held to perfect symmetry.
    pub constrained: bool,
    pub g1: [f64; 2],
    pub g2: [f64; 2],
    /// Real-space basis vectors.
    pub a1: [f64; 2],
    pub a2: [f64; 2],
    pub cell: Cell,
    pub unit: String,
    /// On-screen direction of the lattice, in degrees, within its symmetry.
    pub orientation_deg: f64,
    pub orientation_err: f64,
    /// Hexagonal lattices only.
    pub departure: Option<HexDeparture>,
    pub reflections: Vec<Reflection>,
    pub quality: Quality,
    /// The basis without any symmetry held, and its covariance as (g1x, g1y, g2x, g2y). The twist
    /// between lattices is worked out from these.
    pub free_basis: [[f64; 2]; 2],
    pub free_cov: [[f64; 4]; 4],
}

/// A fit that could not be made, and what was found on the way.
#[derive(Clone, Debug, PartialEq)]
pub struct FitFailure {
    pub reason: String,
    pub accepted: usize,
    pub needed: usize,
    pub reflections: Vec<Reflection>,
}

impl std::fmt::Display for FitFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.reason)
    }
}

/// The twist between two lattices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Twist {
    /// Size of the twist: from 0 to half of `period_deg`.
    pub angle_deg: f64,
    /// From the first lattice to the second, anticlockwise on screen.
    pub signed_deg: f64,
    pub err_deg: f64,
    /// The angle is only known modulo this, from the lattices' symmetry.
    pub period_deg: f64,
    /// The worse of the two lattices' verdicts: a twist is no better than its fits.
    pub verdict: Verdict,
}

/// Several lattices fitted together.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiFit {
    pub fits: Vec<Result<LatticeFit, FitFailure>>,
    /// (first lattice, second lattice, twist) for each pair that fitted.
    pub twists: Vec<(usize, usize, Twist)>,
}

// ---------------------------------------------------------------- geometry

#[inline]
fn point(g: &Basis, h: i32, k: i32) -> [f64; 2] {
    [h as f64 * g[0][0] + k as f64 * g[1][0], h as f64 * g[0][1] + k as f64 * g[1][1]]
}

fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn len(a: [f64; 2]) -> f64 {
    a[0].hypot(a[1])
}

/// Angle between two vectors, 0 to 180 degrees.
fn between(a: [f64; 2], b: [f64; 2]) -> f64 {
    cross(a, b).abs().atan2(dot(a, b)).to_degrees()
}

/// The real-space basis of a reciprocal basis: a_i . g_j = 1 when i = j, otherwise 0.
fn real_basis(g: &Basis) -> Option<Basis> {
    let det = cross(g[0], g[1]);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    Some([[g[1][1] / det, -g[1][0] / det], [-g[0][1] / det, g[0][0] / det]])
}

fn cell_values(g: &Basis) -> [f64; 3] {
    match real_basis(g) {
        Some(a) => [len(a[0]), len(a[1]), between(a[0], a[1])],
        None => [f64::NAN; 3],
    }
}

/// Order of a reflection: the shells the fit works outward through.
pub fn order_of(kind: LatticeKind, h: i32, k: i32) -> i32 {
    match kind {
        LatticeKind::Hexagonal => h.abs().max(k.abs()).max((h + k).abs()),
        _ => h.abs().max(k.abs()),
    }
}

/// Stretch of a basis away from a perfect 60-degree hexagon: (largest / smallest stretch - 1) in
/// percent, and the on-screen direction of the largest.
fn hex_stretch(g: &Basis) -> (f64, f64) {
    let (c, s) = (0.5, 3f64.sqrt() / 2.0 * cross(g[0], g[1]).signum());
    // T maps the ideal basis (1, 0), (c, s) on to g1, g2.
    let t = [[g[0][0], (g[1][0] - c * g[0][0]) / s], [g[0][1], (g[1][1] - c * g[0][1]) / s]];
    let (p, q, r) = (t[0][0] * t[0][0] + t[0][1] * t[0][1], t[0][0] * t[1][0] + t[0][1] * t[1][1], t[1][0] * t[1][0] + t[1][1] * t[1][1]);
    let mid = 0.5 * (p + r);
    let rad = (0.25 * (p - r) * (p - r) + q * q).sqrt();
    let (l1, l2) = (mid + rad, (mid - rad).max(1e-300));
    let axis = 0.5 * (2.0 * q).atan2(p - r);
    ((l1 / l2).sqrt() * 100.0 - 100.0, (-axis.to_degrees()).rem_euclid(180.0))
}

/// Side of the perfect hexagon with the same cell area as this basis.
fn equal_area_a(g: &Basis) -> f64 {
    (2.0 / (3f64.sqrt() * cross(g[0], g[1]).abs())).sqrt()
}

// ---------------------------------------------------------------- least squares

#[derive(Clone, Copy)]
enum Model {
    Free,
    /// Second vector 60 degrees from the first, on this side.
    Hex(f64),
    /// Second vector 90 degrees from the first, on this side.
    Rect(f64),
}

impl Model {
    fn params(self, g: &Basis) -> Vec<f64> {
        match self {
            Model::Free => vec![g[0][0], g[0][1], g[1][0], g[1][1]],
            Model::Hex(_) => vec![g[0][0], g[0][1]],
            Model::Rect(_) => vec![len(g[0]), len(g[1]), g[0][1].atan2(g[0][0])],
        }
    }

    fn basis(self, p: &[f64]) -> Basis {
        match self {
            Model::Free => [[p[0], p[1]], [p[2], p[3]]],
            Model::Hex(side) => {
                let (c, s) = (0.5, side * 3f64.sqrt() / 2.0);
                [[p[0], p[1]], [c * p[0] - s * p[1], s * p[0] + c * p[1]]]
            }
            Model::Rect(side) => {
                let (co, si) = (p[2].cos(), p[2].sin());
                [[p[0] * co, p[0] * si], [-side * p[1] * si, side * p[1] * co]]
            }
        }
    }
}

/// One measured spot for the fit.
#[derive(Clone, Copy)]
struct Obs {
    h: i32,
    k: i32,
    q: [f64; 2],
    w: f64,
}

struct Solved {
    g: Basis,
    /// Covariance of (g1x, g1y, g2x, g2y).
    cov: [[f64; 4]; 4],
    rms: f64,
}

/// Solve a symmetric positive-definite system and give the inverse. `None` if singular.
fn invert(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    let top = (0..n).map(|i| a[i][i].abs()).fold(0.0, f64::max);
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|m| l[i][m] * l[j][m]).sum();
            if i == j {
                let d = a[i][i] - s;
                if d <= 1e-12 * top || !d.is_finite() {
                    return None;
                }
                l[i][i] = d.sqrt();
            } else {
                l[i][j] = (a[i][j] - s) / l[j][j];
            }
        }
    }
    let mut inv = vec![vec![0.0; n]; n];
    for c in 0..n {
        let mut y = vec![0.0; n];
        for i in 0..n {
            let e = f64::from(i == c);
            y[i] = (e - (0..i).map(|m| l[i][m] * y[m]).sum::<f64>()) / l[i][i];
        }
        for i in (0..n).rev() {
            inv[i][c] = (y[i] - (i + 1..n).map(|m| l[m][i] * inv[m][c]).sum::<f64>()) / l[i][i];
        }
    }
    Some(inv)
}

fn flat(g: &Basis) -> [f64; 4] {
    [g[0][0], g[0][1], g[1][0], g[1][1]]
}

/// How each of (g1x, g1y, g2x, g2y) changes with each parameter.
fn basis_jacobian(model: Model, p: &[f64]) -> Vec<[f64; 4]> {
    (0..p.len())
        .map(|j| {
            let e = 1e-6 * p[j].abs().max(1e-3);
            let (mut up, mut down) = (p.to_vec(), p.to_vec());
            up[j] += e;
            down[j] -= e;
            let (a, b) = (flat(&model.basis(&up)), flat(&model.basis(&down)));
            [(a[0] - b[0]) / (2.0 * e), (a[1] - b[1]) / (2.0 * e), (a[2] - b[2]) / (2.0 * e), (a[3] - b[3]) / (2.0 * e)]
        })
        .collect()
}

/// Weighted least squares of the basis to the spots, for any model.
fn solve(model: Model, start: &Basis, obs: &[Obs], floor: f64) -> Option<Solved> {
    let mut p = model.params(start);
    let np = p.len();
    if obs.len() * 2 <= np {
        return None;
    }
    let mut inverse = None;
    for _ in 0..12 {
        let g = model.basis(&p);
        let jg = basis_jacobian(model, &p);
        let mut n = vec![vec![0.0; np]; np];
        let mut rhs = vec![0.0; np];
        for o in obs {
            let (hf, kf) = (o.h as f64, o.k as f64);
            let pr = point(&g, o.h, o.k);
            let r = [o.q[0] - pr[0], o.q[1] - pr[1]];
            let row: Vec<[f64; 2]> = jg.iter().map(|d| [hf * d[0] + kf * d[2], hf * d[1] + kf * d[3]]).collect();
            for a in 0..np {
                rhs[a] += o.w * (row[a][0] * r[0] + row[a][1] * r[1]);
                for b in 0..np {
                    n[a][b] += o.w * (row[a][0] * row[b][0] + row[a][1] * row[b][1]);
                }
            }
        }
        let inv = invert(&n)?;
        let step: Vec<f64> = (0..np).map(|a| (0..np).map(|b| inv[a][b] * rhs[b]).sum()).collect();
        for a in 0..np {
            p[a] += step[a];
        }
        inverse = Some(inv);
        let big = step.iter().zip(&p).all(|(s, v)| s.abs() <= 1e-11 * v.abs().max(1e-6));
        if big {
            break;
        }
    }
    let inv = inverse?;
    let g = model.basis(&p);
    let jg = basis_jacobian(model, &p);
    let mut plain = 0.0;
    // What the weighted fit does with position errors that are the same size on every spot.
    let mut meat = vec![vec![0.0; np]; np];
    for o in obs {
        let pr = point(&g, o.h, o.k);
        plain += (o.q[0] - pr[0]).powi(2) + (o.q[1] - pr[1]).powi(2);
        let (hf, kf) = (o.h as f64, o.k as f64);
        let row: Vec<[f64; 2]> = jg.iter().map(|d| [hf * d[0] + kf * d[2], hf * d[1] + kf * d[3]]).collect();
        for x in 0..np {
            for y in 0..np {
                meat[x][y] += o.w * o.w * (row[x][0] * row[y][0] + row[x][1] * row[y][1]);
            }
        }
    }
    let dof = (2 * obs.len() - np) as f64;
    // On real images the scatter of spot positions hardly depends on their strength, so one
    // noise level is taken for all of them. With strength-based errors, a few strong spots that
    // nearly determine the fit by themselves make its uncertainty look far too small.
    let s2 = (plain / dof).max(floor * floor);
    let mut params = vec![vec![0.0; np]; np];
    for x in 0..np {
        for y in 0..np {
            for u in 0..np {
                for v in 0..np {
                    params[x][y] += s2 * inv[x][u] * meat[u][v] * inv[v][y];
                }
            }
        }
    }
    let mut cov = [[0.0; 4]; 4];
    for (u, row) in cov.iter_mut().enumerate() {
        for (v, c) in row.iter_mut().enumerate() {
            for x in 0..np {
                for y in 0..np {
                    *c += jg[x][u] * params[x][y] * jg[y][v];
                }
            }
        }
    }
    Some(Solved { g, cov, rms: (plain / obs.len() as f64).sqrt() })
}

/// One standard error of a quantity worked out from the basis.
fn propagate(g: &Basis, cov: &[[f64; 4]; 4], f: impl Fn(&Basis) -> f64) -> f64 {
    let v = flat(g);
    let mut grad = [0.0; 4];
    for (j, d) in grad.iter_mut().enumerate() {
        let e = 1e-6 * v[j].abs().max(1e-4);
        let (mut up, mut down) = (v, v);
        up[j] += e;
        down[j] -= e;
        let at = |t: [f64; 4]| f(&[[t[0], t[1]], [t[2], t[3]]]);
        *d = (at(up) - at(down)) / (2.0 * e);
    }
    let mut var = 0.0;
    for a in 0..4 {
        for b in 0..4 {
            var += grad[a] * cov[a][b] * grad[b];
        }
    }
    var.max(0.0).sqrt()
}

// ---------------------------------------------------------------- starting basis

/// The shortest pair of vectors generating the same lattice.
fn reduce(mut a: [f64; 2], mut b: [f64; 2]) -> Basis {
    for _ in 0..32 {
        if len(a) > len(b) {
            std::mem::swap(&mut a, &mut b);
        }
        let m = (dot(a, b) / dot(a, a)).round();
        if m == 0.0 {
            break;
        }
        b = [b[0] - m * a[0], b[1] - m * a[1]];
    }
    [a, b]
}

/// The starting basis for a seed.
fn start_basis(seed: &Seed) -> Result<Basis, String> {
    let bad = |v: &[f64; 2]| !v[0].is_finite() || !v[1].is_finite() || (v[0] == 0.0 && v[1] == 0.0);
    if seed.spots.iter().any(bad) {
        return Err("a starting spot is at the centre of the FFT, or is not a number".into());
    }
    if let Some([(h1, k1), (h2, k2)]) = seed.indices {
        let [p, q] = seed.spots.as_slice() else { return Err("two labelled spots are needed".into()) };
        let det = (h1 * k2 - h2 * k1) as f64;
        if det == 0.0 {
            return Err("the two labelled reflections are in line, so they don't define a lattice".into());
        }
        let (a, b, c, d) = (h1 as f64, k1 as f64, h2 as f64, k2 as f64);
        return Ok([[(d * p[0] - b * q[0]) / det, (d * p[1] - b * q[1]) / det], [(a * q[0] - c * p[0]) / det, (a * q[1] - c * p[1]) / det]]);
    }
    match (seed.kind, seed.spots.as_slice()) {
        (LatticeKind::Hexagonal, [p]) => {
            let (c, s) = (0.5, 3f64.sqrt() / 2.0);
            Ok([*p, [c * p[0] - s * p[1], s * p[0] + c * p[1]]])
        }
        (LatticeKind::Hexagonal, [p, q]) => hex_from_two(*p, *q),
        (LatticeKind::Rectangular, [p, q]) => {
            let t = between(*p, *q);
            if (t - 90.0).abs() > 8.0 {
                return Err(format!("the two spots are {t:.1} degrees apart, too far from a right angle for a rectangular lattice"));
            }
            Ok([*p, *q])
        }
        (LatticeKind::Oblique, [p, q]) => {
            if cross(*p, *q).abs() < 1e-3 * len(*p) * len(*q) {
                return Err("the two spots are in line, so they don't define a lattice".into());
            }
            Ok(reduce(*p, *q))
        }
        (LatticeKind::Hexagonal, _) => Err("a hexagonal lattice needs one or two starting spots".into()),
        _ => Err("this lattice type needs two starting spots".into()),
    }
}

/// A 60-degree basis in which two chosen spots are low-order reflections. They may be from
/// different shells, such as (1 0) and (1 1).
fn hex_from_two(p: [f64; 2], q: [f64; 2]) -> Result<Basis, String> {
    if cross(p, q).abs() < 1e-3 * len(p) * len(q) {
        return Err("the two spots are in line, so they don't define a lattice".into());
    }
    let shell = |h: i32, k: i32| h * h + h * k + k * k;
    let mut best: Option<(i32, f64, Basis)> = None;
    for h1 in -3..=3 {
        for k1 in -3..=3 {
            for h2 in -3..=3 {
                for k2 in -3..=3 {
                    let det = (h1 * k2 - h2 * k1) as f64;
                    if det == 0.0 {
                        continue;
                    }
                    let g1 = [(k2 as f64 * p[0] - k1 as f64 * q[0]) / det, (k2 as f64 * p[1] - k1 as f64 * q[1]) / det];
                    let g2 = [(h1 as f64 * q[0] - h2 as f64 * p[0]) / det, (h1 as f64 * q[1] - h2 as f64 * p[1]) / det];
                    let ratio = len(g2) / len(g1);
                    let angle = between(g1, g2);
                    if (ratio - 1.0).abs() > 0.08 || (angle - 60.0).abs() > 5.0 {
                        continue;
                    }
                    let cost = shell(h1, k1) + shell(h2, k2);
                    let err = (ratio - 1.0).abs() + (angle - 60.0).abs() / 60.0;
                    if best.as_ref().is_none_or(|b| cost < b.0 || (cost == b.0 && err < b.1 - 1e-9)) {
                        best = Some((cost, err, [g1, g2]));
                    }
                }
            }
        }
    }
    best.map(|b| b.2).ok_or_else(|| format!("these two spots ({:.1} degrees apart, lengths in the ratio {:.3}) don't fit a hexagonal lattice", between(p, q), len(q) / len(p)))
}

// ---------------------------------------------------------------- the fit

/// The reflections inside the FFT up to an order, one of each mirror pair, lowest first.
fn predicted(map: &FftMap, kind: LatticeKind, g: &Basis, order: i32, max_freq: Option<f64>) -> Vec<(i32, i32)> {
    let mut out = Vec::new();
    for h in 0..=order {
        for k in -order..=order {
            if (h == 0 && k <= 0) || order_of(kind, h, k) > order {
                continue;
            }
            let q = point(g, h, k);
            let px = map.to_px(q);
            if !map.fits(px) || map.in_centre(px[0], px[1]) || max_freq.is_some_and(|m| len(q) > m) {
                continue;
            }
            out.push((h, k));
        }
    }
    out.sort_by(|a, b| len(point(g, a.0, a.1)).total_cmp(&len(point(g, b.0, b.1))).then(a.cmp(b)));
    out
}

/// Every predicted spot of a lattice, mirror images included, in FFT pixels.
fn all_spots(map: &FftMap, kind: LatticeKind, g: &Basis, order: i32, max_freq: Option<f64>) -> Vec<(i32, i32, [f64; 2])> {
    let mut v = Vec::new();
    for (h, k) in predicted(map, kind, g, order, max_freq) {
        let p = map.to_px(point(g, h, k));
        v.push((h, k, p));
        v.push((h, k, [-p[0], -p[1]]));
    }
    v
}

struct Measured {
    h: i32,
    k: i32,
    found: Option<Found>,
    shared_with: Vec<usize>,
}

/// Look for each predicted reflection of lattice `l`.
fn observe(map: &FftMap, l: usize, spots: &[Vec<(i32, i32, [f64; 2])>], g: &Basis, list: &[(i32, i32)], rho: f64, min_ratio: f64) -> Vec<Measured> {
    let [lx, ly] = map.lobe;
    let others: Vec<[f64; 2]> = spots.iter().enumerate().filter(|(m, _)| *m != l).flat_map(|(_, v)| v.iter().map(|s| s.2)).collect();
    let limit = map.threshold(rho, min_ratio);
    list.par_iter()
        .map(|&(h, k)| {
            let at = map.to_px(point(g, h, k));
            // Predictions this close can't be measured separately.
            let close = |p: [f64; 2]| ((p[0] - at[0]) / lx).powi(2) + ((p[1] - at[1]) / ly).powi(2) < RESOLVE * RESOLVE;
            let shared_with: Vec<usize> = spots.iter().enumerate().filter(|(m, v)| *m != l && v.iter().any(|s| close(s.2))).map(|(m, _)| m).collect();
            let keep: Vec<[f64; 2]> = if shared_with.is_empty() { others.clone() } else { others.iter().filter(|p| !close(**p)).copied().collect() };
            let found = map.find(at, rho, &keep).filter(|f| f.ratio >= limit);
            Measured { h, k, found, shared_with }
        })
        .collect()
}

/// Weighted fit with outliers removed. Returns the fit and which measurements were dropped.
fn fit_with_trim(map: &FftMap, model: Model, start: &Basis, measured: &[Measured]) -> Option<(Solved, Vec<(i32, i32)>)> {
    let floor = POSITION_FLOOR_PX * map.df[0].min(map.df[1]);
    let mut use_: Vec<Obs> = measured
        .iter()
        .filter(|m| m.shared_with.is_empty())
        .filter_map(|m| {
            let f = m.found.as_ref()?;
            Some(Obs { h: m.h, k: m.k, q: [f.px[0] * map.df[0], f.px[1] * map.df[1]], w: f.ratio.min(MAX_WEIGHT) })
        })
        .collect();
    let mut dropped = Vec::new();
    let mut s = solve(model, start, &use_, floor)?;
    for _ in 0..6 {
        if use_.len() <= MIN_SPOTS {
            break;
        }
        let res: Vec<f64> = use_
            .iter()
            .map(|o| {
                let p = point(&s.g, o.h, o.k);
                ((o.q[0] - p[0]) / map.df[0]).hypot((o.q[1] - p[1]) / map.df[1])
            })
            .collect();
        let mut sorted = res.clone();
        sorted.sort_by(f64::total_cmp);
        let med = sorted[sorted.len() / 2];
        let limit = (4.0 * 1.4826 * med).max(0.35 * map.lobe[0].min(map.lobe[1]));
        let worst = res.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, v)| (i, *v))?;
        if worst.1 <= limit {
            break;
        }
        let o = use_.remove(worst.0);
        dropped.push((o.h, o.k));
        s = solve(model, &s.g, &use_, floor)?;
    }
    Some((s, dropped))
}

fn side(g: &Basis) -> f64 {
    let c = cross(g[0], g[1]);
    if c < 0.0 { -1.0 } else { 1.0 }
}

/// The model the working fit uses: symmetry-held while few spots are known.
fn working_model(kind: LatticeKind, g: &Basis, spots: usize, constrain: bool) -> Model {
    match kind {
        LatticeKind::Hexagonal if constrain || spots < 4 => Model::Hex(side(g)),
        LatticeKind::Rectangular if constrain => Model::Rect(side(g)),
        _ => Model::Free,
    }
}

/// True if the indices include two reflections that aren't in line.
fn spans(m: &[Measured]) -> bool {
    let u: Vec<(i32, i32)> = m.iter().filter(|x| x.found.is_some() && x.shared_with.is_empty()).map(|x| (x.h, x.k)).collect();
    u.iter().any(|a| u.iter().any(|b| a.0 * b.1 - a.1 * b.0 != 0))
}

/// Spots in between the lattice's own reflections, which mean it is really a finer one.
fn finer_lattice_note(map: &FftMap, kind: LatticeKind, g: &Basis, others: &[[f64; 2]], opts: &FitOptions) -> Option<String> {
    let third = |a: f64, b: f64| [(a * g[0][0] + b * g[1][0]) / 3.0, (a * g[0][1] + b * g[1][1]) / 3.0];
    let mut candidates: Vec<([f64; 2], &str)> = vec![
        ([g[0][0] / 2.0, g[0][1] / 2.0], "half"),
        ([g[1][0] / 2.0, g[1][1] / 2.0], "half"),
        ([(g[0][0] + g[1][0]) / 2.0, (g[0][1] + g[1][1]) / 2.0], "half"),
    ];
    if kind == LatticeKind::Hexagonal {
        candidates.push((third(1.0, 1.0), "third"));
        candidates.push((third(2.0, -1.0), "third"));
        candidates.push((third(-1.0, 2.0), "third"));
    }
    let rho = 1.0;
    let limit = map.threshold(rho, opts.min_ratio.max(MIN_SPOT_RATIO));
    let mut hits = 0;
    let mut sample = None;
    for (q, what) in candidates {
        let px = map.to_px(q);
        if !map.fits(px) || map.in_centre(px[0], px[1]) {
            continue;
        }
        let taken = others.iter().any(|o| ((o[0] - px[0]) / map.lobe[0]).powi(2) + ((o[1] - px[1]) / map.lobe[1]).powi(2) < 2.25);
        if taken {
            continue;
        }
        if map.find(px, rho, &[]).is_some_and(|f| f.ratio >= limit) {
            hits += 1;
            sample = Some((1.0 / len(q), what));
        }
    }
    sample.filter(|_| hits >= 2).map(|(d, what)| {
        format!("there are also spots at {what}-order positions (for example at a spacing of {d:.4} {}), so the true lattice may be finer than this one and these labels too high", map.unit)
    })
}

fn build(
    map: &FftMap,
    kind: LatticeKind,
    opts: &FitOptions,
    g_free: &Solved,
    final_s: &Solved,
    constrained: bool,
    rows: Vec<Reflection>,
    others: &[[f64; 2]],
) -> LatticeFit {
    let g = final_s.g;
    let [c_a, c_b, c_g] = cell_values(&g);
    let a = real_basis(&g).expect("a fitted basis has area");
    let cell = Cell {
        a: c_a,
        b: c_b,
        gamma_deg: c_g,
        a_err: propagate(&g, &final_s.cov, |x| cell_values(x)[0]),
        b_err: propagate(&g, &final_s.cov, |x| cell_values(x)[1]),
        gamma_err: propagate(&g, &final_s.cov, |x| cell_values(x)[2]),
    };
    let obs: Vec<Obs> = rows
        .iter()
        .filter(|r| r.status == SpotStatus::Used)
        .filter_map(|r| Some(Obs { h: r.h, k: r.k, q: r.measured?, w: r.strength.min(MAX_WEIGHT) }))
        .collect();
    let floor = POSITION_FLOOR_PX * map.df[0].min(map.df[1]);
    // Direction: for a hexagon, that of the best perfect hexagon, which a distortion doesn't bias
    // towards any one of its axes.
    let (orientation_deg, orientation_err, perfect) = if kind == LatticeKind::Hexagonal {
        match solve(Model::Hex(side(&g_free.g)), &g_free.g, &obs, floor) {
            Some(h) => {
                let e = propagate(&h.g, &h.cov, |x| screen_angle(x[0]));
                (screen_angle(h.g[0]).rem_euclid(60.0), e, Some(h))
            }
            None => (screen_angle(g[0]).rem_euclid(60.0), f64::NAN, None),
        }
    } else {
        (screen_angle(g[0]).rem_euclid(180.0), propagate(&g, &final_s.cov, |x| screen_angle(x[0])), None)
    };
    let departure = (kind == LatticeKind::Hexagonal).then(|| {
        let f = &g_free.g;
        let (anisotropy, axis) = hex_stretch(f);
        let rms_px_if_perfect = perfect.as_ref().map_or(f64::NAN, |h| {
            let t: f64 = obs
                .iter()
                .map(|o| {
                    let p = point(&h.g, o.h, o.k);
                    ((o.q[0] - p[0]) / map.df[0]).powi(2) + ((o.q[1] - p[1]) / map.df[1]).powi(2)
                })
                .sum();
            (t / obs.len().max(1) as f64).sqrt()
        });
        HexDeparture {
            anisotropy_percent: anisotropy,
            anisotropy_err: propagate(f, &g_free.cov, |x| hex_stretch(x).0),
            axis_deg: axis,
            length_ratio: len(f[1]) / len(f[0]),
            angle_deg: between(f[0], f[1]),
            rms_px_if_perfect,
            equal_area_a: equal_area_a(f),
            equal_area_a_err: propagate(f, &g_free.cov, equal_area_a),
        }
    });
    let quality = judge(map, kind, &g, final_s, &rows, others, opts);
    LatticeFit {
        kind,
        constrained,
        g1: g[0],
        g2: g[1],
        a1: a[0],
        a2: a[1],
        cell,
        unit: map.unit.clone(),
        orientation_deg,
        orientation_err,
        departure,
        reflections: rows,
        quality,
        free_basis: g_free.g,
        free_cov: g_free.cov,
    }
}

/// An honest summary of how far the fit can be trusted.
fn judge(map: &FftMap, kind: LatticeKind, g: &Basis, s: &Solved, rows: &[Reflection], others: &[[f64; 2]], opts: &FitOptions) -> Quality {
    let used: Vec<&Reflection> = rows.iter().filter(|r| r.status == SpotStatus::Used).collect();
    let n = used.len();
    let highest = used.iter().map(|r| order_of(kind, r.h, r.k)).max().unwrap_or(0);
    let predicted_to_highest = rows.iter().filter(|r| order_of(kind, r.h, r.k) <= highest && r.status != SpotStatus::Shared).count();
    let rms_px = (used.iter().map(|r| r.residual_px.unwrap_or(0.0).powi(2)).sum::<f64>() / n.max(1) as f64).sqrt();
    let spot = (map.lobe[0] * map.lobe[1]).sqrt();
    let rms_of_spot = rms_px / spot;
    let mut notes = Vec::new();
    let mut verdict = Verdict::Good;
    let lower = |v: &mut Verdict, to: Verdict| {
        if to == Verdict::Poor || *v == Verdict::Good {
            *v = to;
        }
    };
    if n < 4 {
        lower(&mut verdict, Verdict::Poor);
        notes.push(format!("only {n} reflections were found, too few to check the fit"));
    } else if n < 6 {
        lower(&mut verdict, Verdict::Fair);
        notes.push(format!("only {n} reflections were found"));
    }
    if rms_of_spot > 0.35 {
        lower(&mut verdict, Verdict::Poor);
        notes.push(format!("the spots are far from the fitted lattice (typically {:.0}% of a spot's width)", rms_of_spot * 100.0));
    } else if rms_of_spot > 0.15 {
        lower(&mut verdict, Verdict::Fair);
        notes.push(format!("the spots are only moderately close to the fitted lattice (typically {:.0}% of a spot's width)", rms_of_spot * 100.0));
    }
    if predicted_to_highest > 0 && (n as f64) < 0.4 * predicted_to_highest as f64 {
        lower(&mut verdict, Verdict::Fair);
        notes.push(format!("only {n} of the {predicted_to_highest} reflections expected up to the highest order found are there"));
    }
    let shared = rows.iter().filter(|r| r.status == SpotStatus::Shared).count();
    if shared > 0 {
        notes.push(format!("{shared} reflections coincide with another lattice and were left out of the fit"));
    }
    let outliers = rows.iter().filter(|r| r.status == SpotStatus::Outlier).count();
    if outliers > 0 {
        notes.push(format!("{outliers} reflections were too far from the lattice and were left out"));
    }
    if let Some(note) = finer_lattice_note(map, kind, g, others, opts) {
        lower(&mut verdict, Verdict::Fair);
        notes.push(note);
    }
    Quality { verdict, notes, used: n, predicted: rows.len(), predicted_to_highest, rms: s.rms, rms_px, rms_of_spot }
}

/// Fit one lattice.
pub fn fit_lattice(map: &FftMap, seed: &Seed, opts: &FitOptions) -> Result<LatticeFit, FitFailure> {
    fit_lattices(map, std::slice::from_ref(seed), opts).fits.remove(0)
}

/// Fit several lattices together, and give the twist between each pair that fitted.
pub fn fit_lattices(map: &FftMap, seeds: &[Seed], opts: &FitOptions) -> MultiFit {
    let fail = |reason: String| FitFailure { reason, accepted: 0, needed: MIN_SPOTS, reflections: vec![] };
    let max_order = opts.max_order.clamp(1, 12);
    let starts: Vec<Result<Basis, String>> = seeds.iter().map(start_basis).collect();
    let mut bases: Vec<Option<Basis>> = starts.iter().map(|s| s.as_ref().ok().copied()).collect();
    let kinds: Vec<LatticeKind> = seeds.iter().map(|s| s.kind).collect();
    let spots_of = |bases: &[Option<Basis>], order: i32| -> Vec<Vec<(i32, i32, [f64; 2])>> {
        bases.iter().zip(&kinds).map(|(b, k)| b.as_ref().map_or(vec![], |g| all_spots(map, *k, g, order, opts.max_freq))).collect()
    };
    let spot_size = (map.lobe[0] * map.lobe[1]).sqrt();
    // How far to search: wide for the first spots, then close to what the fit predicts.
    let first_rho: Vec<f64> = bases
        .iter()
        .map(|b| {
            b.as_ref().map_or(1.5, |g| {
                let shortest = len(map.to_px(g[0])).min(len(map.to_px(g[1])));
                (opts.seed_tolerance * shortest / spot_size).max(1.5).min(0.3 * shortest / spot_size)
            })
        })
        .collect();
    let mut rho = first_rho.clone();
    for order in 1..=max_order {
        // Every lattice's spots are placed from the same state of the fit.
        let spots = spots_of(&bases, max_order);
        let mut next = bases.clone();
        for l in 0..bases.len() {
            let Some(g) = bases[l] else { continue };
            let list = predicted(map, kinds[l], &g, order, opts.max_freq);
            if list.is_empty() {
                continue;
            }
            let measured = observe(map, l, &spots, &g, &list, rho[l], opts.min_ratio);
            let count = measured.iter().filter(|m| m.found.is_some() && m.shared_with.is_empty()).count();
            if count < 2 || !spans(&measured) {
                continue;
            }
            let model = working_model(kinds[l], &g, count, opts.constrain);
            if let Some((s, _)) = fit_with_trim(map, model, &g, &measured) {
                next[l] = Some(s.g);
                rho[l] = (1.25 + 3.0 * s.rms / map.df[0].min(map.df[1]) / spot_size).min(first_rho[l]).max(1.25);
            }
        }
        bases = next;
    }
    // Final pass: every lattice at its best position, at all orders.
    let spots = spots_of(&bases, max_order);
    let others_for = |l: usize| -> Vec<[f64; 2]> { spots.iter().enumerate().filter(|(m, _)| *m != l).flat_map(|(_, v)| v.iter().map(|s| s.2)).collect() };
    let mut fits = Vec::with_capacity(seeds.len());
    for l in 0..seeds.len() {
        let g = match (&starts[l], bases[l]) {
            (Err(e), _) => {
                fits.push(Err(fail(e.clone())));
                continue;
            }
            (_, Some(g)) => g,
            _ => {
                fits.push(Err(fail("no starting lattice".into())));
                continue;
            }
        };
        let list = predicted(map, kinds[l], &g, max_order, opts.max_freq);
        let measured = observe(map, l, &spots, &g, &list, rho[l], opts.min_ratio);
        let count = measured.iter().filter(|m| m.found.is_some() && m.shared_with.is_empty()).count();
        let row = |m: &Measured, g: &Basis, status: SpotStatus| -> Reflection {
            let p = point(g, m.h, m.k);
            let measured_q = m.found.as_ref().map(|f| [f.px[0] * map.df[0], f.px[1] * map.df[1]]);
            let residual = measured_q.map(|q| (q[0] - p[0]).hypot(q[1] - p[1]));
            let residual_px = measured_q.map(|q| ((q[0] - p[0]) / map.df[0]).hypot((q[1] - p[1]) / map.df[1]));
            Reflection {
                h: m.h,
                k: m.k,
                predicted: p,
                measured: measured_q,
                d: 1.0 / len(p),
                strength: m.found.as_ref().map_or(0.0, |f| f.ratio),
                residual,
                residual_px,
                status,
                shared_with: m.shared_with.clone(),
            }
        };
        let status_of = |m: &Measured, dropped: &[(i32, i32)]| {
            if !m.shared_with.is_empty() {
                SpotStatus::Shared
            } else if m.found.is_none() {
                SpotStatus::NotFound
            } else if dropped.contains(&(m.h, m.k)) {
                SpotStatus::Outlier
            } else {
                SpotStatus::Used
            }
        };
        let give_up = |reason: String, accepted: usize| {
            let rows: Vec<Reflection> = measured.iter().map(|m| row(m, &g, status_of(m, &[]))).collect();
            FitFailure { reason, accepted, needed: MIN_SPOTS, reflections: rows }
        };
        if count < MIN_SPOTS {
            let overlapping = measured.iter().filter(|m| !m.shared_with.is_empty()).count();
            let why = if overlapping > 0 {
                format!("only {count} of the {} predicted reflections can be used: {overlapping} overlap another lattice's spots too closely to measure, and the rest don't stand above the background. At least {MIN_SPOTS} are needed. A narrower window may separate them", list.len())
            } else {
                format!("only {count} of the {} predicted reflections stand above the background; at least {MIN_SPOTS} are needed", list.len())
            };
            fits.push(Err(give_up(why, count)));
            continue;
        }
        if !spans(&measured) {
            fits.push(Err(give_up("the reflections found all lie along one line, so they don't define a lattice".into(), count)));
            continue;
        }
        // Free fit, always: it measures the departure from perfect symmetry.
        let Some((free, dropped)) = fit_with_trim(map, Model::Free, &g, &measured) else {
            fits.push(Err(give_up("the reflections found don't determine a lattice".into(), count)));
            continue;
        };
        let accepted = count - dropped.len();
        if accepted < MIN_SPOTS {
            fits.push(Err(give_up(format!("only {accepted} reflections agree with each other; at least {MIN_SPOTS} are needed"), accepted)));
            continue;
        }
        let constrained = opts.constrain && kinds[l] != LatticeKind::Oblique;
        let chosen = if constrained {
            let model = match kinds[l] {
                LatticeKind::Hexagonal => Model::Hex(side(&free.g)),
                _ => Model::Rect(side(&free.g)),
            };
            let kept: Vec<Obs> = measured
                .iter()
                .filter(|m| m.shared_with.is_empty() && !dropped.contains(&(m.h, m.k)))
                .filter_map(|m| {
                    let f = m.found.as_ref()?;
                    Some(Obs { h: m.h, k: m.k, q: [f.px[0] * map.df[0], f.px[1] * map.df[1]], w: f.ratio.min(MAX_WEIGHT) })
                })
                .collect();
            match solve(model, &free.g, &kept, POSITION_FLOOR_PX * map.df[0].min(map.df[1])) {
                Some(s) => s,
                None => {
                    fits.push(Err(give_up("the constrained fit could not be solved".into(), accepted)));
                    continue;
                }
            }
        } else {
            Solved { g: free.g, cov: free.cov, rms: free.rms }
        };
        let rows: Vec<Reflection> = measured.iter().map(|m| row(m, &chosen.g, status_of(m, &dropped))).collect();
        let others = others_for(l);
        fits.push(Ok(build(map, kinds[l], opts, &free, &chosen, constrained, rows, &others)));
    }
    let mut twists = Vec::new();
    for i in 0..fits.len() {
        for j in i + 1..fits.len() {
            if let (Ok(a), Ok(b)) = (&fits[i], &fits[j]) {
                twists.push((i, j, twist(a, b)));
            }
        }
    }
    MultiFit { fits, twists }
}

/// The same lattice described by each basis its symmetry allows, with the hand of `like`.
fn equivalent_bases(kind: LatticeKind, g: &Basis, like: &Basis) -> Vec<Basis> {
    let neg = |v: [f64; 2]| [-v[0], -v[1]];
    let same_hand = if side(g) == side(like) {
        *g
    } else if kind == LatticeKind::Hexagonal {
        [g[1], g[0]]
    } else {
        [g[0], neg(g[1])]
    };
    if kind == LatticeKind::Hexagonal {
        let mut out = Vec::with_capacity(6);
        let mut c = same_hand;
        for _ in 0..6 {
            out.push(c);
            // Turning a 60-degree basis by 60 degrees.
            c = [c[1], [c[1][0] - c[0][0], c[1][1] - c[0][1]]];
        }
        out
    } else {
        vec![same_hand, [neg(same_hand[0]), neg(same_hand[1])]]
    }
}

/// The rotation, in degrees, that takes basis `a` to basis `b`. If both carry the same distortion
/// D, then b a^-1 = D R D^-1, which has the trace and determinant of R itself, so the angle found
/// doesn't depend on D. `None` if the two bases have opposite hands.
fn rotation_between(a: &Basis, b: &Basis) -> Option<f64> {
    let det = cross(a[0], a[1]);
    if det == 0.0 {
        return None;
    }
    let inv = [[a[1][1] / det, -a[1][0] / det], [-a[0][1] / det, a[0][0] / det]];
    let m00 = b[0][0] * inv[0][0] + b[1][0] * inv[1][0];
    let m01 = b[0][0] * inv[0][1] + b[1][0] * inv[1][1];
    let m10 = b[0][1] * inv[0][0] + b[1][1] * inv[1][0];
    let m11 = b[0][1] * inv[0][1] + b[1][1] * inv[1][1];
    let d = m00 * m11 - m01 * m10;
    if d <= 0.0 {
        return None;
    }
    let f = d.sqrt();
    let (p, q, r, t) = (m00 / f, m01 / f, m10 / f, m11 / f);
    let cos = 0.5 * (p + t);
    let sin2 = -((p - t) * (p - t) + 4.0 * q * r) / 4.0;
    let sin = sin2.max(0.0).sqrt() * if r - q < 0.0 { -1.0 } else { 1.0 };
    Some(sin.atan2(cos).to_degrees())
}

/// The smallest rotation from lattice `a` to lattice `b` that their symmetry allows.
fn smallest_rotation(kind: LatticeKind, a: &Basis, b: &Basis) -> Option<f64> {
    equivalent_bases(kind, b, a).iter().filter_map(|c| rotation_between(a, c)).min_by(|x, y| x.abs().total_cmp(&y.abs()))
}

/// The twist between two fitted lattices, modulo the symmetry they share. For two lattices of the
/// same type it comes from their free fits, in a form that a scan distortion common to both
/// doesn't change.
/// Every spot of the lattice with basis `g` up to `order` (in the shells [`order_of`] counts),
/// below `max` in each direction, as (h, k, frequency): one of each mirror pair, lowest first.
pub fn lattice_spots(kind: LatticeKind, g: [[f64; 2]; 2], order: i32, max: [f64; 2]) -> Vec<(i32, i32, [f64; 2])> {
    let mut out = Vec::new();
    for hh in 0..=order {
        for k in -order..=order {
            if (hh == 0 && k <= 0) || order_of(kind, hh, k) > order {
                continue;
            }
            let q = point(&g, hh, k);
            if q[0].abs() < max[0] && q[1].abs() < max[1] {
                out.push((hh, k, q));
            }
        }
    }
    out.sort_by_key(|(hh, k, _)| order_of(kind, *hh, *k));
    out
}

/// The moiré of two lattices: the differences of their matching spots. Each of `a`'s basis
/// vectors is paired with the spot of `b` nearest to it (any of `b`'s low-order spots, either
/// sign), so the result doesn't depend on how `b`'s basis happens to be labelled.
pub fn moire(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let mut cands = Vec::new();
    for hh in -2..=2 {
        for k in -2..=2 {
            if (hh, k) != (0, 0) {
                cands.push(point(&b, hh, k));
            }
        }
    }
    let near = |v: [f64; 2]| *cands.iter().min_by(|p, q| (p[0] - v[0]).hypot(p[1] - v[1]).total_cmp(&(q[0] - v[0]).hypot(q[1] - v[1]))).unwrap();
    let (m0, m1) = (near(a[0]), near(a[1]));
    [[a[0][0] - m0[0], a[0][1] - m0[1]], [a[1][0] - m1[0], a[1][1] - m1[1]]]
}

/// Strongest spots tried as starting points when looking for lattices by themselves.
const SEARCH_SPOTS: usize = 8;

/// The kind of lattice two spots suggest: hexagonal if they are as long as each other and 60 or
/// 120 degrees apart, rectangular if at a right angle, otherwise oblique.
pub fn kind_of_pair(a: [f64; 2], b: [f64; 2]) -> LatticeKind {
    let (ang, ratio) = (between(a, b), len(a) / len(b));
    if (0.97..=1.03).contains(&ratio) && ((ang - 60.0).abs() < 4.0 || (ang - 120.0).abs() < 4.0) {
        LatticeKind::Hexagonal
    } else if (ang - 90.0).abs() < 4.0 {
        LatticeKind::Rectangular
    } else {
        LatticeKind::Oblique
    }
}

/// How well a fit explains the FFT: the spots it uses, less half of those it predicts but
/// doesn't find, so that a finer lattice that predicts everything isn't preferred.
fn search_score(f: &LatticeFit) -> f64 {
    let q = &f.quality;
    q.used as f64 - 0.5 * q.predicted_to_highest.saturating_sub(q.used) as f64
}

/// Whether a fit found by the search is believable. Tried on real images
/// (`docs/bragg_design.md`): the false lattices it found used few spots (often 4 of 40), and were
/// mostly oblique. A lattice must use at least 5 spots and 45 % of those it predicts up to the
/// highest order found; an oblique one at least 10 and 60 %.
fn believable(f: &LatticeFit) -> bool {
    let q = &f.quality;
    let share = q.used as f64 / q.predicted_to_highest.max(1) as f64;
    let (least, part) = if f.kind == LatticeKind::Oblique { (10, 0.6) } else { (5, 0.45) };
    q.verdict != Verdict::Poor && q.used >= least && share >= part
}

/// Is `f` the same lattice as `g`: are both of its basis vectors near spots `g` predicts?
fn same_lattice(f: &LatticeFit, g: &LatticeFit, near: f64) -> bool {
    let close = |v: [f64; 2]| g.reflections.iter().any(|r| (r.predicted[0] - v[0]).hypot(r.predicted[1] - v[1]).min((r.predicted[0] + v[0]).hypot(r.predicted[1] + v[1])) < near);
    close(f.g1) && close(f.g2)
}

/// Lattices found in the FFT without a starting spot: a trial (see `docs/bragg_design.md`). The
/// strongest spots, singly (as hexagons) and in pairs, are each tried as the start of a fit, and
/// the fit that explains the FFT best is kept. Its spots are then set aside and the search runs
/// again, for at most `count` lattices. Only fits that pass [`believable`] are kept.
pub fn find_lattices(map: &FftMap, count: usize) -> Vec<LatticeFit> {
    let ny = map.nyquist();
    let w = map.spot_width();
    let near = 1.5 * w[0].max(w[1]);
    let mut spots = map.strongest(0.0, 0.9 * ny[0].min(ny[1]), 3 * SEARCH_SPOTS);
    let opts = FitOptions { max_order: 4, ..FitOptions::default() };
    let mut found: Vec<LatticeFit> = Vec::new();
    for _ in 0..count {
        let c: Vec<[f64; 2]> = spots.iter().take(SEARCH_SPOTS).map(|p| p.freq).collect();
        let mut seeds: Vec<Seed> = c.iter().map(|p| Seed::new(LatticeKind::Hexagonal, vec![*p])).collect();
        for i in 0..c.len() {
            for j in i + 1..c.len() {
                seeds.push(Seed::new(kind_of_pair(c[i], c[j]), vec![c[i], c[j]]));
            }
        }
        let best = seeds
            .par_iter()
            .filter_map(|s| fit_lattice(map, s, &opts).ok())
            .filter(|f| believable(f) && !found.iter().any(|g| same_lattice(f, g, near)))
            .max_by(|a, b| search_score(a).total_cmp(&search_score(b)));
        let Some(best) = best else { break };
        spots.retain(|p| !best.reflections.iter().any(|r| (r.predicted[0] - p.freq[0]).hypot(r.predicted[1] - p.freq[1]).min((r.predicted[0] + p.freq[0]).hypot(r.predicted[1] + p.freq[1])) < near));
        found.push(best);
        if spots.is_empty() {
            break;
        }
    }
    found
}

/// Spacing (1 / frequency) and on-screen direction in degrees (0 to 180) of a reciprocal vector.
pub fn spacing_and_angle(g: [f64; 2]) -> (f64, f64) {
    (1.0 / len(g), screen_angle(g).rem_euclid(180.0))
}

pub fn twist(a: &LatticeFit, b: &LatticeFit) -> Twist {
    let period_deg = a.kind.symmetry_deg().min(b.kind.symmetry_deg());
    let verdict = match (a.quality.verdict, b.quality.verdict) {
        (Verdict::Poor, _) | (_, Verdict::Poor) => Verdict::Poor,
        (Verdict::Fair, _) | (_, Verdict::Fair) => Verdict::Fair,
        _ => Verdict::Good,
    };
    if a.kind == b.kind {
        if let Some(turn) = smallest_rotation(a.kind, &a.free_basis, &b.free_basis) {
            let on_a = propagate(&a.free_basis, &a.free_cov, |x| smallest_rotation(a.kind, x, &b.free_basis).unwrap_or(turn));
            let on_b = propagate(&b.free_basis, &b.free_cov, |x| smallest_rotation(a.kind, &a.free_basis, x).unwrap_or(turn));
            // y runs down the image, so a turn in (x, y) is the opposite way round on screen.
            let signed_deg = -turn + 0.0;
            return Twist { angle_deg: turn.abs(), signed_deg, err_deg: on_a.hypot(on_b), period_deg, verdict };
        }
    }
    let mut d = (b.orientation_deg - a.orientation_deg).rem_euclid(period_deg);
    if d > period_deg / 2.0 {
        d -= period_deg;
    }
    Twist { angle_deg: d.abs(), signed_deg: d, err_deg: a.orientation_err.hypot(b.orientation_err), period_deg, verdict }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WS2: f64 = 0.3153;

    fn rotated(v: [f64; 2], deg: f64) -> [f64; 2] {
        let (s, c) = deg.to_radians().sin_cos();
        [c * v[0] - s * v[1], s * v[0] + c * v[1]]
    }

    /// Reciprocal basis of a hexagonal lattice of side `a`, turned by `deg`.
    fn hex(a: f64, deg: f64) -> Basis {
        let g = 2.0 / (3f64.sqrt() * a);
        [rotated([g, 0.0], deg), rotated([g, 0.0], deg + 60.0)]
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> f64 {
            let (u, v) = (self.next().max(1e-12), self.next());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
    }

    /// An image made of each lattice's reflections up to `order`, with random phases, plus noise.
    fn image(w: usize, h: usize, s: [f64; 2], lattices: &[(Basis, LatticeKind, f64)], order: i32, noise: f64, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed | 1);
        let mut waves: Vec<([f64; 2], f64, f64)> = Vec::new();
        for (g, kind, amp) in lattices {
            for hh in 0..=order {
                for k in -order..=order {
                    if (hh == 0 && k <= 0) || order_of(*kind, hh, k) > order {
                        continue;
                    }
                    let q = point(g, hh, k);
                    let fall = (-(len(q) / len(g[0])).powi(2) * 0.08).exp();
                    waves.push((q, amp * fall, rng.next() * std::f64::consts::TAU));
                }
            }
        }
        let mut out = vec![0f32; w * h];
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let (px, py) = ((x as f64 + 0.5) * s[0], (y as f64 + 0.5) * s[1]);
                let mut v = 100.0;
                for (q, a, ph) in &waves {
                    v += a * (std::f64::consts::TAU * (q[0] * px + q[1] * py) + ph).cos();
                }
                *o = v as f32;
            }
        });
        if noise > 0.0 {
            for o in out.iter_mut() {
                *o += (noise * rng.gauss()) as f32;
            }
        }
        out
    }

    fn map_of(d: &[f32], w: usize, h: usize, s: [f64; 2]) -> FftMap {
        FftMap::from_image(d, w, h, &Scale { x: s[0], y: s[1], unit: "nm".into() }, FftOptions::default(), &Stop::never()).unwrap()
    }

    fn one(kind: LatticeKind, spots: Vec<[f64; 2]>) -> Seed {
        Seed::new(kind, spots)
    }

    #[test]
    fn a_click_snaps_to_the_spot_between_pixels() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 13.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 2, 0.5, 5);
        let m = map_of(&d, w, h, s);
        let off = [g[1][0] + 0.15, g[1][1] - 0.1];
        let p = m.snap(off, 3.0, 3.0).unwrap();
        assert!((p.freq[0] - g[1][0]).hypot(p.freq[1] - g[1][1]) < 0.01, "{p:?}");
        // Nothing but noise in reach, and never the centre.
        assert!(m.snap([0.5 * (g[0][0] + g[1][0]) * 0.7, 0.0], 0.8, 10.0).is_none());
        assert!(m.snap([0.0, 0.0], 1.0, 3.0).is_none());
    }

    #[test]
    fn lattices_are_found_without_a_starting_spot() {
        // Two twisted lattices.
        let (w, h, s) = (640, 640, [0.02, 0.02]);
        let (ga, gb) = (hex(WS2, 11.0), hex(WS2, 18.3));
        let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 7.0)], 3, 0.5, 31);
        let m = map_of(&d, w, h, s);
        let t = std::time::Instant::now();
        let found = find_lattices(&m, 2);
        println!("two lattices: {} found in {:.0} ms", found.len(), t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(found.len(), 2);
        for f in &found {
            assert!((f.cell.a - WS2).abs() < 3e-4, "{:?}", f.cell);
        }
        let tw = twist(&found[0], &found[1]);
        assert!((tw.angle_deg - 7.3).abs() < 0.1, "{tw:?}");
        // One lattice: one found.
        let d = image(512, 512, s, &[(hex(WS2, 4.0), LatticeKind::Hexagonal, 10.0)], 3, 0.5, 7);
        let found = find_lattices(&map_of(&d, 512, 512, s), 2);
        assert_eq!(found.len(), 1, "{:?}", found.iter().map(|f| f.cell).collect::<Vec<_>>());
        // A rectangular lattice is found as one.
        let g: Basis = [[1.0 / 0.4, 0.0], [0.0, 1.0 / 0.55]];
        let d = image(512, 512, s, &[(g, LatticeKind::Rectangular, 10.0)], 3, 0.5, 9);
        let found = find_lattices(&map_of(&d, 512, 512, s), 1);
        assert_eq!(found.len(), 1);
        assert!((found[0].cell.a - 0.4).abs() < 2e-3 || (found[0].cell.b - 0.4).abs() < 2e-3, "{:?}", found[0].cell);
        // Noise alone: nothing.
        let d = image(512, 512, s, &[], 0, 1.0, 3);
        assert!(find_lattices(&map_of(&d, 512, 512, s), 2).is_empty());
            // Two twisted lattices.
        {
            let (w, h, s) = (640, 640, [0.02, 0.02]);
            let (ga, gb) = (hex(WS2, 11.0), hex(WS2, 18.3));
            let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 7.0)], 3, 0.5, 31);
            let m = map_of(&d, w, h, s);
            let seeds = [one(LatticeKind::Hexagonal, vec![ga[0]]), one(LatticeKind::Hexagonal, vec![gb[0]])];
            let r = fit_lattices(&m, &seeds, &FitOptions::default());
            let (a, b) = (r.fits[0].as_ref().unwrap(), r.fits[1].as_ref().unwrap());
            for f in [a, b] {
                assert!((f.cell.a - WS2).abs() < 3e-4, "{:?}", f.cell);
                assert!(f.quality.used >= 9, "{:?}", f.quality);
            }
            // Each lattice's (1 0) is its own spot.
            let spot = |f: &LatticeFit| f.reflections.iter().find(|x| (x.h, x.k) == (1, 0)).unwrap().measured.unwrap();
            let (pa, pb) = (spot(a), spot(b));
            assert!((pa[0] - ga[0][0]).hypot(pa[1] - ga[0][1]) < 0.02);
            assert!((pb[0] - gb[0][0]).hypot(pb[1] - gb[0][1]) < 0.02);
            let (i, j, t) = r.twists[0];
            assert_eq!((i, j), (0, 1));
            assert!((t.angle_deg - 7.3).abs() < 0.05, "{t:?}");
            // y runs down the image, so a turn of +7.3 in array terms is clockwise on screen.
            assert!((t.signed_deg + 7.3).abs() < 0.05, "{t:?}");
            assert!(t.err_deg < 0.1 && t.period_deg == 60.0, "{t:?}");
    
        }
    }

    #[test]
    fn a_lattices_spots_go_out_by_shells() {
        let g = hex(WS2, 0.0);
        let one = lattice_spots(LatticeKind::Hexagonal, g, 1, [100.0, 100.0]);
        assert_eq!(one.len(), 3, "one of each mirror pair of the six");
        assert_eq!(lattice_spots(LatticeKind::Hexagonal, g, 2, [100.0, 100.0]).len(), 9);
        assert_eq!(lattice_spots(LatticeKind::Rectangular, [[1.0, 0.0], [0.0, 2.0]], 1, [100.0, 100.0]).len(), 4);
        // Cut off at the edge of the FFT.
        assert!(lattice_spots(LatticeKind::Hexagonal, g, 3, [4.0, 4.0]).iter().all(|(_, _, q)| q[0].abs() < 4.0 && q[1].abs() < 4.0));
    }

    #[test]
    fn the_moire_of_two_twisted_lattices() {
        let (a, b) = (hex(WS2, 10.0), hex(WS2, 12.0));
        let m = moire(a, b);
        // Two equal lattices twisted by theta give a moire of period a / (2 sin(theta / 2)).
        let want = WS2 / (2.0 * (1f64.to_radians()).sin());
        let side = 2.0 / (3f64.sqrt() * len(m[0]));
        assert!((side - want).abs() / want < 1e-6, "{side} {want}");
        assert!((between(m[0], m[1]) - 60.0).abs() < 1e-6);
        // However b's basis is labelled.
        let b2 = [[-b[1][0], -b[1][1]], [b[0][0] - b[1][0], b[0][1] - b[1][1]]];
        let m2 = moire(a, b2);
        assert!((len(m2[0]) - len(m[0])).abs() < 1e-9);
    }

    #[test]
    fn hexagonal_lattice_with_known_spacing() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 17.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 11);
        let f = fit_lattice(&map_of(&d, w, h, s), &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
        assert!((f.cell.a - WS2).abs() < 2e-4 && (f.cell.b - WS2).abs() < 2e-4, "{:?}", f.cell);
        assert!((f.cell.gamma_deg - 120.0).abs() < 0.1, "{:?}", f.cell);
        assert_eq!(f.quality.verdict, Verdict::Good, "{:?}", f.quality);
        assert!(f.quality.used >= 9, "{:?}", f.quality);
        // Labels: the right spot gets the right (h k) and spacing.
        let r = f.reflections.iter().find(|r| (r.h, r.k) == (1, 1)).unwrap();
        assert_eq!(r.status, SpotStatus::Used);
        assert!((r.d - WS2 / 2.0).abs() < 2e-4);
        let m = r.measured.unwrap();
        let want = point(&g, 1, 1);
        assert!((m[0] - want[0]).hypot(m[1] - want[1]) < 0.01);
        let r10 = f.reflections.iter().find(|r| (r.h, r.k) == (1, 0)).unwrap();
        assert!((r10.d - WS2 * 3f64.sqrt() / 2.0).abs() < 3e-4);
        assert!((f.orientation_deg - (-17f64).rem_euclid(60.0)).abs() < 0.05, "{}", f.orientation_deg);
    }

    #[test]
    fn a_rough_start_still_finds_the_right_spots() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 8.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 4, 0.5, 5);
        let m = map_of(&d, w, h, s);
        for (scale, turn) in [(1.03, 0.0), (0.97, 0.0), (1.0, 2.0), (1.0, -2.0), (1.02, 1.2)] {
            let start = rotated([g[0][0] * scale, g[0][1] * scale], turn);
            let f = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![start]), &FitOptions::default()).unwrap();
            assert!((f.cell.a - WS2).abs() < 3e-4, "{scale} {turn}: {:?}", f.cell);
            assert!(f.quality.used >= 12, "{scale} {turn}: {:?}", f.quality);
        }
    }

    #[test]
    fn rectangular_and_oblique_lattices() {
        let (w, h, s) = (480, 512, [0.025, 0.025]);
        let (a, b) = (0.41, 0.57);
        let g = [rotated([1.0 / a, 0.0], 23.0), rotated([0.0, 1.0 / b], 23.0)];
        let d = image(w, h, s, &[(g, LatticeKind::Rectangular, 10.0)], 3, 0.5, 3);
        let m = map_of(&d, w, h, s);
        let f = fit_lattice(&m, &one(LatticeKind::Rectangular, vec![g[0], g[1]]), &FitOptions::default()).unwrap();
        assert!((f.cell.a - a).abs() < 5e-4 && (f.cell.b - b).abs() < 5e-4, "{:?}", f.cell);
        assert!((f.cell.gamma_deg - 90.0).abs() < 0.15);
        let c = fit_lattice(&m, &one(LatticeKind::Rectangular, vec![g[0], g[1]]), &FitOptions { constrain: true, ..Default::default() }).unwrap();
        assert!(c.constrained && (c.cell.gamma_deg - 90.0).abs() < 1e-6, "{:?}", c.cell);

        let g = [rotated([2.6, 0.0], 5.0), rotated([1.1, 2.1], 5.0)];
        let d = image(w, h, s, &[(g, LatticeKind::Oblique, 10.0)], 3, 0.5, 9);
        let m = map_of(&d, w, h, s);
        let f = fit_lattice(&m, &one(LatticeKind::Oblique, vec![g[0], g[1]]), &FitOptions::default()).unwrap();
        // The fit reports the shortest equivalent basis.
        let [ta, tb, tg] = cell_values(&reduce(g[0], g[1]));
        assert!((f.cell.a - ta).abs() < 1e-3 && (f.cell.b - tb).abs() < 1e-3 && (f.cell.gamma_deg - tg).abs() < 0.2, "{:?} vs {ta} {tb} {tg}", f.cell);
    }

    #[test]
    fn distortion_is_measured_and_a_perfect_hexagon_shows_none() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 12.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.3, 21);
        let f = fit_lattice(&map_of(&d, w, h, s), &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
        let p = f.departure.unwrap();
        assert!(p.anisotropy_percent < 0.15, "{p:?}");

        // Stretch reciprocal space by 2% along x.
        let t = |v: [f64; 2]| [v[0] * 1.02, v[1]];
        let bent = [t(g[0]), t(g[1])];
        let d = image(w, h, s, &[(bent, LatticeKind::Oblique, 10.0)], 3, 0.3, 21);
        let m = map_of(&d, w, h, s);
        let f = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![bent[0]]), &FitOptions::default()).unwrap();
        let q = f.departure.unwrap();
        assert!((q.anisotropy_percent - 2.0).abs() < 0.2, "{q:?}");
        assert!(q.axis_deg < 8.0 || q.axis_deg > 172.0, "{q:?}");
        assert!(q.rms_px_if_perfect > 3.0 * f.quality.rms_px, "{q:?} {:?}", f.quality);
        // Forced to be perfect, it is a worse fit, and it says so.
        let c = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![bent[0]]), &FitOptions { constrain: true, ..Default::default() }).unwrap();
        assert!((c.cell.a - c.cell.b).abs() < 1e-9 && (c.cell.gamma_deg - 120.0).abs() < 1e-6);
        assert!(c.quality.rms_px > 3.0 * f.quality.rms_px);
    }

    #[test]
    fn stated_uncertainty_is_realistic_under_noise() {
        let (w, h, s) = (384, 384, [0.02, 0.02]);
        let g = hex(WS2, 27.0);
        let mut z = Vec::new();
        for seed in 0..12u64 {
            let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 3.0)], 3, 6.0, 1000 + seed * 77);
            let m = map_of(&d, w, h, s);
            let Ok(f) = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()) else { continue };
            z.push((f.cell.a - WS2) / f.cell.a_err);
        }
        assert!(z.len() >= 10, "{z:?}");
        // A few standard errors at most, for every noise pattern.
        assert!(z.iter().all(|v| v.abs() < 4.0), "{z:?}");
        // And not hopelessly cautious either.
        let rms = (z.iter().map(|v| v * v).sum::<f64>() / z.len() as f64).sqrt();
        assert!(rms > 0.15, "{rms} {z:?}");
    }

    #[test]
    fn a_small_twist_with_overlapping_low_orders() {
        // At 1.7 degrees the first-order spots overlap and the higher orders are resolved.
        let (w, h, s) = (1024, 1024, [0.0123, 0.0123]);
        let (ga, gb) = (hex(WS2, 20.0), hex(WS2, 21.7));
        let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 9.0)], 4, 0.5, 131);
        let m = map_of(&d, w, h, s);
        let seeds = [
            Seed::indexed(LatticeKind::Hexagonal, (point(&ga, 2, -1), (2, -1)), (point(&ga, 1, 1), (1, 1))),
            Seed::indexed(LatticeKind::Hexagonal, (point(&gb, 2, -1), (2, -1)), (point(&gb, 1, 1), (1, 1))),
        ];
        let r = fit_lattices(&m, &seeds, &FitOptions::default());
        let (a, b) = (r.fits[0].as_ref().unwrap(), r.fits[1].as_ref().unwrap());
        assert!(a.reflections.iter().any(|x| (x.h, x.k) == (1, 0) && x.status == SpotStatus::Shared), "{:?}", a.quality);
        for f in [a, b] {
            assert!((f.cell.a - WS2).abs() < 3e-4 && (f.cell.b - WS2).abs() < 3e-4, "{:?}", f.cell);
        }
        assert!((r.twists[0].2.angle_deg - 1.7).abs() < 0.03, "{:?}", r.twists);
    }

    #[test]
    fn a_shared_distortion_does_not_change_the_twist() {
        let (w, h, s) = (800, 800, [0.0123, 0.0123]);
        let bend = |v: [f64; 2]| [1.03 * v[0] + 0.012 * v[1], 0.985 * v[1]];
        let warp = |g: Basis| [bend(g[0]), bend(g[1])];
        let (ga, gb) = (warp(hex(WS2, 10.0)), warp(hex(WS2, 17.3)));
        let d = image(w, h, s, &[(ga, LatticeKind::Oblique, 10.0), (gb, LatticeKind::Oblique, 8.0)], 3, 0.4, 151);
        let m = map_of(&d, w, h, s);
        let r = fit_lattices(&m, &[one(LatticeKind::Hexagonal, vec![ga[0]]), one(LatticeKind::Hexagonal, vec![gb[0]])], &FitOptions::default());
        assert!(r.fits.iter().all(|f| f.is_ok()), "{:?}", r.fits.iter().map(|f| f.as_ref().err().map(|e| e.reason.clone())).collect::<Vec<_>>());
        let t = r.twists[0].2;
        assert!((t.angle_deg - 7.3).abs() < 0.03, "{t:?}");
        // The direct difference of directions is measurably off under this distortion.
        let (a, b) = (r.fits[0].as_ref().unwrap(), r.fits[1].as_ref().unwrap());
        let naive = (b.orientation_deg - a.orientation_deg).abs();
        assert!((naive - 7.3).abs() > (t.angle_deg - 7.3).abs(), "{naive} against {t:?}");
    }

    #[test]
    fn rotation_between_bases() {
        let a = hex(WS2, 11.0);
        for turn in [-25.0, -7.3, 0.0, 1.5, 29.0] {
            let b = hex(WS2, 11.0 + turn);
            assert!((rotation_between(&a, &b).unwrap() - turn).abs() < 1e-6, "{turn}");
            assert!((smallest_rotation(LatticeKind::Hexagonal, &a, &hex(WS2, 11.0 + turn + 120.0)).unwrap() - turn).abs() < 1e-6, "{turn}");
        }
        // Described with the opposite hand, it is the same lattice.
        let b = hex(WS2, 16.0);
        let flipped = [b[1], b[0]];
        assert!((smallest_rotation(LatticeKind::Hexagonal, &a, &flipped).unwrap() - 5.0).abs() < 1e-6);
    }

    #[test]
    fn equal_area_spacing_ignores_a_stretch_and_squeeze() {
        let g = hex(WS2, 9.0);
        assert!((equal_area_a(&g) - WS2).abs() < 1e-9);
        let bent = [[g[0][0] * 1.02, g[0][1] / 1.02], [g[1][0] * 1.02, g[1][1] / 1.02]];
        assert!((equal_area_a(&bent) - WS2).abs() < 1e-9);
    }

    #[test]
    fn a_twist_is_no_better_than_its_fits() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 5.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 141);
        let m = map_of(&d, w, h, s);
        let good = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
        let mut poor = good.clone();
        poor.quality.verdict = Verdict::Poor;
        assert_eq!(twist(&good, &good).verdict, Verdict::Good);
        assert_eq!(twist(&good, &poor).verdict, Verdict::Poor);
    }

    #[test]
    fn twist_is_modulo_the_symmetry() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let (ga, gb) = (hex(WS2, 4.0), hex(WS2, 4.0 + 60.0 + 9.0));
        let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 8.0)], 2, 0.3, 41);
        let r = fit_lattices(&map_of(&d, w, h, s), &[one(LatticeKind::Hexagonal, vec![ga[0]]), one(LatticeKind::Hexagonal, vec![gb[0]])], &FitOptions::default());
        assert!(r.fits.iter().all(|f| f.is_ok()));
        assert!((r.twists[0].2.angle_deg - 9.0).abs() < 0.1, "{:?}", r.twists);
    }

    #[test]
    fn shared_spots_are_flagged_and_left_out() {
        // At 21.79 degrees, (2 1) of one lattice lies on (1 2) of the other.
        let (w, h, s) = (640, 640, [0.02, 0.02]);
        let angle = (13.0f64 / 14.0).acos().to_degrees();
        let (ga, gb) = (hex(WS2, 3.0), hex(WS2, 3.0 - angle));
        let d = image(w, h, s, &[(ga, LatticeKind::Hexagonal, 10.0), (gb, LatticeKind::Hexagonal, 10.0)], 3, 0.3, 51);
        let r = fit_lattices(&map_of(&d, w, h, s), &[one(LatticeKind::Hexagonal, vec![ga[0]]), one(LatticeKind::Hexagonal, vec![gb[0]])], &FitOptions::default());
        let (a, b) = (r.fits[0].as_ref().unwrap(), r.fits[1].as_ref().unwrap());
        let shared: Vec<_> = a.reflections.iter().filter(|x| x.status == SpotStatus::Shared).collect();
        assert!(!shared.is_empty(), "{:?}", a.quality);
        assert!(shared.iter().all(|x| x.shared_with == vec![1]));
        assert!(b.reflections.iter().any(|x| x.status == SpotStatus::Shared && x.shared_with == vec![0]));
        assert!(a.quality.notes.iter().any(|n| n.contains("coincide")));
        assert!((a.cell.a - WS2).abs() < 3e-4 && (b.cell.a - WS2).abs() < 3e-4);
        assert!((r.twists[0].2.angle_deg - angle).abs() < 0.08, "{:?}", r.twists);
    }

    #[test]
    fn noise_alone_is_not_a_lattice() {
        let (w, h, s) = (384, 384, [0.02, 0.02]);
        let mut rng = Rng(77);
        let d: Vec<f32> = (0..w * h).map(|_| (100.0 + 5.0 * rng.gauss()) as f32).collect();
        let m = map_of(&d, w, h, s);
        for deg in [0.0, 13.0, 37.0] {
            let g = hex(WS2, deg);
            match fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()) {
                Err(e) => {
                    assert!(e.accepted < MIN_SPOTS, "{e:?}");
                    assert!(e.reason.contains("needed") || e.reason.contains("line"), "{}", e.reason);
                }
                Ok(f) => assert_ne!(f.quality.verdict, Verdict::Good, "{:?}", f.quality),
            }
        }
    }

    #[test]
    fn a_seed_off_the_lattice_is_not_called_good() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 0.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 61);
        let m = map_of(&d, w, h, s);
        let wrong = rotated([g[0][0] * 1.25, g[0][1] * 1.25], 30.0);
        if let Ok(f) = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![wrong]), &FitOptions::default()) {
            assert_ne!(f.quality.verdict, Verdict::Good, "{:?}", f.quality);
        }
    }

    #[test]
    fn second_order_spots_chosen_as_first_are_flagged() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 6.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.3, 71);
        let m = map_of(&d, w, h, s);
        // (1 1) taken for (1 0): a lattice sqrt(3) too small, on real spots.
        let f = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![point(&g, 1, 1)]), &FitOptions::default()).unwrap();
        assert_ne!(f.quality.verdict, Verdict::Good, "{:?}", f.quality);
        assert!(f.quality.notes.iter().any(|n| n.contains("finer")), "{:?}", f.quality.notes);
    }

    #[test]
    fn two_starting_spots_from_different_shells() {
        let g = hex(WS2, 14.0);
        let b = start_basis(&one(LatticeKind::Hexagonal, vec![point(&g, 1, 0), point(&g, 1, 1)])).unwrap();
        assert!((len(b[0]) - len(g[0])).abs() < 1e-6 && (between(b[0], b[1]) - 60.0).abs() < 1e-6, "{b:?}");
        assert!(start_basis(&one(LatticeKind::Hexagonal, vec![[1.0, 0.0], [2.0, 0.0]])).is_err());
        assert!(start_basis(&one(LatticeKind::Hexagonal, vec![[1.0, 0.0], [0.0, 1.73]])).is_ok());
        assert!(start_basis(&one(LatticeKind::Rectangular, vec![[1.0, 0.0]])).is_err());
        assert!(start_basis(&one(LatticeKind::Rectangular, vec![[1.0, 0.0], [1.0, 1.0]])).is_err());
        assert!(start_basis(&one(LatticeKind::Oblique, vec![[1.0, 0.0], [2.0, 0.0]])).is_err());
        assert!(start_basis(&one(LatticeKind::Hexagonal, vec![[0.0, 0.0]])).is_err());
        // Spots with known labels give the basis directly.
        let b = start_basis(&Seed::indexed(LatticeKind::Hexagonal, (point(&g, 2, -1), (2, -1)), (point(&g, 1, 1), (1, 1)))).unwrap();
        assert!((b[0][0] - g[0][0]).abs() < 1e-9 && (b[1][1] - g[1][1]).abs() < 1e-9, "{b:?}");
        assert!(start_basis(&Seed::indexed(LatticeKind::Hexagonal, ([1.0, 0.0], (1, 1)), ([2.0, 1.0], (2, 2)))).is_err());
    }

    #[test]
    fn non_square_images_pixels_and_fft_options() {
        // Non-square image, and x and y pixels of different size.
        let (w, h, s) = (640, 400, [0.018, 0.024]);
        let g = hex(WS2, 33.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.4, 81);
        let scale = Scale { x: s[0], y: s[1], unit: "nm".into() };
        for (window, padding) in [(Window::Hann, Padding::Double), (Window::Hann, Padding::None), (Window::Hann, Padding::Quadruple), (Window::Blackman, Padding::Double)] {
            let m = FftMap::from_image(&d, w, h, &scale, FftOptions { window, padding }, &Stop::never()).unwrap();
            let f = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
            assert!((f.cell.a - WS2).abs() < 6e-4 && (f.cell.b - WS2).abs() < 6e-4, "{window:?} {padding:?} {:?}", f.cell);
            assert!((f.cell.gamma_deg - 120.0).abs() < 0.25, "{window:?} {padding:?} {:?}", f.cell);
        }
    }

    #[test]
    fn the_mirror_spot_gives_the_same_lattice() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 19.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 91);
        let m = map_of(&d, w, h, s);
        let a = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
        let b = fit_lattice(&m, &one(LatticeKind::Hexagonal, vec![[-g[0][0], -g[0][1]]]), &FitOptions::default()).unwrap();
        assert!((a.cell.a - b.cell.a).abs() < 1e-5, "{:?} {:?}", a.cell, b.cell);
        assert!((a.orientation_deg - b.orientation_deg).abs() < 1e-3);
    }

    #[test]
    fn from_a_magnitude_picture() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 2.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 3, 0.5, 101);
        let m = map_of(&d, w, h, s);
        let mag: Vec<f32> = m.power.iter().map(|p| p.sqrt()).collect();
        let again = FftMap::from_magnitude(&mag, m.nx, m.ny, m.df, m.lobe, "nm").unwrap();
        let f = fit_lattice(&again, &one(LatticeKind::Hexagonal, vec![g[0]]), &FitOptions::default()).unwrap();
        assert!((f.cell.a - WS2).abs() < 3e-4, "{:?}", f.cell);
        assert!(FftMap::from_magnitude(&mag, m.nx, m.ny - 1, m.df, m.lobe, "nm").is_err());
    }

    #[test]
    fn strongest_spots_are_offered_once_each() {
        let (w, h, s) = (512, 512, [0.02, 0.02]);
        let g = hex(WS2, 10.0);
        let d = image(w, h, s, &[(g, LatticeKind::Hexagonal, 10.0)], 2, 0.5, 111);
        let m = map_of(&d, w, h, s);
        let first = 1.0 / (WS2 * 3f64.sqrt() / 2.0);
        let p = m.strongest(first * 0.9, first * 1.1, 8);
        assert_eq!(p.len(), 3, "{p:?}");
        for x in &p {
            assert!((x.d - WS2 * 3f64.sqrt() / 2.0).abs() < 1e-3, "{x:?}");
        }
    }
}
