//! Measurements on an image: line profiles, distances, angles and statistics. No window code.
//!
//! Positions are image coordinates: pixel (column `j`, row `i`) covers `j..j + 1` by `i..i + 1`,
//! so its centre is at (`j + 0.5`, `i + 0.5`), and y increases down the image. Angles are
//! anticlockwise as seen on screen, from the image's horizontal.
//!
//! The profile uses the Python app's method by default (about one sample per pixel, bilinear,
//! parallel lines one pixel apart, Gaussian smoothing with reflected ends) and gives the same
//! numbers on lines inside the image. It differs in these ways:
//! - A sample off the image is blank (NaN) unless [`Outside::Edge`] is chosen. Python repeats
//!   the edge pixel, which shows data that isn't there.
//! - NaN pixels are left out of the averages. In Python they spread through the result.
//! - A line shorter than one pixel still gives a result. Python gives none.
//! - With different x and y pixel sizes, lengths and "perpendicular" are worked out in calibrated
//!   units. Python has a single pixel size.

use rayon::prelude::*;

use crate::reader::Calibration;

/// Size of a pixel in each direction.
#[derive(Clone, Debug, PartialEq)]
pub struct Scale {
    pub x: f64,
    pub y: f64,
    /// "px" when the image has no usable calibration.
    pub unit: String,
}

/// Nanometres in one of a length unit.
fn nm_per(unit: &str) -> Option<f64> {
    crate::nm_per_unit(unit)
}

impl Scale {
    /// No calibration: lengths are in pixels.
    pub fn pixels() -> Self {
        Scale { x: 1.0, y: 1.0, unit: "px".into() }
    }

    pub fn square(size: f64, unit: &str) -> Self {
        Scale { x: size, y: size, unit: unit.into() }
    }

    /// From what a file says. Lengths in metres become nanometres. Axes in two different length
    /// units are both converted to nanometres. Anything else unusable gives pixels.
    pub fn from_calibration(cal: &Calibration) -> Self {
        let good = |s: f64| s.is_finite() && s > 0.0;
        let (x, y) = (&cal.x, &cal.y);
        if !good(x.scale) || !good(y.scale) || x.unit.trim().is_empty() || y.unit.trim().is_empty() {
            return Scale::pixels();
        }
        if x.unit == y.unit && x.unit != "m" {
            return Scale { x: x.scale, y: y.scale, unit: x.unit.trim().to_string() };
        }
        match (nm_per(&x.unit), nm_per(&y.unit)) {
            (Some(a), Some(b)) => Scale { x: x.scale * a, y: y.scale * b, unit: "nm".into() },
            _ => Scale::pixels(),
        }
    }

    pub fn is_calibrated(&self) -> bool {
        self.unit != "px"
    }

    fn usable(&self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.x > 0.0 && self.y > 0.0
    }
}

/// Distance between two points, in the scale's unit.
pub fn distance(a: [f64; 2], b: [f64; 2], scale: &Scale) -> f64 {
    ((b[0] - a[0]) * scale.x).hypot((b[1] - a[1]) * scale.y)
}

/// Direction from `a` to `b`, anticlockwise from the image's horizontal, from -180 to 180
/// degrees. `None` for two identical points.
pub fn direction_deg(a: [f64; 2], b: [f64; 2], scale: &Scale) -> Option<f64> {
    let (dx, dy) = ((b[0] - a[0]) * scale.x, (b[1] - a[1]) * scale.y);
    (dx != 0.0 || dy != 0.0).then(|| (-dy).atan2(dx).to_degrees() + 0.0)
}

/// The angle between two lines, from 0 to 90 degrees. `None` if either has no length.
pub fn angle_between_lines(a: [[f64; 2]; 2], b: [[f64; 2]; 2], scale: &Scale) -> Option<f64> {
    let d = (direction_deg(a[0], a[1], scale)? - direction_deg(b[0], b[1], scale)?).abs() % 180.0;
    Some(d.min(180.0 - d))
}

/// The angle at `vertex` between the directions to `p` and `q`, from 0 to 180 degrees. `None` if
/// either point is at the vertex.
pub fn angle_at(vertex: [f64; 2], p: [f64; 2], q: [f64; 2], scale: &Scale) -> Option<f64> {
    let u = [(p[0] - vertex[0]) * scale.x, (p[1] - vertex[1]) * scale.y];
    let v = [(q[0] - vertex[0]) * scale.x, (q[1] - vertex[1]) * scale.y];
    if (u[0] == 0.0 && u[1] == 0.0) || (v[0] == 0.0 && v[1] == 0.0) {
        return None;
    }
    let cross = u[0] * v[1] - u[1] * v[0];
    let dot = u[0] * v[0] + u[1] * v[1];
    Some(cross.abs().atan2(dot).to_degrees())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Interpolation {
    /// Straight lines between pixels. The Python app's method.
    #[default]
    Bilinear,
    /// A smooth curve through the 4 x 4 nearest pixels (Catmull-Rom). Sharper peaks, and it can
    /// overshoot slightly next to a sharp edge.
    Bicubic,
}

/// What a sample off the image reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Outside {
    /// Blank (NaN), left out of the average across the width.
    #[default]
    Blank,
    /// The nearest edge pixel, as the Python app does.
    Edge,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProfileRequest {
    pub from: [f64; 2],
    pub to: [f64; 2],
    /// Parallel lines averaged, one pixel apart. 0 counts as 1.
    pub width: usize,
    /// Gaussian smoothing along the line: sigma in samples (about pixels). 0 is off.
    pub smooth: f64,
    pub interpolation: Interpolation,
    pub outside: Outside,
}

impl ProfileRequest {
    pub fn new(from: [f64; 2], to: [f64; 2]) -> Self {
        ProfileRequest { from, to, width: 1, smooth: 0.0, interpolation: Interpolation::Bilinear, outside: Outside::Blank }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    /// Distance along the line, in `unit`.
    pub position: Vec<f64>,
    /// NaN where nothing on the image contributes.
    pub value: Vec<f64>,
    /// How many of the parallel lines contributed to each sample.
    pub lines_used: Vec<u32>,
    pub length: f64,
    pub unit: String,
    /// Direction of the line, as [`direction_deg`]. `None` for a zero-length line.
    pub angle_deg: Option<f64>,
}

/// The longest profile worked out, in samples. A line this long is a mistake by the caller, and
/// would otherwise take all the memory.
pub const MAX_SAMPLES: usize = 1 << 20;

#[inline]
fn bilinear(d: &[f32], w: usize, h: usize, cx: f64, cy: f64) -> f64 {
    let (fx, fy) = (cx.clamp(0.0, (w - 1) as f64), cy.clamp(0.0, (h - 1) as f64));
    let (x0, y0) = (fx as usize, fy as usize);
    let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    // A corner with no weight must not bring in its NaN.
    let at = |x: usize, y: usize, g: f64| if g > 0.0 { d[y * w + x] as f64 * g } else { 0.0 };
    at(x0, y0, (1.0 - tx) * (1.0 - ty)) + at(x1, y0, tx * (1.0 - ty)) + at(x0, y1, (1.0 - tx) * ty) + at(x1, y1, tx * ty)
}

/// Catmull-Rom weights for the four samples around a position `t` of the way from the second to
/// the third.
#[inline]
fn cubic_weights(t: f64) -> [f64; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2]
}

#[inline]
fn bicubic(d: &[f32], w: usize, h: usize, cx: f64, cy: f64) -> f64 {
    let (fx, fy) = (cx.clamp(0.0, (w - 1) as f64), cy.clamp(0.0, (h - 1) as f64));
    let (x0, y0) = (fx.floor(), fy.floor());
    let (wx, wy) = (cubic_weights(fx - x0), cubic_weights(fy - y0));
    let (x0, y0) = (x0 as isize, y0 as isize);
    let mut sum = 0.0;
    for (j, gy) in wy.iter().enumerate() {
        if *gy == 0.0 {
            continue;
        }
        let y = (y0 + j as isize - 1).clamp(0, h as isize - 1) as usize;
        for (i, gx) in wx.iter().enumerate() {
            if *gx == 0.0 {
                continue;
            }
            let x = (x0 + i as isize - 1).clamp(0, w as isize - 1) as usize;
            sum += d[y * w + x] as f64 * gx * gy;
        }
    }
    sum
}

/// Smooth along the profile, with reflected ends, as `scipy.ndimage.gaussian_filter1d`. A NaN
/// sample stays NaN and is left out of its neighbours' averages.
fn smooth(v: &[f64], sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as usize;
    let mut k: Vec<f64> = (0..=radius).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp()).collect();
    let total = k[0] + 2.0 * k[1..].iter().sum::<f64>();
    k.iter_mut().for_each(|a| *a /= total);
    let n = v.len() as isize;
    // Reflected about the half-sample at each end: d c b a | a b c d | d c b a.
    let fold = |i: isize| -> usize {
        let m = i.rem_euclid(2 * n);
        (if m < n { m } else { 2 * n - 1 - m }) as usize
    };
    (0..n)
        .map(|i| {
            if v[i as usize].is_nan() {
                return f64::NAN;
            }
            let (mut sum, mut weight) = (k[0] * v[i as usize], k[0]);
            for (r, g) in k.iter().enumerate().skip(1) {
                for s in [v[fold(i - r as isize)], v[fold(i + r as isize)]] {
                    if !s.is_nan() {
                        sum += g * s;
                        weight += g;
                    }
                }
            }
            sum / weight
        })
        .collect()
}

/// The image's values along a line, averaged across its width.
pub fn line_profile(data: &[f32], w: usize, h: usize, scale: &Scale, req: &ProfileRequest) -> Result<Profile, String> {
    if w == 0 || h == 0 || data.len() != w * h {
        return Err("the image size does not match its data".into());
    }
    if !scale.usable() {
        return Err("the pixel size is not usable".into());
    }
    if req.from.iter().chain(&req.to).any(|v| !v.is_finite()) {
        return Err("the line's end points are not numbers".into());
    }
    let inside = |x: f64, y: f64| x >= 0.0 && y >= 0.0 && x <= w as f64 && y <= h as f64;
    let read = |x: f64, y: f64| -> f64 {
        if req.outside == Outside::Blank && !inside(x, y) {
            return f64::NAN;
        }
        match req.interpolation {
            Interpolation::Bilinear => bilinear(data, w, h, x - 0.5, y - 0.5),
            Interpolation::Bicubic => bicubic(data, w, h, x - 0.5, y - 0.5),
        }
    };
    let [x0, y0] = req.from;
    let (dx, dy) = (req.to[0] - x0, req.to[1] - y0);
    let length_px = dx.hypot(dy);
    let length = distance(req.from, req.to, scale);
    if length_px == 0.0 {
        let v = read(x0, y0);
        let used = u32::from(!v.is_nan());
        return Ok(Profile { position: vec![0.0], value: vec![v], lines_used: vec![used], length: 0.0, unit: scale.unit.clone(), angle_deg: None });
    }
    let rounded = length_px.round_ties_even();
    if rounded >= MAX_SAMPLES as f64 {
        return Err("the line is too long".into());
    }
    let ns = (rounded as usize + 1).max(2);
    let width = req.width.max(1);
    if width > MAX_SAMPLES / ns {
        return Err("the line is too long for this width".into());
    }
    // One step across the line, at right angles in calibrated units.
    let across = if width > 1 {
        let (rx, ry) = (dx * scale.x, dy * scale.y);
        let r = rx.hypot(ry);
        let step = (scale.x * scale.y).sqrt();
        [-ry / r * step / scale.x, rx / r * step / scale.y]
    } else {
        [0.0, 0.0]
    };
    let mid = (width as f64 - 1.0) / 2.0;
    let one = |i: usize| -> (f64, u32) {
        let t = i as f64 / (ns - 1) as f64;
        let (cx, cy) = (x0 + t * dx, y0 + t * dy);
        let (mut sum, mut used) = (0.0, 0u32);
        for l in 0..width {
            let o = l as f64 - mid;
            let v = read(cx + o * across[0], cy + o * across[1]);
            if !v.is_nan() {
                sum += v;
                used += 1;
            }
        }
        (if used > 0 { sum / used as f64 } else { f64::NAN }, used)
    };
    let done: Vec<(f64, u32)> = if ns * width > 1 << 15 { (0..ns).into_par_iter().with_min_len(64).map(one).collect() } else { (0..ns).map(one).collect() };
    let (mut value, lines_used): (Vec<f64>, Vec<u32>) = done.into_iter().unzip();
    if req.smooth > 0.0 && req.smooth.is_finite() {
        value = smooth(&value, req.smooth);
    }
    let position = (0..ns).map(|i| length * i as f64 / (ns - 1) as f64).collect();
    Ok(Profile { position, value, lines_used, length, unit: scale.unit.clone(), angle_deg: direction_deg(req.from, req.to, scale) })
}

/// A rectangle of pixels: columns `x0..x1`, rows `y0..y1`. It may reach past the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x0: isize,
    pub y0: isize,
    pub x1: isize,
    pub y1: isize,
}

/// Statistics of the pixels that are numbers. The standard deviation is the population one
/// (dividing by the count), as NumPy's default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    /// Pixels counted.
    pub count: u64,
    /// Pixels left out because they are NaN or infinite.
    pub skipped: u64,
    /// `None` when no pixel was counted.
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

/// Statistics of the image, or of the part of `rect` that is on it.
pub fn stats(data: &[f32], w: usize, h: usize, rect: Option<Rect>) -> Result<Stats, String> {
    if data.len() != w * h {
        return Err("the image size does not match its data".into());
    }
    let r = rect.unwrap_or(Rect { x0: 0, y0: 0, x1: w as isize, y1: h as isize });
    let (x0, x1) = (r.x0.clamp(0, w as isize) as usize, r.x1.clamp(0, w as isize) as usize);
    let (y0, y1) = (r.y0.clamp(0, h as isize) as usize, r.y1.clamp(0, h as isize) as usize);
    let empty = Stats { count: 0, skipped: 0, mean: None, std: None, min: None, max: None };
    if x1 <= x0 || y1 <= y0 {
        return Ok(empty);
    }
    let rows = data[y0 * w..y1 * w].par_chunks(w);
    // First pass: count, sum and range.
    let (count, sum, lo, hi) = rows
        .clone()
        .map(|row| {
            let (mut n, mut s, mut a, mut b) = (0u64, 0f64, f32::INFINITY, f32::NEG_INFINITY);
            for &v in &row[x0..x1] {
                if v.is_finite() {
                    n += 1;
                    s += v as f64;
                    a = a.min(v);
                    b = b.max(v);
                }
            }
            (n, s, a, b)
        })
        .reduce(|| (0, 0.0, f32::INFINITY, f32::NEG_INFINITY), |p, q| (p.0 + q.0, p.1 + q.1, p.2.min(q.2), p.3.max(q.3)));
    let skipped = ((x1 - x0) * (y1 - y0)) as u64 - count;
    if count == 0 {
        return Ok(Stats { skipped, ..empty });
    }
    let mean = sum / count as f64;
    // Second pass: squared differences from the mean, which stay accurate on a large offset.
    let sq: f64 = rows
        .map(|row| row[x0..x1].iter().filter(|v| v.is_finite()).map(|&v| (v as f64 - mean).powi(2)).sum::<f64>())
        .sum();
    Ok(Stats { count, skipped, mean: Some(mean), std: Some((sq / count as f64).sqrt()), min: Some(lo as f64), max: Some(hi as f64) })
}

/// Statistics of the pixels of `rect` (clipped to the image) for which `inside(x, y)` is true,
/// by pixel index: a circle, a polygon or any other shape within that box.
pub fn stats_where(data: &[f32], w: usize, h: usize, rect: Rect, inside: &(dyn Fn(usize, usize) -> bool + Sync)) -> Result<Stats, String> {
    if data.len() != w * h {
        return Err("the image size does not match its data".into());
    }
    let (x0, x1) = (rect.x0.clamp(0, w as isize) as usize, rect.x1.clamp(0, w as isize) as usize);
    let (y0, y1) = (rect.y0.clamp(0, h as isize) as usize, rect.y1.clamp(0, h as isize) as usize);
    let empty = Stats { count: 0, skipped: 0, mean: None, std: None, min: None, max: None };
    if x1 <= x0 || y1 <= y0 {
        return Ok(empty);
    }
    let rows = data[y0 * w..y1 * w].par_chunks(w).enumerate();
    let (count, skipped, sum, lo, hi) = rows
        .clone()
        .map(|(r, row)| {
            let y = y0 + r;
            let (mut n, mut bad, mut s, mut a, mut b) = (0u64, 0u64, 0f64, f32::INFINITY, f32::NEG_INFINITY);
            for (x, &v) in row.iter().enumerate().take(x1).skip(x0) {
                if !inside(x, y) {
                    continue;
                }
                if v.is_finite() {
                    n += 1;
                    s += v as f64;
                    a = a.min(v);
                    b = b.max(v);
                } else {
                    bad += 1;
                }
            }
            (n, bad, s, a, b)
        })
        .reduce(|| (0, 0, 0.0, f32::INFINITY, f32::NEG_INFINITY), |p, q| (p.0 + q.0, p.1 + q.1, p.2 + q.2, p.3.min(q.3), p.4.max(q.4)));
    if count == 0 {
        return Ok(Stats { skipped, ..empty });
    }
    let mean = sum / count as f64;
    let sq: f64 = rows
        .map(|(r, row)| {
            let y = y0 + r;
            row.iter().enumerate().take(x1).skip(x0).filter(|(x, v)| v.is_finite() && inside(*x, y)).map(|(_, &v)| (v as f64 - mean).powi(2)).sum::<f64>()
        })
        .sum();
    Ok(Stats { count, skipped, mean: Some(mean), std: Some((sq / count as f64).sqrt()), min: Some(lo as f64), max: Some(hi as f64) })
}

/// The period of the strongest wave along a profile, in its unit, and how many times it repeats
/// along the line: the highest peak of its power spectrum (mean taken off, Hann window) between
/// two repeats along the line and one every four samples, refined by a parabola through the log
/// of the peak and its neighbours. `None` for a profile too short or flat to have one. From one
/// FFT: a line across a 16k image takes well under a millisecond.
pub fn strongest_repeat(prof: &Profile) -> Option<(f64, f64)> {
    let v: Vec<f64> = prof.value.iter().copied().filter(|x| x.is_finite()).collect();
    let n = v.len();
    if n < 16 || prof.length <= 0.0 {
        return None;
    }
    let top = n / 4;
    if top < 3 {
        return None;
    }
    let mean = v.iter().sum::<f64>() / n as f64;
    let mut w: Vec<rustfft::num_complex::Complex<f64>> =
        v.iter().enumerate().map(|(i, x)| rustfft::num_complex::Complex::new((x - mean) * (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos()), 0.0)).collect();
    crate::fft::complex_plan_f64(n).process(&mut w);
    let p: Vec<f64> = (0..=top + 1).map(|k| if k >= 2 { w[k].norm_sqr() } else { 0.0 }).collect();
    let k = (2..=top).max_by(|a, b| p[*a].total_cmp(&p[*b]))?;
    if p[k] <= 0.0 {
        return None;
    }
    let (a, b, c) = (p[k - 1].max(1e-300).ln(), p[k].ln(), p[k + 1].max(1e-300).ln());
    let d = a - 2.0 * b + c;
    let shift = if d < 0.0 { (0.5 * (a - c) / d).clamp(-0.5, 0.5) } else { 0.0 };
    let cycles = k as f64 + shift;
    // `cycles` repeats fill n samples, one sample spacing apart.
    let step = if prof.position.len() > 1 { prof.position[1] - prof.position[0] } else { prof.length };
    Some((step * n as f64 / cycles, prof.length / (step * n as f64 / cycles)))
}


#[cfg(test)]
#[path = "measure_tests.rs"]
mod tests;
