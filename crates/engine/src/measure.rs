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
    match unit.trim() {
        "m" => Some(1e9),
        "mm" => Some(1e6),
        "µm" | "μm" | "um" => Some(1e3),
        "nm" => Some(1.0),
        "\u{C5}" | "\u{212B}" | "A" | "angstrom" => Some(0.1),
        "pm" => Some(1e-3),
        _ => None,
    }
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
    rustfft::FftPlanner::new().plan_fft_forward(n).process(&mut w);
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
mod tests {
    use super::*;
    use crate::reader::Cal;

    /// The image used for the reference numbers below.
    fn test_image() -> (Vec<f32>, usize, usize) {
        let (w, h) = (64, 48);
        let mut d = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f64, y as f64);
                d.push((100.0 + 0.7 * fx - 0.4 * fy + 20.0 * (fx * 0.37).sin() * (fy * 0.23).cos() + 5.0 * (fx * fy * 0.011).sin()) as f32);
            }
        }
        (d, w, h)
    }

    // Worked out by the Python app's own sampling code (SciPy map_coordinates, order 1, mode
    // nearest; gaussian_filter1d). Each case: line, width, smoothing, samples, and the values
    // at the start, 1/4, 1/2, 3/4 and end.
    const CASES: [([f64; 4], usize, f64, usize, [f64; 5]); 5] = [
        ([3.5, 4.5, 40.25, 31.75], 1, 0.0, 47, [112.010735, 122.759880, 91.792999, 101.203781, 129.867645]),
        ([10.2, 40.1, 55.7, 7.3], 5, 0.0, 57, [94.962090, 116.385849, 112.495010, 135.814163, 133.098663]),
        ([2.0, 2.0, 60.0, 2.0], 3, 1.5, 59, [113.853470, 103.430641, 108.202675, 120.302956, 148.246048]),
        ([20.3, 5.1, 22.9, 44.6], 8, 2.5, 41, [117.987366, 97.417770, 111.683846, 104.001350, 85.757385]),
        ([-6.0, 10.0, 30.0, 52.0], 4, 1.0, 56, [96.069557, 95.362267, 80.973671, 79.931725, 107.468254]),
    ];

    #[test]
    fn profile_matches_the_python_app() {
        let (d, w, h) = test_image();
        for (l, width, s, n, want) in CASES {
            let r = ProfileRequest { width, smooth: s, outside: Outside::Edge, ..ProfileRequest::new([l[0], l[1]], [l[2], l[3]]) };
            let p = line_profile(&d, w, h, &Scale::pixels(), &r).unwrap();
            assert_eq!(p.value.len(), n);
            let got = [p.value[0], p.value[n / 4], p.value[n / 2], p.value[3 * n / 4], p.value[n - 1]];
            for (a, b) in got.iter().zip(want) {
                // Python holds these in 32 bits.
                assert!((a - b).abs() < 2e-4, "{l:?}: {a} against {b}");
            }
        }
    }

    #[test]
    fn profile_of_a_ramp_is_exact_and_calibrated() {
        let (w, h) = (20, 10);
        let d: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (2 * x + 3 * y) as f32)).collect();
        let p = line_profile(&d, w, h, &Scale::square(0.5, "nm"), &ProfileRequest { width: 3, ..ProfileRequest::new([2.5, 4.5], [12.5, 4.5]) }).unwrap();
        assert_eq!(p.value.len(), 11);
        assert_eq!(p.unit, "nm");
        assert!((p.length - 5.0).abs() < 1e-12);
        assert!((p.position[10] - 5.0).abs() < 1e-12);
        for (i, v) in p.value.iter().enumerate() {
            assert!((v - (4.0 + 2.0 * i as f64 + 12.0)).abs() < 1e-9, "{i} {v}");
        }
        assert_eq!(p.angle_deg, Some(0.0));
    }

    #[test]
    fn bicubic_is_exact_on_a_ramp_and_passes_through_pixels() {
        let (w, h) = (20, 20);
        let d: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (x + 2 * y) as f32)).collect();
        assert!((bicubic(&d, w, h, 7.3, 9.6) - (7.3 + 19.2)).abs() < 1e-6);
        let (t, w2, h2) = test_image();
        assert!((bicubic(&t, w2, h2, 11.0, 13.0) - t[13 * w2 + 11] as f64).abs() < 1e-5);
    }

    #[test]
    fn lines_off_the_image() {
        let d = vec![5f32; 100];
        // Partly off: blank there, real on the image.
        let p = line_profile(&d, 10, 10, &Scale::pixels(), &ProfileRequest::new([-5.0, 5.0], [5.0, 5.0])).unwrap();
        assert!(p.value[0].is_nan());
        assert_eq!(p.lines_used[0], 0);
        assert_eq!(*p.value.last().unwrap(), 5.0);
        assert_eq!(p.value.iter().filter(|v| v.is_nan()).count(), 5);
        // Wholly off: all blank, and no error.
        let p = line_profile(&d, 10, 10, &Scale::pixels(), &ProfileRequest::new([-20.0, -20.0], [-10.0, -10.0])).unwrap();
        assert!(p.value.iter().all(|v| v.is_nan()));
        // Repeating the edge, as Python does.
        let r = ProfileRequest { outside: Outside::Edge, ..ProfileRequest::new([-20.0, -20.0], [-10.0, -10.0]) };
        assert!(line_profile(&d, 10, 10, &Scale::pixels(), &r).unwrap().value.iter().all(|v| *v == 5.0));
        // Part of the width off the image: only the lines on it are averaged.
        let g: Vec<f32> = (0..100).map(|i| (i / 10) as f32).collect();
        let r = ProfileRequest { width: 5, ..ProfileRequest::new([2.0, 0.5], [8.0, 0.5]) };
        let p = line_profile(&g, 10, 10, &Scale::pixels(), &r).unwrap();
        assert_eq!(p.lines_used[0], 3);
        assert!((p.value[0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn degenerate_lines() {
        let d: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let s = Scale::square(2.0, "nm");
        let p = line_profile(&d, 10, 10, &s, &ProfileRequest { width: 7, smooth: 2.0, ..ProfileRequest::new([3.5, 2.5], [3.5, 2.5]) }).unwrap();
        assert_eq!((p.value.as_slice(), p.length, p.angle_deg), (&[23.0][..], 0.0, None));
        let off = line_profile(&d, 10, 10, &s, &ProfileRequest::new([-3.0, 2.5], [-3.0, 2.5])).unwrap();
        assert!(off.value[0].is_nan());
        assert_eq!(off.lines_used, vec![0]);
        // Shorter than a pixel: two samples.
        assert_eq!(line_profile(&d, 10, 10, &s, &ProfileRequest::new([3.5, 2.5], [3.6, 2.5])).unwrap().value.len(), 2);
        assert!(line_profile(&d, 10, 10, &s, &ProfileRequest::new([f64::NAN, 2.5], [3.6, 2.5])).is_err());
        assert!(line_profile(&d, 10, 10, &s, &ProfileRequest::new([-1e12, 0.0], [1e12, 0.0])).is_err());
        assert!(line_profile(&d, 10, 9, &s, &ProfileRequest::new([0.0, 0.0], [1.0, 0.0])).is_err());
        assert!(line_profile(&d, 10, 10, &Scale::square(0.0, "nm"), &ProfileRequest::new([0.0, 0.0], [1.0, 0.0])).is_err());
    }

    #[test]
    fn nan_pixels_do_not_spread() {
        let mut d = vec![4f32; 400];
        d[10 * 20 + 10] = f32::NAN;
        // Along the row of the NaN: only samples that touch it are lost.
        let p = line_profile(&d, 20, 20, &Scale::pixels(), &ProfileRequest::new([2.5, 10.5], [18.5, 10.5])).unwrap();
        assert_eq!(p.value.iter().filter(|v| v.is_nan()).count(), 1);
        // Averaged across a width, the other lines fill in.
        let r = ProfileRequest { width: 3, ..ProfileRequest::new([2.5, 10.5], [18.5, 10.5]) };
        let p = line_profile(&d, 20, 20, &Scale::pixels(), &r).unwrap();
        assert!(p.value.iter().all(|v| *v == 4.0));
        assert_eq!(p.lines_used[8], 2);
        // Smoothing keeps a blank blank, and leaves it out of its neighbours.
        let r = ProfileRequest { smooth: 2.0, ..ProfileRequest::new([2.5, 10.5], [18.5, 10.5]) };
        let p = line_profile(&d, 20, 20, &Scale::pixels(), &r).unwrap();
        assert!(p.value[8].is_nan());
        assert!(p.value.iter().filter(|v| !v.is_nan()).all(|v| (*v - 4.0).abs() < 1e-12));
    }

    #[test]
    fn different_x_and_y_pixel_sizes() {
        let s = Scale { x: 2.0, y: 0.5, unit: "nm".into() };
        assert!((distance([0.0, 0.0], [3.0, 8.0], &s) - 7.2111).abs() < 1e-3);
        // 4 pixels across and 16 down are the same distance, so the line runs at 45 degrees.
        assert!((direction_deg([0.0, 0.0], [4.0, -16.0], &s).unwrap() - 45.0).abs() < 1e-9);
        assert!((angle_at([0.0, 0.0], [4.0, 0.0], [0.0, 4.0], &s).unwrap() - 90.0).abs() < 1e-9);
        assert!((angle_at([0.0, 0.0], [4.0, 16.0], [4.0, -16.0], &s).unwrap() - 90.0).abs() < 1e-9);
        assert!((angle_between_lines([[0.0, 0.0], [4.0, 16.0]], [[9.0, 9.0], [13.0, -7.0]], &s).unwrap() - 90.0).abs() < 1e-9);
        assert_eq!(direction_deg([1.0, 1.0], [1.0, 1.0], &s), None);
        assert_eq!(angle_at([1.0, 1.0], [1.0, 1.0], [2.0, 2.0], &s), None);
        // Across the line is at right angles in nm: on this ramp in y only, a horizontal line in
        // nm has its width along y, so the average is still the centre value.
        let d: Vec<f32> = (0..30).flat_map(|y| (0..30).map(move |_| y as f32)).collect();
        let r = ProfileRequest { width: 5, ..ProfileRequest::new([5.0, 15.5], [25.0, 15.5]) };
        let p = line_profile(&d, 30, 30, &s, &r).unwrap();
        assert!(p.value.iter().all(|v| (*v - 15.0).abs() < 1e-9));
        assert!((p.length - 40.0).abs() < 1e-9);
    }

    #[test]
    fn scale_from_a_file() {
        let cal = |sx: f64, ux: &str, sy: f64, uy: &str| Calibration {
            x: Cal { scale: sx, offset: 0.0, unit: ux.into() },
            y: Cal { scale: sy, offset: 0.0, unit: uy.into() },
            frame: Cal::default(),
        };
        let s = Scale::from_calibration(&cal(4e-12, "m", 5e-12, "m"));
        assert!((s.x - 0.004).abs() < 1e-12 && (s.y - 0.005).abs() < 1e-12 && s.unit == "nm");
        assert_eq!(Scale::from_calibration(&cal(0.01, "nm", 0.02, "nm")), Scale { x: 0.01, y: 0.02, unit: "nm".into() });
        let s = Scale::from_calibration(&cal(1.0, "nm", 2.0, "Å"));
        assert!((s.y - 0.2).abs() < 1e-12 && s.unit == "nm");
        assert_eq!(Scale::from_calibration(&cal(1.0, "", 1.0, "")), Scale::pixels());
        assert_eq!(Scale::from_calibration(&cal(1.0, "nm", 1.0, "eV")), Scale::pixels());
        assert_eq!(Scale::from_calibration(&cal(0.0, "nm", 1.0, "nm")), Scale::pixels());
        assert!(!Scale::pixels().is_calibrated());
    }

    #[test]
    fn statistics() {
        let (d, w, h) = test_image();
        let s = stats(&d, w, h, None).unwrap();
        let n = (w * h) as f64;
        let mean = d.iter().map(|v| *v as f64).sum::<f64>() / n;
        let var = d.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n;
        assert_eq!(s.count, (w * h) as u64);
        assert!((s.mean.unwrap() - mean).abs() < 1e-9 && (s.std.unwrap() - var.sqrt()).abs() < 1e-9);
        assert_eq!(s.min.unwrap() as f32, d.iter().cloned().fold(f32::INFINITY, f32::min));
        assert_eq!(s.max.unwrap() as f32, d.iter().cloned().fold(f32::NEG_INFINITY, f32::max));

        // A rectangle reaching past the image is cut to it.
        let v: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let r = stats(&v, 4, 3, Some(Rect { x0: 2, y0: 1, x1: 9, y1: 9 })).unwrap();
        assert_eq!((r.count, r.mean, r.min, r.max), (4, Some(8.5), Some(6.0), Some(11.0)));
        assert!((r.std.unwrap() - 2.0615528).abs() < 1e-6);

        // NaN and infinity are counted separately.
        let v = [1.0, f32::NAN, 3.0, f32::INFINITY];
        let r = stats(&v, 2, 2, None).unwrap();
        assert_eq!((r.count, r.skipped, r.mean, r.std), (2, 2, Some(2.0), Some(1.0)));
        // Nothing to count.
        let r = stats(&[f32::NAN; 4], 2, 2, None).unwrap();
        assert_eq!((r.count, r.skipped, r.mean), (0, 4, None));
        let r = stats(&v, 2, 2, Some(Rect { x0: 5, y0: 0, x1: 9, y1: 2 })).unwrap();
        assert_eq!((r.count, r.skipped, r.min), (0, 0, None));
        assert!(stats(&v, 3, 2, None).is_err());
    }

    /// Timing on a 4k image. Run by hand: `cargo test --release -p browse_core measure_speed -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn measure_speed() {
        let (w, h) = (4096, 4096);
        let d: Vec<f32> = (0..w * h).map(|i| (i as f32 * 0.001).sin()).collect();
        let t = std::time::Instant::now();
        let s = stats(&d, w, h, None).unwrap();
        println!("statistics of 4096 x 4096: {:.1} ms ({} pixels)", t.elapsed().as_secs_f64() * 1e3, s.count);
        let r = ProfileRequest { width: 1, smooth: 0.0, ..ProfileRequest::new([3.0, 7.0], [4090.0, 4088.0]) };
        let t = std::time::Instant::now();
        let p = line_profile(&d, w, h, &Scale::pixels(), &r).unwrap();
        println!("corner-to-corner profile, width 1: {:.2} ms ({} samples)", t.elapsed().as_secs_f64() * 1e3, p.value.len());
        let r = ProfileRequest { width: 99, smooth: 3.0, ..r };
        let t = std::time::Instant::now();
        let p = line_profile(&d, w, h, &Scale::pixels(), &r).unwrap();
        println!("corner-to-corner profile, width 99, smoothed: {:.2} ms ({} samples)", t.elapsed().as_secs_f64() * 1e3, p.value.len());
    }

    #[test]
    fn statistics_of_a_shape_count_only_the_pixels_inside() {
        let (d, w, h) = test_image();
        let r = Rect { x0: 5, y0: 6, x1: 40, y1: 30 };
        assert_eq!(stats_where(&d, w, h, r, &|_, _| true).unwrap(), stats(&d, w, h, Some(r)).unwrap());
        // Every other column: half the pixels, and the mean of exactly those.
        let st = stats_where(&d, w, h, r, &|x, _| x % 2 == 0).unwrap();
        assert_eq!(st.count, 17 * 24);
        let mut sum = 0.0;
        for y in 6..30 {
            for x in (6..40).step_by(2) {
                sum += d[y * w + x] as f64;
            }
        }
        assert!((st.mean.unwrap() - sum / st.count as f64).abs() < 1e-6);
    }
}
