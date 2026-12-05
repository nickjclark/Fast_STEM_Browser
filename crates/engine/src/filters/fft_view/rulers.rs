//! Spots, angles and fringes measured on the FFT.

use super::*;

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
