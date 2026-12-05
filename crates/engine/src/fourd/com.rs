//! Centre of mass (CoM) of each pattern over a detector's area, and its integral (iCoM).
//!
//! With the data held pixel by pixel, the CoM images are three detector images: the counts
//! weighted by each pixel's x position, by its y position, and not weighted. So they are as quick
//! as any detector, and follow it while it is dragged.
//!
//! The pattern's axes are turned against the scan's by the microscope (and may be mirrored); the
//! turn is found as the one that leaves the CoM field with the least curl, since a field that is
//! the gradient of a phase has none. The integrated image is that phase, from the field in
//! Fourier space.

use rayon::prelude::*;
use rustfft::num_complex::Complex;

use super::{Detector, Held};
use crate::fft;
use crate::task::Stop;

/// The CoM of each pattern, in full pattern pixels from the mean CoM over the scan, and the counts.
pub struct Com {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub sum: Vec<f32>,
}

/// The CoM over `region` (in held, binned pattern pixels).
pub fn com(held: &Held, region: &Detector) -> Com {
    com_while(held, region, &Stop::never()).expect("never stopped")
}

/// As [`com`], or an error once `stop` says so (a pass over full-size frames takes a second).
pub fn com_while(held: &Held, region: &Detector, stop: &Stop) -> Result<Com, String> {
    let w = held.det[1];
    let b = held.bin as f32;
    field(held, region, &|p| ((p % w) as f32 + 0.5) * b, &|p| ((p / w) as f32 + 0.5) * b, stop)
}

/// Differential phase contrast from four quadrants of `region` about `centre` (held pattern
/// pixels, pixel centres at +0.5): (right - left) / all and (bottom - top) / all, from the mean
/// over the scan. Turned and integrated like the centre of mass.
pub fn dpc(held: &Held, region: &Detector, centre: [f64; 2]) -> Com {
    dpc_while(held, region, centre, &Stop::never()).expect("never stopped")
}

/// As [`dpc`], or an error once `stop` says so.
pub fn dpc_while(held: &Held, region: &Detector, centre: [f64; 2], stop: &Stop) -> Result<Com, String> {
    let w = held.det[1];
    let side = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
    field(held, region, &|p| side((p % w) as f64 + 0.5 - centre[0]), &|p| side((p / w) as f64 + 0.5 - centre[1]), stop)
}

/// Each pattern's counts over `region` weighted by `fx` and by `fy` of the pixel, over its plain
/// counts there, less their means over the scan.
fn field(held: &Held, region: &Detector, fx: &dyn Fn(usize) -> f32, fy: &dyn Fn(usize) -> f32, stop: &Stop) -> Result<Com, String> {
    let weighted = |f: &dyn Fn(usize) -> f32| -> Vec<(u32, f32)> { region.pixels.iter().map(|(p, wt)| (*p, wt * f(*p as usize))).collect() };
    let xs = weighted(fx);
    let ys = weighted(fy);
    let n = held.scan[0] * held.scan[1];
    // The three images together: one pass over full-size frames.
    let mut imgs = held.images_while(&[&region.pixels, &xs, &ys], stop)?.into_iter();
    let (sum, mut x, mut y) = (imgs.next().unwrap(), imgs.next().unwrap(), imgs.next().unwrap());
    for i in 0..n {
        let s = sum[i];
        if s > 0.0 {
            x[i] /= s;
            y[i] /= s;
        } else {
            (x[i], y[i]) = (f32::NAN, f32::NAN);
        }
    }
    let centre = |v: &mut Vec<f32>| {
        let good: Vec<f64> = v.iter().filter(|a| a.is_finite()).map(|a| *a as f64).collect();
        let m = (good.iter().sum::<f64>() / good.len().max(1) as f64) as f32;
        for a in v.iter_mut() {
            *a = if a.is_finite() { *a - m } else { 0.0 };
        }
    };
    centre(&mut x);
    centre(&mut y);
    Ok(Com { x, y, sum })
}

/// The field turned by `deg` degrees (after swapping its axes if `flip`), into the scan's axes.
pub fn turned(x: &[f32], y: &[f32], deg: f64, flip: bool) -> (Vec<f32>, Vec<f32>) {
    let (s, c) = (deg.to_radians().sin() as f32, deg.to_radians().cos() as f32);
    x.iter()
        .zip(y)
        .map(|(a, b)| {
            let (a, b) = if flip { (*b, *a) } else { (*a, *b) };
            (c * a - s * b, s * a + c * b)
        })
        .unzip()
}

/// The field's curl, root mean square, from central differences on a `scan` grid.
pub fn curl(x: &[f32], y: &[f32], scan: [usize; 2]) -> f64 {
    let [h, w] = scan;
    if h < 3 || w < 3 {
        return 0.0;
    }
    let s: f64 = (1..h - 1)
        .into_par_iter()
        .map(|r| {
            (1..w - 1)
                .map(|c| {
                    let i = r * w + c;
                    let dyx = (y[i + 1] - y[i - 1]) as f64 * 0.5;
                    let dxy = (x[i + w] - x[i - w]) as f64 * 0.5;
                    (dyx - dxy).powi(2)
                })
                .sum::<f64>()
        })
        .sum();
    (s / ((h - 2) * (w - 2)) as f64).sqrt()
}

/// The turn (degrees, 0 to 180) and mirroring that leave the least curl. A turn and the same turn
/// plus 180 have the same curl and integrate to images of opposite sign.
///
/// Worked out in one pass, not by trying turns: with the field (a, b) turned by t, the curl at a
/// pixel is cos t A + sin t B, where A = db/dcol - da/drow and B = da/dcol + db/drow (the same
/// central differences as [`curl`]). Its sum of squares is P + u cos 2t + v sin 2t, smallest at
/// 2t = atan2(v, u) + 180 degrees.
pub fn best_turn(x: &[f32], y: &[f32], scan: [usize; 2]) -> (f64, bool) {
    let [h, w] = scan;
    if h < 3 || w < 3 {
        return (0.0, false);
    }
    // Sums of A^2, B^2 and AB, unmirrored and mirrored (a and b swapped).
    let sums = (1..h - 1)
        .into_par_iter()
        .map(|r| {
            let mut q = [0f64; 6];
            for c in 1..w - 1 {
                let i = r * w + c;
                let (xc, yc) = ((x[i + 1] - x[i - 1]) as f64 * 0.5, (y[i + 1] - y[i - 1]) as f64 * 0.5);
                let (xr, yr) = ((x[i + w] - x[i - w]) as f64 * 0.5, (y[i + w] - y[i - w]) as f64 * 0.5);
                let (a0, b0) = (yc - xr, xc + yr);
                let (a1, b1) = (xc - yr, yc + xr);
                q[0] += a0 * a0;
                q[1] += b0 * b0;
                q[2] += a0 * b0;
                q[3] += a1 * a1;
                q[4] += b1 * b1;
                q[5] += a1 * b1;
            }
            q
        })
        .reduce(|| [0f64; 6], |a, b| std::array::from_fn(|k| a[k] + b[k]));
    // The least sum of squares and the turn giving it, for one mirroring.
    let least = |p: f64, q: f64, r: f64| {
        let (u, v) = ((p - q) / 2.0, r);
        let amp = u.hypot(v);
        // No preferred turn (a field with no curl either way): none.
        let deg = if amp <= 1e-12 * (p + q).max(f64::MIN_POSITIVE) { 0.0 } else { ((v.atan2(u) + std::f64::consts::PI) / 2.0).to_degrees() };
        ((p + q) / 2.0 - amp, deg.rem_euclid(180.0))
    };
    let (plain, mirrored) = (least(sums[0], sums[1], sums[2]), least(sums[3], sums[4], sums[5]));
    if mirrored.0 < plain.0 { (mirrored.1, true) } else { (plain.1, false) }
}

/// The dark field's inner edge, in bright-disc radii: what [`half_turn`] compares with.
pub const DARK_FROM: f64 = 1.15;

/// How sure [`half_turn`] must be (its t value) to call the half turn settled.
pub const HALF_SURE: f64 = 3.0;

/// Which half turn is right: a turn and the same turn plus 180 degrees leave the same curl and
/// integrate to images of opposite sign, and only one has the specimen's potential positive. For
/// a thin specimen the centre of mass is the gradient of the potential blurred by the probe's
/// intensity, and the dark field (the share of the counts outside the bright disc) is the
/// scattering blurred by the same intensity, so the integrated centre of mass and the dark field
/// agree in sign at every spatial frequency, whatever the defocus (Varnavides et al. 2023 settle
/// the half turn by the phase being positive on the specimen). Both are band-passed (Gaussians of
/// 1 and 12 pixels) and compared in 4 x 4 blocks of the scan. Returns the t value of the blocks'
/// correlations: positive for `turn` (the field turned by it, as [`turned`]), negative for half a
/// turn on; within [`HALF_SURE`] of 0, not sure. `dark` is the reference image (one value per
/// scan position).
pub fn half_turn(x: &[f32], y: &[f32], dark: &[f32], scan: [usize; 2], turn: (f64, bool)) -> f64 {
    let [h, w] = scan;
    if h < 8 || w < 8 || dark.len() != h * w {
        return 0.0;
    }
    let (tx, ty) = turned(x, y, turn.0, turn.1);
    let phase = integrate(&tx, &ty, scan);
    let hi = 12f64.min(h.min(w) as f64 / 8.0).max(2.0);
    let band = |v: &[f32]| -> Vec<f64> {
        let mean = v.iter().map(|a| *a as f64).sum::<f64>() / v.len() as f64;
        let c: Vec<f64> = v.iter().map(|a| if a.is_finite() { *a as f64 - mean } else { 0.0 }).collect();
        let (a, b) = (blur(&c, h, w, 1.0), blur(&c, h, w, hi));
        a.iter().zip(&b).map(|(a, b)| a - b).collect()
    };
    let (p, d) = (band(&phase), band(dark));
    let k = if h.min(w) >= 32 { 4 } else { 2 };
    let corrs: Vec<f64> = (0..k * k).map(|b| {
        let (r0, r1, c0, c1) = ((b / k) * h / k, (b / k + 1) * h / k, (b % k) * w / k, (b % k + 1) * w / k);
        let mut s = [0f64; 5];
        for r in r0..r1 {
            for c in c0..c1 {
                let (u, v) = (p[r * w + c], d[r * w + c]);
                s[0] += u;
                s[1] += v;
                s[2] += u * u;
                s[3] += v * v;
                s[4] += u * v;
            }
        }
        let n = ((r1 - r0) * (c1 - c0)) as f64;
        let (cu, cv, cuv) = (s[2] - s[0] * s[0] / n, s[3] - s[1] * s[1] / n, s[4] - s[0] * s[1] / n);
        if cu > 0.0 && cv > 0.0 { cuv / (cu * cv).sqrt() } else { 0.0 }
    }).collect();
    let n = corrs.len() as f64;
    let mean = corrs.iter().sum::<f64>() / n;
    let sd = (corrs.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    if sd > 0.0 { mean / (sd / n.sqrt()) } else if mean != 0.0 { mean.signum() * f64::INFINITY } else { 0.0 }
}

/// The share of each pattern's counts outside the bright disc (from [`DARK_FROM`] radii), what
/// the half turn is settled against; with no counts there (a detector no bigger than the disc),
/// minus the bright disc's counts `disc` (the counts the specimen scatters out of it).
pub fn dark_share(held: &Held, c: [f64; 2], r: f64, mask: Option<&[bool]>, disc: &[f32], stop: &Stop) -> Result<Vec<f32>, String> {
    let all = Detector { pixels: (0..(held.det[0] * held.det[1]) as u32).map(|p| (p, 1.0)).collect() }.without(mask);
    let out = Detector::ring(held.det, c[0], c[1], DARK_FROM * r, f64::INFINITY).without(mask);
    let imgs = held.images_while(&[&out.pixels, &all.pixels], stop)?;
    let (dark, total) = (&imgs[0], &imgs[1]);
    let (sd, st) = (dark.iter().map(|v| *v as f64).sum::<f64>(), total.iter().map(|v| *v as f64).sum::<f64>());
    if out.pixels.is_empty() || !(sd > 1e-4 * st) {
        return Ok(disc.iter().map(|v| -v).collect());
    }
    Ok(dark.iter().zip(total).map(|(d, t)| if *t > 0.0 { d / t } else { f32::NAN }).collect())
}

/// A Gaussian blur of `sigma` pixels, rows then columns, each point divided by the kernel's share
/// inside the grid (so the edges are not darkened).
fn blur(v: &[f64], h: usize, w: usize, sigma: f64) -> Vec<f64> {
    let r = (3.0 * sigma).ceil() as i64;
    let k: Vec<f64> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp()).collect();
    let pass = |v: &[f64], along_rows: bool| -> Vec<f64> {
        let (n, len) = if along_rows { (h, w) } else { (w, h) };
        let mut out = vec![0f64; h * w];
        for line in 0..n {
            let at = |i: usize| if along_rows { line * w + i } else { i * w + line };
            for i in 0..len {
                let (mut s, mut wt) = (0.0, 0.0);
                for (j, kv) in k.iter().enumerate() {
                    let q = i as i64 + j as i64 - r;
                    if q >= 0 && q < len as i64 {
                        s += kv * v[at(q as usize)];
                        wt += kv;
                    }
                }
                out[at(i)] = s / wt;
            }
        }
        out
    };
    pass(&pass(v, true), false)
}

/// The phase whose gradient is the field (x, y) on a `scan` grid: integrated in Fourier space,
/// with the grid mirrored both ways first so its edges join smoothly.
pub fn integrate(x: &[f32], y: &[f32], scan: [usize; 2]) -> Vec<f32> {
    let [h, w] = scan;
    let (h2, w2) = (2 * h, 2 * w);
    // Mirrored: x changes sign where the grid is mirrored across x, y where across y.
    let mirror = |v: &[f32], flip_x: bool, flip_y: bool| -> Vec<Complex<f32>> {
        let mut out = vec![Complex::new(0.0, 0.0); h2 * w2];
        for r in 0..h2 {
            for c in 0..w2 {
                let (rr, cc) = (if r < h { r } else { h2 - 1 - r }, if c < w { c } else { w2 - 1 - c });
                let mut val = v[rr * w + cc];
                if (flip_x && c >= w) ^ (flip_y && r >= h) {
                    val = -val;
                }
                out[r * w2 + c] = Complex::new(val, 0.0);
            }
        }
        out
    };
    let mut fx = mirror(x, true, false);
    let mut fy = mirror(y, false, true);
    let never = Stop::never();
    fft::fft2(&mut fx, w2, h2, false, &never).expect("never stopped");
    fft::fft2(&mut fy, w2, h2, false, &never).expect("never stopped");
    let freq = |i: usize, n: usize| (if i <= n / 2 { i as f32 } else { i as f32 - n as f32 }) / n as f32;
    let mut phi = vec![Complex::new(0.0, 0.0); h2 * w2];
    for r in 0..h2 {
        for c in 0..w2 {
            let (ky, kx) = (freq(r, h2), freq(c, w2));
            let k2 = kx * kx + ky * ky;
            if k2 > 0.0 {
                let i = r * w2 + c;
                // F[d phi / dx] = 2 pi i kx Phi, so Phi = (kx Fx + ky Fy) / (2 pi i |k|^2).
                let num = fx[i] * kx + fy[i] * ky;
                phi[i] = num / Complex::new(0.0, std::f32::consts::TAU * k2);
            }
        }
    }
    fft::fft2(&mut phi, w2, h2, true, &never).expect("never stopped");
    let scale = 1.0 / (h2 * w2) as f32;
    (0..h * w).map(|i| phi[(i / w) * w2 + i % w].re * scale).collect()
}

#[cfg(test)]
#[path = "com_tests.rs"]
mod tests;
