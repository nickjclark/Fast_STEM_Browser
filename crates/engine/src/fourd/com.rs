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
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

use super::{Detector, Held};

/// The CoM of each pattern, in full pattern pixels from the mean CoM over the scan, and the counts.
pub struct Com {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub sum: Vec<f32>,
}

/// The CoM over `region` (in held, binned pattern pixels).
pub fn com(held: &Held, region: &Detector) -> Com {
    let w = held.det[1];
    let b = held.bin as f32;
    field(held, region, &|p| ((p % w) as f32 + 0.5) * b, &|p| ((p / w) as f32 + 0.5) * b)
}

/// Differential phase contrast from four quadrants of `region` about `centre` (held pattern
/// pixels, pixel centres at +0.5): (right - left) / all and (bottom - top) / all, from the mean
/// over the scan. Turned and integrated like the centre of mass.
pub fn dpc(held: &Held, region: &Detector, centre: [f64; 2]) -> Com {
    let w = held.det[1];
    let side = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
    field(held, region, &|p| side((p % w) as f64 + 0.5 - centre[0]), &|p| side((p / w) as f64 + 0.5 - centre[1]))
}

/// Each pattern's counts over `region` weighted by `fx` and by `fy` of the pixel, over its plain
/// counts there, less their means over the scan.
fn field(held: &Held, region: &Detector, fx: &dyn Fn(usize) -> f32, fy: &dyn Fn(usize) -> f32) -> Com {
    let weighted = |f: &dyn Fn(usize) -> f32| -> Vec<(u32, f32)> { region.pixels.iter().map(|(p, wt)| (*p, wt * f(*p as usize))).collect() };
    let xs = weighted(fx);
    let ys = weighted(fy);
    let n = held.scan[0] * held.scan[1];
    let mut sum = vec![0f32; n];
    let mut x = vec![0f32; n];
    let mut y = vec![0f32; n];
    held.add_pixels(&mut sum, &region.pixels);
    held.add_pixels(&mut x, &xs);
    held.add_pixels(&mut y, &ys);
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
    Com { x, y, sum }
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

/// The turn (degrees, 0 to 180) and mirroring that leave the least curl: whole degrees first, then
/// tenths about the best. A turn and the same turn plus 180 have the same curl and integrate to
/// images of opposite sign.
pub fn best_turn(x: &[f32], y: &[f32], scan: [usize; 2]) -> (f64, bool) {
    let at = |deg: f64, flip: bool| {
        let (a, b) = turned(x, y, deg, flip);
        curl(&a, &b, scan)
    };
    let mut best = (f64::INFINITY, 0.0, false);
    for flip in [false, true] {
        for d in 0..180 {
            let v = at(d as f64, flip);
            if v < best.0 {
                best = (v, d as f64, flip);
            }
        }
    }
    let (_, d0, flip) = best;
    for t in -10..=10 {
        let d = d0 + t as f64 * 0.1;
        let v = at(d, flip);
        if v < best.0 {
            best = (v, d, flip);
        }
    }
    (best.1.rem_euclid(180.0), best.2)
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
    let mut planner = FftPlanner::<f32>::new();
    fft2(&mut planner, &mut fx, h2, w2, false);
    fft2(&mut planner, &mut fy, h2, w2, false);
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
    fft2(&mut planner, &mut phi, h2, w2, true);
    let scale = 1.0 / (h2 * w2) as f32;
    (0..h * w).map(|i| phi[(i / w) * w2 + i % w].re * scale).collect()
}

/// A 2-D FFT in place, rows then columns.
fn fft2(planner: &mut FftPlanner<f32>, d: &mut [Complex<f32>], h: usize, w: usize, inverse: bool) {
    let (row, col) = if inverse { (planner.plan_fft_inverse(w), planner.plan_fft_inverse(h)) } else { (planner.plan_fft_forward(w), planner.plan_fft_forward(h)) };
    d.par_chunks_mut(w).for_each(|r| row.process(r));
    let mut t = vec![Complex::new(0.0, 0.0); h * w];
    for r in 0..h {
        for c in 0..w {
            t[c * h + r] = d[r * w + c];
        }
    }
    t.par_chunks_mut(h).for_each(|c| col.process(c));
    for r in 0..h {
        for c in 0..w {
            d[r * w + c] = t[c * h + r];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth phase on a 48 x 64 grid, and its gradient.
    fn phase() -> (Vec<f32>, Vec<f32>, Vec<f32>, [usize; 2]) {
        let scan = [48, 64];
        let f = |r: f32, c: f32| (c * 0.13).sin() * 3.0 + (r * 0.09).cos() * 2.0 + ((r - 24.0).powi(2) + (c - 30.0).powi(2)) * -0.002;
        let mut p = Vec::new();
        let (mut gx, mut gy) = (Vec::new(), Vec::new());
        for r in 0..48 {
            for c in 0..64 {
                let (rf, cf) = (r as f32, c as f32);
                p.push(f(rf, cf));
                gx.push((f(rf, cf + 0.01) - f(rf, cf - 0.01)) / 0.02);
                gy.push((f(rf + 0.01, cf) - f(rf - 0.01, cf)) / 0.02);
            }
        }
        (p, gx, gy, scan)
    }

    #[test]
    fn dpc_reads_which_way_the_counts_lean() {
        // Two scan positions of 4 x 4 patterns: the first with its counts on the right half,
        // the second spread evenly.
        let n = 2;
        let mut data = vec![0f32; 16 * n];
        for p in 0..16 {
            data[p * n] = if p % 4 >= 2 { 2.0 } else { 0.0 };
            data[p * n + 1] = 1.0;
        }
        let held = Held::from_f32([1, 2], [4, 4], data);
        let region = Detector::ring([4, 4], 2.0, 2.0, 0.0, 3.0);
        let d = dpc(&held, &region, [2.0, 2.0]);
        // All on the right against half each side: +1 and 0, less their mean.
        assert!((d.x[0] - 0.5).abs() < 1e-6 && (d.x[1] + 0.5).abs() < 1e-6, "{:?}", d.x);
        assert!(d.y.iter().all(|v| v.abs() < 1e-6));
    }

    #[test]
    fn a_gradient_integrates_back_to_its_phase() {
        let (p, gx, gy, scan) = phase();
        let got = integrate(&gx, &gy, scan);
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let (mp, mg) = (mean(&p), mean(&got));
        // Away from the edges, the same phase up to a constant.
        let mut worst = 0f32;
        for r in 4..44 {
            for c in 4..60 {
                let i = r * 64 + c;
                worst = worst.max(((got[i] - mg) - (p[i] - mp)).abs());
            }
        }
        let span = p.iter().fold(f32::MIN, |a, v| a.max(*v)) - p.iter().fold(f32::MAX, |a, v| a.min(*v));
        assert!(worst < 0.05 * span, "{worst} of {span}");
    }

    #[test]
    fn the_turn_with_least_curl_undoes_the_microscopes() {
        let (_, gx, gy, scan) = phase();
        // The detector sees the field turned by -35 degrees and mirrored.
        let (s, c) = ((-35f64).to_radians().sin() as f32, (-35f64).to_radians().cos() as f32);
        let (tx, ty): (Vec<f32>, Vec<f32>) = gx.iter().zip(&gy).map(|(a, b)| (c * a - s * b, s * a + c * b)).map(|(a, b)| (b, a)).unzip();
        let (deg, flip) = best_turn(&tx, &ty, scan);
        assert!(flip);
        // Undoing it: swap back, then turn by +35 (or 215, the same up to sign).
        assert!((deg - 35.0).abs() < 0.6, "{deg}");
        let (bx, by) = turned(&tx, &ty, deg, flip);
        assert!(curl(&bx, &by, scan) < 0.05 * curl(&tx, &ty, scan).max(1e-6));
    }
}
