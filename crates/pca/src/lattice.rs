//! Lattice spacings measured from the image's FFT.

use rayon::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex};

/// Finest detail worth keeping for lattice work: 30 pm.
const MAX_FREQ_INV_NM: f64 = 1.0 / 0.030;
const FFT_MAX_PAD: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spacing {
    /// In original image pixels.
    pub spacing_px: f64,
    /// NaN when the image has no calibration.
    pub spacing_nm: f64,
    /// Radius of the ring in the (binned) crop's FFT.
    pub radius_px: usize,
    /// Height of the ring above the smooth background.
    pub strength: f64,
}

fn bin_factor(w: usize, h: usize, scale_nm: f64) -> usize {
    let mut by_freq = 1;
    if scale_nm > 0.0 {
        let nyquist = 1.0 / (2.0 * scale_nm);
        by_freq = ((nyquist / MAX_FREQ_INV_NM).floor() as usize).max(1);
    }
    let by_size = w.max(h).div_ceil(FFT_MAX_PAD / 2).max(1);
    // At least 8 pixels a side left: an absurdly small pixel size asked for more binning than the
    // image has pixels, and binning to nothing ended the program.
    by_freq.max(by_size).min((w.min(h) / 8).max(1))
}

fn bin2d(src: &[f32], w: usize, h: usize, b: usize) -> (Vec<f32>, usize, usize) {
    let (w2, h2) = (w / b, h / b);
    let mut out = vec![0.0f32; w2 * h2];
    out.par_chunks_mut(w2).enumerate().for_each(|(y, row)| {
        let mut acc = vec![0.0f64; w2];
        for yy in y * b..(y + 1) * b {
            let line = &src[yy * w..yy * w + w2 * b];
            for (x, a) in acc.iter_mut().enumerate() {
                *a += line[x * b..(x + 1) * b].iter().map(|&v| v as f64).sum::<f64>();
            }
        }
        let n = (b * b) as f64;
        for (o, a) in row.iter_mut().zip(&acc) {
            *o = (a / n) as f32;
        }
    });
    (out, w2, h2)
}

fn hanning(n: usize) -> Vec<f32> {
    if n < 2 {
        return vec![1.0; n];
    }
    let m = (n - 1) as f64;
    (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / m).cos()) as f32).collect()
}

/// Magnitude of the centred 2-D FFT of an `n` x `n` image.
fn fft_magnitude(a: &[f32], n: usize) -> Vec<f32> {
    let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
    let scratch = fft.get_inplace_scratch_len();
    let mut c: Vec<Complex<f32>> = a.iter().map(|&v| Complex::new(v, 0.0)).collect();
    c.par_chunks_mut(n).for_each_init(|| vec![Complex::new(0.0, 0.0); scratch], |s, row| fft.process_with_scratch(row, s));
    // `t` holds the result by columns.
    let mut t = vec![Complex::new(0.0f32, 0.0); n * n];
    t.par_chunks_mut(n).enumerate().for_each_init(
        || vec![Complex::new(0.0, 0.0); scratch],
        |s, (x, col)| {
            for (y, v) in col.iter_mut().enumerate() {
                *v = c[y * n + x];
            }
            fft.process_with_scratch(col, s);
        },
    );
    let half = n / 2;
    let mut out = vec![0.0f32; n * n];
    out.par_chunks_mut(n).enumerate().for_each(|(y, row)| {
        let fy = (y + n - half) % n;
        for (x, o) in row.iter_mut().enumerate() {
            let fx = (x + n - half) % n;
            *o = t[fx * n + fy].norm();
        }
    });
    out
}

/// Mean of the magnitude over rings of whole-pixel radius around the centre.
fn radial_profile(power: &[f32], n: usize) -> Vec<f64> {
    let c = (n / 2) as f64;
    let max_r = (2.0 * (c + 1.0) * (c + 1.0)).sqrt() as usize + 2;
    let (mut total, mut count) = (vec![0.0f64; max_r], vec![0u64; max_r]);
    let mut top = 0;
    for y in 0..n {
        for x in 0..n {
            let r = (x as f64 - c).hypot(y as f64 - c) as usize;
            total[r] += power[y * n + x] as f64;
            count[r] += 1;
            top = top.max(r);
        }
    }
    (0..=top).map(|r| total[r] / count[r].max(1) as f64).collect()
}

/// `scipy.ndimage.uniform_filter1d` with `mode="nearest"`.
fn uniform_nearest(a: &[f64], size: usize) -> Vec<f64> {
    let n = a.len() as isize;
    let before = (size / 2) as isize;
    let after = size as isize - before - 1;
    let at = |i: isize| a[i.clamp(0, n - 1) as usize];
    let mut sum: f64 = (-before..=after).map(at).sum();
    let mut out = Vec::with_capacity(a.len());
    for i in 0..n {
        out.push(sum / size as f64);
        sum += at(i + after + 1) - at(i - before);
    }
    out
}

/// The strongest lattice spacings in the physical band `dmin_nm..dmax_nm`, strongest first.
/// With no calibration (`scale_nm <= 0`) the band is 3 to 60 pixels.
pub fn estimate_spacings(img: &[f32], w: usize, h: usize, scale_nm: f64, n_lattices: usize, dmin_nm: f64, dmax_nm: f64) -> Vec<Spacing> {
    let calibrated = scale_nm > 0.0;
    let b = if calibrated { bin_factor(w, h, scale_nm) } else { 1 };
    let binned;
    let (data, w2, h2, scale): (&[f32], usize, usize, f64) = if b > 1 {
        binned = bin2d(img, w, h, b);
        (&binned.0, binned.1, binned.2, scale_nm * b as f64)
    } else {
        (img, w, h, scale_nm)
    };
    let n = h2.min(w2).min(1024);
    if n < 8 {
        return Vec::new();
    }
    let (y0, x0) = ((h2 - n) / 2, (w2 - n) / 2);
    let mut a: Vec<f32> = (0..n).flat_map(|y| data[(y0 + y) * w2 + x0..(y0 + y) * w2 + x0 + n].iter().copied()).collect();
    let mean = (a.iter().map(|&v| v as f64).sum::<f64>() / a.len() as f64) as f32;
    let han = hanning(n);
    for y in 0..n {
        for x in 0..n {
            a[y * n + x] = (a[y * n + x] - mean) * (han[y] * han[x]);
        }
    }
    let power = fft_magnitude(&a, n);
    let prof = radial_profile(&power, n);
    let win = (prof.len() / 20).max(5);
    let bg = uniform_nearest(&prof, win);
    let flat: Vec<f64> = prof.iter().zip(&bg).map(|(p, b)| p / b.max(1e-6)).collect();

    let (dmin_px, dmax_px) = if calibrated { (dmin_nm / scale, dmax_nm / scale) } else { (3.0, 60.0) };
    let rmin = ((n as f64 / dmax_px).floor() as isize).max(3) as usize;
    let rmax = ((n / 2) as isize - 1).min((n as f64 / dmin_px).ceil() as isize).max(0) as usize;
    if rmax <= rmin + 2 {
        return Vec::new();
    }
    let mut band = flat;
    band[..rmin].fill(0.0);
    band[rmax..].fill(0.0);
    let mut peaks: Vec<(f64, usize)> = Vec::new();
    for i in rmin + 1..rmax - 1 {
        if band[i] > band[i - 1] && band[i] >= band[i + 1] && band[i] > 1.05 {
            peaks.push((band[i], i));
        }
    }
    peaks.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let mut out: Vec<Spacing> = Vec::new();
    let mut used: Vec<usize> = Vec::new();
    for (strength, r) in peaks {
        if used.iter().any(|&u| (r.abs_diff(u) as f64) < 0.1 * r as f64) {
            continue;
        }
        used.push(r);
        let sp = n as f64 / r as f64;
        out.push(Spacing {
            spacing_px: sp * b as f64,
            spacing_nm: if calibrated { sp * scale } else { f64::NAN },
            radius_px: r,
            strength,
        });
        if out.len() >= n_lattices {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_absurd_pixel_size_is_no_crash() {
        let img: Vec<f32> = (0..64 * 64).map(|i| (i % 7) as f32).collect();
        assert!(bin_factor(64, 64, 1e-12) <= 8);
        let _ = estimate_spacings(&img, 64, 64, 1e-12, 1, 0.1, 10.0);
        let _ = estimate_spacings(&img, 64, 64, f64::MIN_POSITIVE, 1, 0.1, 10.0);
    }
}