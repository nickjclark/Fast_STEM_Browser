//! Gaussian blur giving the same numbers as `scipy.ndimage.gaussian_filter` on float32 images
//! (truncate 4, mirrored edges), run in parallel.

use rayon::prelude::*;

use crate::{Control, Error};

/// Centre and one side of the normalised kernel.
pub fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let r = (4.0 * sigma + 0.5) as usize;
    let s2 = sigma * sigma;
    let side: Vec<f64> = (0..=r).map(|i| (-0.5 / s2 * (i * i) as f64).exp()).collect();
    let sum = side[0] + 2.0 * side[1..].iter().sum::<f64>();
    side.into_iter().map(|v| v / sum).collect()
}

/// Index in `0..n` for a position past the edges, mirroring as d c b a | a b c d | d c b a.
#[inline]
fn mirror(i: isize, n: usize) -> usize {
    let n = n as isize;
    let p = i.rem_euclid(2 * n);
    (if p < n { p } else { 2 * n - 1 - p }) as usize
}

#[inline(always)]
fn column_step(acc: &mut [f64], src: &[f32], w: usize, y: usize, h: usize, k: &[f64]) {
    for (t, &x) in acc.iter_mut().zip(&src[y * w..y * w + w]) {
        *t = x as f64 * k[0];
    }
    for j in (1..k.len()).rev() {
        let up = mirror(y as isize - j as isize, h);
        let down = mirror((y + j) as isize, h);
        let (a, b) = (&src[up * w..up * w + w], &src[down * w..down * w + w]);
        let kj = k[j];
        for ((t, &p), &q) in acc.iter_mut().zip(a).zip(b) {
            *t += (p as f64 + q as f64) * kj;
        }
    }
}

#[inline(always)]
fn row_step(line: &[f64], r: usize, acc: &mut [f64], out: &mut [f32], k: &[f64]) {
    let w = out.len();
    for (t, &x) in acc.iter_mut().zip(&line[r..r + w]) {
        *t = x * k[0];
    }
    for j in (1..k.len()).rev() {
        let (a, b) = (&line[r - j..r - j + w], &line[r + j..r + j + w]);
        let kj = k[j];
        for ((t, &p), &q) in acc.iter_mut().zip(a).zip(b) {
            *t += (p + q) * kj;
        }
    }
    for (o, &t) in out.iter_mut().zip(acc.iter()) {
        *o = t as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn column_step_avx2(acc: &mut [f64], src: &[f32], w: usize, y: usize, h: usize, k: &[f64]) {
    column_step(acc, src, w, y, h, k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_step_avx2(line: &[f64], r: usize, acc: &mut [f64], out: &mut [f32], k: &[f64]) {
    row_step(line, r, acc, out, k)
}

fn column_any(acc: &mut [f64], src: &[f32], w: usize, y: usize, h: usize, k: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was just detected.
        return unsafe { column_step_avx2(acc, src, w, y, h, k) };
    }
    column_step(acc, src, w, y, h, k)
}

fn row_any(line: &[f64], r: usize, acc: &mut [f64], out: &mut [f32], k: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was just detected.
        return unsafe { row_step_avx2(line, r, acc, out, k) };
    }
    row_step(line, r, acc, out, k)
}

/// Gaussian blur of a `w` x `h` image. Columns first, then rows, rounding to float32 between
/// them, as scipy does.
pub fn gaussian(src: &[f32], w: usize, h: usize, sigma: f64, ctl: &Control) -> Result<Vec<f32>, Error> {
    assert_eq!(src.len(), w * h);
    if sigma <= 0.0 || src.is_empty() {
        return Ok(src.to_vec());
    }
    let k = gaussian_kernel(sigma);
    let r = k.len() - 1;
    let mut mid = vec![0.0f32; src.len()];
    mid.par_chunks_mut(w).enumerate().try_for_each_init(
        || vec![0.0f64; w],
        |acc, (y, row)| {
            if y & 31 == 0 {
                ctl.check()?;
            }
            column_any(acc, src, w, y, h, &k);
            for (o, &t) in row.iter_mut().zip(acc.iter()) {
                *o = t as f32;
            }
            Ok::<(), Error>(())
        },
    )?;
    ctl.report("smoothing", 0.5);
    let mut out = vec![0.0f32; src.len()];
    out.par_chunks_mut(w).enumerate().try_for_each_init(
        || (vec![0.0f64; w + 2 * r], vec![0.0f64; w]),
        |(line, acc), (y, row)| {
            if y & 31 == 0 {
                ctl.check()?;
            }
            let m = &mid[y * w..y * w + w];
            for (i, l) in line.iter_mut().enumerate() {
                *l = m[mirror(i as isize - r as isize, w)] as f64;
            }
            row_any(line, r, acc, row, &k);
            Ok::<(), Error>(())
        },
    )?;
    ctl.report("smoothing", 1.0);
    Ok(out)
}
