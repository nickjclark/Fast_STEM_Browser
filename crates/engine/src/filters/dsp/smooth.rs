//! Gaussian smoothing, direct or by the DCT for wide kernels.

use super::*;

/// One half of scipy's Gaussian kernel (truncate = 4): weights for offsets 0..=radius.
pub fn gaussian_half(sigma: f64) -> Vec<f64> {
    let r = (4.0 * sigma + 0.5) as usize;
    let k: Vec<f64> = (0..=r).map(|i| (-0.5 * (i * i) as f64 / (sigma * sigma)).exp()).collect();
    let sum = k[0] + 2.0 * k[1..].iter().sum::<f64>();
    k.into_iter().map(|v| v / sum).collect()
}

/// Whether a blur of this width goes through the DCT, where one bad pixel reaches every output
/// pixel. Narrower blurs only spread it over their own width.
pub fn gaussian_is_global(sigma: f64) -> bool {
    sigma > 0.0 && (4.0 * sigma + 0.5) as usize > GAUSS_DIRECT_MAX
}

/// Same result as `scipy.ndimage.gaussian_filter(img, sigma, mode="reflect", truncate=4)`.
pub fn gaussian(src: &[f32], w: usize, h: usize, sigma: f64, stop: &Stop) -> Res<Vec<f32>> {
    if sigma <= 0.0 {
        return Ok(src.to_vec());
    }
    let half = gaussian_half(sigma);
    let r = half.len() - 1;
    if r == 0 {
        return Ok(src.to_vec());
    }
    if r > GAUSS_DIRECT_MAX {
        return gaussian_dct(src, w, h, &half, stop);
    }
    let k: Vec<f32> = half.iter().map(|v| *v as f32).collect();
    let mut a = vec![0f32; w * h];
    a.par_chunks_mut(w).enumerate().try_for_each_init(
        || vec![0f32; w + 2 * r],
        |t, (y, o)| {
            stop.check()?;
            pad_row(&src[y * w..(y + 1) * w], t, r);
            scale_into(o, &t[r..r + w], k[0]);
            for j in 1..=r {
                add_pair(o, &t[r - j..r - j + w], &t[r + j..r + j + w], k[j]);
            }
            Ok::<(), Cancelled>(())
        },
    )?;
    let mut out = vec![0f32; w * h];
    let ar = &a;
    out.par_chunks_mut(w).enumerate().try_for_each(|(y, o)| {
        stop.check()?;
        scale_into(o, &ar[y * w..(y + 1) * w], k[0]);
        for j in 1..=r {
            let u = reflect(y as isize - j as isize, h);
            let d = reflect((y + j) as isize, h);
            add_pair(o, &ar[u * w..(u + 1) * w], &ar[d * w..(d + 1) * w], k[j]);
        }
        Ok::<(), Cancelled>(())
    })?;
    Ok(out)
}

/// Response of a symmetric kernel to each DCT frequency of a length-`n` axis. With mirrored
/// edges, convolving is exactly a multiplication by this.
pub(super) fn kernel_response(half: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .into_par_iter()
        .map(|k| {
            let th = std::f64::consts::PI * k as f64 / n as f64;
            // cos(j th) by recurrence.
            let (mut c0, mut c1) = (1.0f64, th.cos());
            let step = 2.0 * c1;
            let mut s = half[0];
            for v in &half[1..] {
                s += 2.0 * v * c1;
                let c2 = step * c1 - c0;
                c0 = c1;
                c1 = c2;
            }
            s
        })
        .collect()
}

pub(super) fn gaussian_dct(src: &[f32], w: usize, h: usize, half: &[f64], stop: &Stop) -> Res<Vec<f32>> {
    let mut c = dct2(src, w, h, stop)?;
    let (rx, ry) = (kernel_response(half, w), kernel_response(half, h));
    let ryr = &ry;
    c.par_chunks_mut(h).zip(rx.par_iter()).try_for_each(|(row, gx)| {
        stop.check()?;
        for (v, gy) in row.iter_mut().zip(ryr) {
            *v = (*v as f64 * gx * gy) as f32;
        }
        Ok::<(), Cancelled>(())
    })?;
    idct2(c, w, h, stop)
}
