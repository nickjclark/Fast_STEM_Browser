//! Local mean and variance, and the filters built on them: Local Wiener, Despike, Sobel, Entropy.

use super::*;

/// [`Moments`] of `src` over windows of radius `r`.
pub fn local_moments(src: &[f32], w: usize, h: usize, r: usize, stop: &Stop) -> Res<Moments> {
    let (mean, var, noise) = local_moments_parts(src, w, h, r, stop)?;
    Ok(Moments { mean, var, noise })
}

pub(super) fn local_moments_parts(src: &[f32], w: usize, h: usize, r: usize, stop: &Stop) -> Res<(Vec<f32>, Vec<f32>, f64)> {
    let m0 = src.par_iter().map(|v| *v as f64).sum::<f64>() / (w * h) as f64;
    let k = 2 * r + 1;
    // Along the rows: sums of x and x^2 over the window.
    let mut s1 = vec![0f32; w * h];
    let mut s2 = vec![0f32; w * h];
    s1.par_chunks_mut(w).zip(s2.par_chunks_mut(w)).enumerate().try_for_each(|(y, (o1, o2))| {
        stop.check()?;
        let row = &src[y * w..(y + 1) * w];
        let at = |i: isize| row[reflect(i, w)] as f64 - m0;
        let (mut a, mut b) = (0f64, 0f64);
        for i in -(r as isize)..=(r as isize) {
            let v = at(i);
            a += v;
            b += v * v;
        }
        for x in 0..w {
            o1[x] = a as f32;
            o2[x] = b as f32;
            let (add, drop) = (at((x + r + 1) as isize), at(x as isize - r as isize));
            a += add - drop;
            b += add * add - drop * drop;
        }
        Ok::<(), Cancelled>(())
    })?;
    // Down the columns, a run of columns per task, sliding over the rows in order.
    const COLS: usize = 64;
    let n = (k * k) as f64;
    let mut mean = vec![0f32; w * h];
    let mut var = vec![0f32; w * h];
    let runs: Vec<(usize, Vec<f32>, Vec<f32>)> = (0..w.div_ceil(COLS))
        .into_par_iter()
        .map(|c| {
            let (x0, x1) = (c * COLS, ((c + 1) * COLS).min(w));
            let cw = x1 - x0;
            let (mut a, mut b) = (vec![0f64; cw], vec![0f64; cw]);
            let row = |y: isize| reflect(y, h) * w;
            for i in -(r as isize)..=(r as isize) {
                let o = row(i);
                for j in 0..cw {
                    a[j] += s1[o + x0 + j] as f64;
                    b[j] += s2[o + x0 + j] as f64;
                }
            }
            let (mut m, mut v) = (vec![0f32; cw * h], vec![0f32; cw * h]);
            for y in 0..h {
                for j in 0..cw {
                    let mu = a[j] / n;
                    m[y * cw + j] = (mu + m0) as f32;
                    v[y * cw + j] = (b[j] / n - mu * mu).max(0.0) as f32;
                }
                let (add, drop) = (row((y + r + 1) as isize), row(y as isize - r as isize));
                for j in 0..cw {
                    a[j] += (s1[add + x0 + j] - s1[drop + x0 + j]) as f64;
                    b[j] += (s2[add + x0 + j] - s2[drop + x0 + j]) as f64;
                }
            }
            (x0, m, v)
        })
        .collect();
    stop.check()?;
    // Back into whole rows, a row per task (on one thread: 15-25 ms at 4096 px).
    mean.par_chunks_mut(w).zip(var.par_chunks_mut(w)).enumerate().for_each(|(y, (mr, vr))| {
        for (x0, m, v) in &runs {
            let cw = m.len() / h;
            mr[*x0..x0 + cw].copy_from_slice(&m[y * cw..(y + 1) * cw]);
            vr[*x0..x0 + cw].copy_from_slice(&v[y * cw..(y + 1) * cw]);
        }
    });
    let noise = var.par_iter().map(|v| *v as f64).sum::<f64>() / (w * h) as f64;
    Ok((mean, var, noise))
}

/// Wiener filtering in the image, as scipy.signal.wiener but with mirrored edges: each pixel moves
/// towards its window's mean by the share of the window's variance that is noise, the noise being
/// `strength` x the mean variance of all windows (scipy's estimate at strength 1). Where the
/// window varies less than the noise, the mean.
pub fn local_wiener(src: &[f32], w: usize, h: usize, r: usize, strength: f64, stop: &Stop) -> Res<Vec<f32>> {
    Ok(local_wiener_with(&local_moments(src, w, h, r, stop)?, src, strength))
}

/// [`local_wiener`] from the windows' moments of the same `src`.
pub fn local_wiener_with(m: &Moments, src: &[f32], strength: f64) -> Vec<f32> {
    let noise = (m.noise * strength) as f32;
    src.par_iter()
        .zip(m.mean.par_iter().zip(m.var.par_iter()))
        .map(|(&x, (&m, &v))| if v > noise { m + (x - m) * (1.0 - noise / v) } else { m })
        .collect()
}

pub fn despike(src: &[f32], w: usize, h: usize, k: f64, stop: &Stop) -> Res<Vec<f32>> {
    despike_shaped(src, w, h, k, 1, Shape::Square, stop)
}

/// Despike against a local median of radius `r` and the given shape.
///
/// In sparse images most pixels equal their local median, so the median deviation is zero and
/// can't set a threshold. Count images therefore also have a floor from counting noise: about
/// the median deviation of Poisson noise at the local median, and never under one count. Other
/// images whose median deviation is zero use the median of the non-zero deviations, unless
/// fewer than 1% of pixels deviate: those are outliers and are replaced.
#[allow(clippy::too_many_arguments)]
pub fn despike_shaped(src: &[f32], w: usize, h: usize, k: f64, r: usize, shape: Shape, stop: &Stop) -> Res<Vec<f32>> {
    Ok(despike_with(&despike_prepare(src, w, h, r, shape, stop)?, src, k))
}

/// [`DespikePrep`] of `src` over windows of radius `r` and `shape`.
pub fn despike_prepare(src: &[f32], w: usize, h: usize, r: usize, shape: Shape, stop: &Stop) -> Res<DespikePrep> {
    let med = median_shaped(src, w, h, r, shape, stop)?;
    let dev: Vec<f32> = src.par_iter().zip(med.par_iter()).map(|(a, b)| (a - b).abs()).collect();
    stop.check()?;
    let spread = np_median(&dev) as f64;
    let levels = count_levels(src);
    let global = if spread > 0.0 || levels.is_some() {
        spread
    } else {
        let moved: Vec<f32> = dev.par_iter().copied().filter(|d| *d > 0.0).collect();
        if moved.len() * 100 >= dev.len() { np_median(&moved) as f64 } else { 0.0 }
    }
    .max(1e-12);
    stop.check()?;
    Ok(DespikePrep { med, dev, global, levels })
}

/// [`despike_shaped`] at threshold `k`, from its prepared part for the same `src`.
pub fn despike_with(d: &DespikePrep, src: &[f32], k: f64) -> Vec<f32> {
    let (global, levels) = (d.global, d.levels);
    let limit = |m: f32| -> f64 {
        k * match levels {
            Some((base, unit)) => global.max(unit * (0.55 * ((m as f64 - base) / unit).max(1.0).sqrt() + 0.45)),
            None => global,
        }
    };
    src.par_iter().zip(d.med.par_iter()).zip(d.dev.par_iter()).map(|((s, m), d)| if *d as f64 > limit(*m) { *m } else { *s }).collect()
}

/// Edge strength, as `numpy.hypot(ndimage.sobel(img, 0), ndimage.sobel(img, 1))`, times `gain`.
pub fn sobel(src: &[f32], w: usize, h: usize, gain: f32, stop: &Stop) -> Res<Vec<f32>> {
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().try_for_each_init(
        || (vec![0f32; w + 2], vec![0f32; w + 2], vec![0f32; w + 2]),
        |(a, b, c), (y, o)| {
            stop.check()?;
            let up = reflect(y as isize - 1, h);
            let dn = reflect(y as isize + 1, h);
            pad_row(&src[up * w..(up + 1) * w], a, 1);
            pad_row(&src[y * w..(y + 1) * w], b, 1);
            pad_row(&src[dn * w..(dn + 1) * w], c, 1);
            sobel_row(a, b, c, o, gain);
            Ok::<(), Cancelled>(())
        },
    )?;
    Ok(out)
}

/// The 0.1 and 99.9 percentiles of every `step`-th pixel (at most about 2^18 pixels), so that
/// a few hot pixels don't squeeze all the data into a few levels.
pub fn robust_range(src: &[f32]) -> (f32, f32) {
    let step = (src.len() >> 18).max(1);
    let mut s: Vec<f32> = src.iter().step_by(step).copied().filter(|v| v.is_finite()).collect();
    if s.is_empty() {
        return (0.0, 1.0);
    }
    s.par_sort_unstable_by(f32::total_cmp);
    let m = s.len() - 1;
    (s[(m as f64 * 0.001) as usize], s[(m as f64 * 0.999) as usize])
}

/// log2 of a positive, finite, normal `x`, to about 1e-9, in a form the compiler can run several
/// at once: the exponent from the bits, the rest from a short odd series in
/// t = (m - 1) / (m + 1) with the mantissa m moved into [sqrt(1/2), sqrt(2)).
#[inline(always)]
pub(super) fn log2_fast(x: f64) -> f64 {
    let bits = x.to_bits();
    // The bits of sqrt(1/2): above it the exponent stays, below it m doubles.
    let adj = bits.wrapping_sub(0x3FE6_A09E_667F_3BCD);
    let e = (adj as i64 >> 52) as f64;
    let m = f64::from_bits(bits.wrapping_sub(adj & 0xFFF0_0000_0000_0000));
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let s = t * (2.0 + t2 * (2.0 / 3.0 + t2 * (2.0 / 5.0 + t2 * (2.0 / 7.0 + t2 * (2.0 / 9.0 + t2 * (2.0 / 11.0))))));
    e + s * std::f64::consts::LOG2_E
}

/// Shannon entropy (bits) of the grey levels in a (2r+1)² window around each pixel, after
/// quantising the image's robust range into 256 levels.
pub fn entropy(src: &[f32], w: usize, h: usize, r: usize, stop: &Stop) -> Res<Vec<f32>> {
    entropy_shaped(src, w, h, r, Shape::Square, ENTROPY_LEVELS, stop)
}

/// Local entropy with a choice of window shape and number of grey levels.
pub fn entropy_shaped(src: &[f32], w: usize, h: usize, r: usize, shape: Shape, levels: usize, stop: &Stop) -> Res<Vec<f32>> {
    let (l, u) = robust_range(src);
    let f = if u > l { levels as f32 / (u - l) } else { 0.0 };
    let side = 2 * r + 1;
    let (pw, ph) = (w + 2 * r, h + 2 * r);
    // Quantised image with mirrored margins.
    let mut q = vec![0u8; pw * ph];
    q.par_chunks_mut(pw).enumerate().for_each(|(j, row)| {
        let sy = reflect(j as isize - r as isize, h);
        let s = &src[sy * w..(sy + 1) * w];
        for (i, o) in row.iter_mut().enumerate() {
            let sx = if i >= r && i < r + w { i - r } else { reflect(i as isize - r as isize, w) };
            *o = (((s[sx] - l) * f) as i32).clamp(0, levels as i32 - 1) as u8;
        }
    });
    stop.check()?;
    let q = &q;
    let mut out = vec![0f32; w * h];
    if shape == Shape::Gaussian {
        let sigma = side as f64 / 4.0;
        let g: Vec<f64> = (0..side * side)
            .map(|i| {
                let (dy, dx) = ((i / side) as f64 - r as f64, (i % side) as f64 - r as f64);
                (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp()
            })
            .collect();
        let total: f64 = g.iter().sum();
        // With W the weight of each level and T their total, the entropy is
        // log2 T - (sum of W log2 W) / T.
        let (log_t, inv_t) = (total.log2(), 1.0 / total);
        let g = &g;
        out.par_chunks_mut(w).enumerate().try_for_each_init(
            || (vec![0f64; 256], Vec::with_capacity(256)),
            |(wt, ws): &mut (Vec<f64>, Vec<f64>), (y, o)| {
                stop.check()?;
                for (x, v) in o.iter_mut().enumerate() {
                    // The levels seen, as bits: a test for a level's first time in the window
                    // was a guess the processor lost about half the time.
                    let mut seen = [0u64; 4];
                    for j in 0..side {
                        let row = &q[(y + j) * pw + x..(y + j) * pw + x + side];
                        for (&b, &gw) in row.iter().zip(&g[j * side..(j + 1) * side]) {
                            wt[b as usize] += gw;
                            seen[(b >> 6) as usize] |= 1 << (b & 63);
                        }
                    }
                    ws.clear();
                    for (k, &bits) in seen.iter().enumerate() {
                        let mut m = bits;
                        while m != 0 {
                            let b = k * 64 + m.trailing_zeros() as usize;
                            ws.push(wt[b]);
                            wt[b] = 0.0;
                            m &= m - 1;
                        }
                    }
                    // The logarithms took half the time: these run several at once.
                    let s: f64 = ws.iter().map(|&p| p * log2_fast(p)).sum();
                    *v = (log_t - s * inv_t).max(0.0) as f32;
                }
                Ok::<(), Cancelled>(())
            },
        )?;
        return Ok(out);
    }
    let spans = half_widths(r, shape);
    let n: usize = spans.iter().map(|s| 2 * s + 1).sum();
    let table: Vec<f64> = (0..=n).map(|c| if c == 0 { 0.0 } else { c as f64 * (c as f64).log2() }).collect();
    let (log_n, nf) = ((n as f64).log2(), n as f64);
    let (table, spans) = (&table, &spans);
    out.par_chunks_mut(w).enumerate().try_for_each_init(
        || vec![0u32; levels],
        |counts, (y, o)| {
            stop.check()?;
            counts.fill(0);
            for (k, &s) in spans.iter().enumerate() {
                let j = y + k;
                for &b in &q[j * pw + r - s..j * pw + r + s + 1] {
                    counts[b as usize] += 1;
                }
            }
            let mut e: f64 = counts.iter().map(|&c| table[c as usize]).sum();
            for (x, v) in o.iter_mut().enumerate() {
                if x > 0 {
                    for (k, &s) in spans.iter().enumerate() {
                        let j = y + k;
                        let (a, b) = (q[j * pw + x - 1 + r - s] as usize, q[j * pw + x + r + s] as usize);
                        if a != b {
                            let (ca, cb) = (counts[a] as usize, counts[b] as usize);
                            e += table[ca - 1] - table[ca] + table[cb + 1] - table[cb];
                            counts[a] -= 1;
                            counts[b] += 1;
                        }
                    }
                }
                *v = (log_n - e / nf).max(0.0) as f32;
            }
            Ok::<(), Cancelled>(())
        },
    )?;
    Ok(out)
}
