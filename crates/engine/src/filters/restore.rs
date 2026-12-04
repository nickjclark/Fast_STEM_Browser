//! Rolling-ball background, CLAHE and non-local means.

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use super::dsp::{Res, hi, lo, multiversion, reflect};
use super::{Cancelled, Stop};

// ---------------------------------------------------------------- rolling ball

multiversion! {
    fn min_add(out: &mut [f32], a: &[f32], k: f32) {
        for (o, x) in out.iter_mut().zip(a) {
            *o = lo(*o, *x + k);
        }
    }
}

multiversion! {
    fn max_sub(out: &mut [f32], a: &[f32], k: f32) {
        for (o, x) in out.iter_mut().zip(a) {
            *o = hi(*o, *x - k);
        }
    }
}

/// Offsets inside the ball and how far its surface is below its top there:
/// z x (R - sqrt(R² - d²)), for a ball of radius `radius` sampled every `every` pixels.
fn ball(radius: f64, every: f64, z: f64) -> Vec<(isize, isize, f32)> {
    let c = (radius / every).ceil() as isize;
    let mut v = Vec::new();
    for dy in -c..=c {
        for dx in -c..=c {
            let d2 = ((dx * dx + dy * dy) as f64) * every * every;
            if d2 <= radius * radius {
                v.push((dy, dx, (z * (radius - (radius * radius - d2).sqrt())) as f32));
            }
        }
    }
    v
}

/// One pass of the ball over the image: the lowest (`erode`) or highest value reachable.
/// Offsets outside the image are ignored.
fn ball_pass(src: &[f32], w: usize, h: usize, kernel: &[(isize, isize, f32)], erode: bool, stop: &Stop) -> Res<Vec<f32>> {
    let mut out = vec![if erode { f32::INFINITY } else { f32::NEG_INFINITY }; w * h];
    out.par_chunks_mut(w).enumerate().try_for_each(|(y, o)| {
        stop.check()?;
        for &(dy, dx, k) in kernel {
            let sy = y as isize + dy;
            if sy < 0 || sy >= h as isize {
                continue;
            }
            let row = &src[sy as usize * w..(sy as usize + 1) * w];
            // Output x and source x + dx must both be inside the row.
            let x0 = (-dx).max(0) as usize;
            let x1 = (w as isize - dx.max(0)).max(0) as usize;
            if x1 <= x0 {
                continue;
            }
            let s = &row[(x0 as isize + dx) as usize..(x1 as isize + dx) as usize];
            if erode { min_add(&mut o[x0..x1], s, k) } else { max_sub(&mut o[x0..x1], s, k) }
        }
        Ok::<(), Cancelled>(())
    })?;
    Ok(out)
}

/// The first half of the rolling ball, equal to `skimage.restoration.rolling_ball(img, radius=r)`
/// for z = 1.
pub fn ball_erode(src: &[f32], w: usize, h: usize, radius: f64, z: f64, stop: &Stop) -> Res<Vec<f32>> {
    ball_pass(src, w, h, &ball(radius, 1.0, z), true, stop)
}

/// How much to shrink the image first. Like ImageJ, large balls work on a smaller image, so
/// the ball never covers more than about 25 pixels across.
pub fn ball_shrink(radius: f64) -> usize {
    if radius <= 12.0 { 1 } else { (radius / 12.0).ceil() as usize }
}

/// Rolling-ball background: the surface reached by a ball rolled under the image (a grey-scale
/// opening). `z` is the height of one grey level relative to one pixel.
pub fn rolling_ball(src: &[f32], w: usize, h: usize, radius: f64, z: f64, stop: &Stop) -> Res<Vec<f32>> {
    let s = ball_shrink(radius);
    if s == 1 {
        let kernel = ball(radius, 1.0, z);
        let e = ball_pass(src, w, h, &kernel, true, stop)?;
        return ball_pass(&e, w, h, &kernel, false, stop);
    }
    // Shrink keeping each block's minimum, so the ball can't rise above dark pixels.
    let (sw, sh) = (w.div_ceil(s), h.div_ceil(s));
    let mut small = vec![f32::INFINITY; sw * sh];
    small.par_chunks_mut(sw).enumerate().for_each(|(j, o)| {
        for y in j * s..((j + 1) * s).min(h) {
            for (v, c) in o.iter_mut().zip(src[y * w..(y + 1) * w].chunks(s)) {
                *v = c.iter().fold(*v, |a, b| lo(a, *b));
            }
        }
    });
    stop.check()?;
    let kernel = ball(radius, s as f64, z);
    let e = ball_pass(&small, sw, sh, &kernel, true, stop)?;
    let d = ball_pass(&e, sw, sh, &kernel, false, stop)?;
    // Back to full size by linear interpolation between block centres, never above the image.
    let at = |c: usize, n: usize| -> (usize, usize, f32) {
        let t = (c as f32 + 0.5) / s as f32 - 0.5;
        let t = t.clamp(0.0, (n - 1) as f32);
        let a = t as usize;
        let b = (a + 1).min(n - 1);
        (a, b, t - a as f32)
    };
    let xs: Vec<(usize, usize, f32)> = (0..w).map(|x| at(x, sw)).collect();
    let (xs, d) = (&xs, &d);
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().try_for_each(|(y, o)| {
        stop.check()?;
        let (ya, yb, fy) = at(y, sh);
        let (ra, rb) = (&d[ya * sw..(ya + 1) * sw], &d[yb * sw..(yb + 1) * sw]);
        let row = &src[y * w..(y + 1) * w];
        for (x, v) in o.iter_mut().enumerate() {
            let (a, b, fx) = xs[x];
            let top = ra[a] + (ra[b] - ra[a]) * fx;
            let bot = rb[a] + (rb[b] - rb[a]) * fx;
            *v = lo(top + (bot - top) * fy, row[x]);
        }
        Ok::<(), Cancelled>(())
    })?;
    Ok(out)
}

// ---------------------------------------------------------------- CLAHE

const NR_OF_GRAY: usize = 16384;

/// numpy's "reflect" padding (the edge sample is not repeated).
#[inline]
fn mirror(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let p = 2 * (n as isize - 1);
    let m = i.rem_euclid(p);
    if m < n as isize { m as usize } else { (p - m) as usize }
}

/// Same steps as skimage's `clip_histogram`.
fn clip_histogram(hist: &mut [i64], clip: i64) {
    let n = hist.len() as i64;
    let mut excess = 0i64;
    for v in hist.iter_mut() {
        if *v > clip {
            excess += *v - clip;
            *v = clip;
        }
    }
    let incr = excess / n;
    let upper = clip - incr;
    for v in hist.iter_mut() {
        if *v < upper {
            excess -= incr;
            *v += incr;
        } else if *v < clip {
            excess += *v - clip;
            *v = clip;
        }
    }
    while excess > 0 {
        let before = excess;
        for index in 0..hist.len() {
            let under = hist.iter().filter(|v| **v < clip).count() as i64;
            let step = (under / excess).max(1) as usize;
            let snapshot: Vec<bool> = hist.iter().map(|v| *v < clip).collect();
            let mut i = index;
            while i < hist.len() {
                if snapshot[i] {
                    hist[i] += 1;
                    excess -= 1;
                }
                i += step;
            }
            if excess <= 0 {
                break;
            }
        }
        if before == excess {
            break;
        }
    }
}

/// Contrast-limited adaptive histogram equalisation following
/// `skimage.exposure.equalize_adapthist`. Values between `lo_v` and `hi_v` are equalised; the
/// result runs from 0 to 1. `kw`, `kh`: size of the contextual regions in pixels.
#[allow(clippy::too_many_arguments)]
pub fn clahe(src: &[f32], w: usize, h: usize, lo_v: f32, hi_v: f32, kw: usize, kh: usize, clip_limit: f64, nbins: usize, stop: &Stop) -> Res<Vec<f32>> {
    let span = (hi_v as f64 - lo_v as f64).max(1e-30);
    // skimage goes through uint16, then stretches that to 14 bits.
    let u16s: Vec<u16> = src.par_iter().map(|v| ((((*v as f64 - lo_v as f64) / span).clamp(0.0, 1.0) * 65535.0).round()) as u16).collect();
    let (qmin, qmax) = u16s.par_iter().fold(|| (u16::MAX, 0u16), |(a, b), &v| (a.min(v), b.max(v))).reduce(|| (u16::MAX, 0), |p, q| (p.0.min(q.0), p.1.max(q.1)));
    let qspan = (qmax as f64 - qmin as f64).max(1.0);
    let gray: Vec<u16> = u16s.par_iter().map(|&v| (((v as f64 - qmin as f64) / qspan * (NR_OF_GRAY - 1) as f64).round()) as u16).collect();
    drop(u16s);
    stop.check()?;
    // Pad to a whole number of regions, starting half a region early.
    let (px0, py0) = (kw / 2, kh / 2);
    let px1 = (kw - w % kw) % kw + kw.div_ceil(2);
    let py1 = (kh - h % kh) % kh + kh.div_ceil(2);
    let (pw, ph) = (w + px0 + px1, h + py0 + py1);
    let bin_size = 1 + NR_OF_GRAY / nbins;
    let mut img = vec![0u16; pw * ph];
    img.par_chunks_mut(pw).enumerate().for_each(|(j, o)| {
        let sy = mirror(j as isize - py0 as isize, h);
        for (i, v) in o.iter_mut().enumerate() {
            let sx = mirror(i as isize - px0 as isize, w);
            *v = gray[sy * w + sx] / bin_size as u16;
        }
    });
    drop(gray);
    stop.check()?;
    let (nhx, nhy) = ((pw / kw).saturating_sub(1).max(1), (ph / kh).saturating_sub(1).max(1));
    let elements = kw * kh;
    let clim = if clip_limit > 0.0 { ((clip_limit * elements as f64) as i64).max(1) } else { elements as i64 };
    // A grey-level map for each region.
    let mut maps = vec![0u16; nhx * nhy * nbins];
    let img_r = &img;
    maps.par_chunks_mut(nbins).enumerate().try_for_each(|(idx, m)| {
        stop.check()?;
        let (ry, rx) = (idx / nhx, idx % nhx);
        let mut hist = vec![0i64; nbins];
        let (ys, xs) = (kh / 2 + ry * kh, kw / 2 + rx * kw);
        for y in ys..(ys + kh).min(ph) {
            for &v in &img_r[y * pw + xs..y * pw + (xs + kw).min(pw)] {
                hist[v as usize] += 1;
            }
        }
        clip_histogram(&mut hist, clim);
        let f = (NR_OF_GRAY - 1) as f64 / elements as f64;
        let mut c = 0i64;
        for (o, v) in m.iter_mut().zip(&hist) {
            c += *v;
            *o = ((c as f64 * f).min((NR_OF_GRAY - 1) as f64)) as u16;
        }
        Ok::<(), Cancelled>(())
    })?;
    // Interpolate between the four regions around each pixel. Region indices are offset by one,
    // with the outermost maps repeated.
    let (npx, npy) = (pw / kw, ph / kh);
    let map_at = |ry: isize, rx: isize| -> &[u16] {
        let y = (ry - 1).clamp(0, nhy as isize - 1) as usize;
        let x = (rx - 1).clamp(0, nhx as isize - 1) as usize;
        &maps[(y * nhx + x) * nbins..(y * nhx + x + 1) * nbins]
    };
    let mut res = vec![0u16; w * h];
    res.par_chunks_mut(w).enumerate().try_for_each(|(y, o)| {
        stop.check()?;
        let py = y + py0;
        let by = (py / kh).min(npy - 1);
        let cy = (py - by * kh) as f32 / kh as f32;
        for (x, v) in o.iter_mut().enumerate() {
            let px = x + px0;
            let bx = (px / kw).min(npx - 1);
            let cx = (px - bx * kw) as f32 / kw as f32;
            let g = img_r[py * pw + px] as usize;
            let (by, bx) = (by as isize, bx as isize);
            // Each term is truncated to float32 before summing, as in skimage.
            let a = map_at(by, bx)[g] as f32 * ((1.0 - cy) * (1.0 - cx));
            let b = map_at(by, bx + 1)[g] as f32 * ((1.0 - cy) * cx);
            let c = map_at(by + 1, bx)[g] as f32 * (cy * (1.0 - cx));
            let d = map_at(by + 1, bx + 1)[g] as f32 * (cy * cx);
            *v = (a + b + c + d) as u16;
        }
        Ok::<(), Cancelled>(())
    })?;
    let (rmin, rmax) = res.par_iter().fold(|| (u16::MAX, 0u16), |(a, b), &v| (a.min(v), b.max(v))).reduce(|| (u16::MAX, 0), |p, q| (p.0.min(q.0), p.1.max(q.1)));
    let rs = (rmax as f32 - rmin as f32).max(1.0);
    Ok(res.par_iter().map(|&v| (v as f32 - rmin as f32) / rs).collect())
}

// ---------------------------------------------------------------- non-local means

/// Noise level from the image's fine detail (Immerkaer 1996).
pub fn estimate_noise(src: &[f32], w: usize, h: usize) -> f64 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let sum: f64 = (1..h - 1)
        .into_par_iter()
        .map(|y| {
            let (a, b, c) = (&src[(y - 1) * w..y * w], &src[y * w..(y + 1) * w], &src[(y + 1) * w..(y + 2) * w]);
            (1..w - 1).map(|x| ((a[x - 1] + a[x + 1] + c[x - 1] + c[x + 1]) as f64 - 2.0 * (a[x] + c[x] + b[x - 1] + b[x + 1]) as f64 + 4.0 * b[x] as f64).abs()).sum::<f64>()
        })
        .sum();
    sum * (std::f64::consts::PI / 2.0).sqrt() / (6.0 * (w - 2) as f64 * (h - 2) as f64)
}

multiversion! {
    /// exp(-x) for x >= 0, zero from x = 5 (skimage's cut-off), written so it vectorises.
    fn weights_row(d: &[f32], out: &mut [f32], sub: f32, scale: f32) {
        for (o, v) in out.iter_mut().zip(d) {
            let x = hi((*v - sub) * scale, 0.0);
            // 2^-n x exp(-r), with r in [0, ln 2).
            let t = x * std::f32::consts::LOG2_E;
            let n = t as i32;
            let r = (t - n as f32) * std::f32::consts::LN_2;
            let p = 1.0 + r * (-1.0 + r * (0.5 + r * (-0.16666667 + r * (0.041666668 - r * 0.008333334))));
            let e = f32::from_bits(((127 - n.min(126)) as u32) << 23) * p;
            *o = if x < 5.0 { e } else { 0.0 };
        }
    }
}

multiversion! {
    fn accumulate(sum: &mut [f32], wt: &mut [f32], g: &[f32], other: &[f32]) {
        for ((s, t), (w, v)) in sum.iter_mut().zip(wt.iter_mut()).zip(g.iter().zip(other)) {
            *s += *w * *v;
            *t += *w;
        }
    }
}

multiversion! {
    fn diff2(o: &mut [f32], a: &[f32], b: &[f32]) {
        for ((d, x), y) in o.iter_mut().zip(a).zip(b) {
            let e = *x - *y;
            *d = e * e;
        }
    }
}

multiversion! {
    fn add_row(o: &mut [f32], a: &[f32]) {
        for (d, x) in o.iter_mut().zip(a) {
            *d += *x;
        }
    }
}

multiversion! {
    /// The running column sum moved down a row (if `step`: `add` in, `take` out), its weights
    /// (as `weights_row`), and both added into `sum` and `wt` (as `accumulate`), in one pass.
    #[allow(clippy::too_many_arguments)]
    fn fused_row(col: &mut [f64], add: &[f32], take: &[f32], g: &mut [f32], sum: &mut [f32], wt: &mut [f32], other: &[f32], norm: f32, sub: f32, scale: f32, step: bool) {
        let n = col.len();
        let (add, take, g, sum, wt, other) = (&add[..n], &take[..n], &mut g[..n], &mut sum[..n], &mut wt[..n], &other[..n]);
        for i in 0..n {
            if step {
                col[i] += add[i] as f64 - take[i] as f64;
            }
            let x = hi((col[i] as f32 * norm - sub) * scale, 0.0);
            // 2^-k x exp(-r), with r in [0, ln 2), as weights_row.
            let t = x * std::f32::consts::LOG2_E;
            let k = t as i32;
            let r = (t - k as f32) * std::f32::consts::LN_2;
            let p = 1.0 + r * (-1.0 + r * (0.5 + r * (-0.16666667 + r * (0.041666668 - r * 0.008333334))));
            let e = f32::from_bits(((127 - k.min(126)) as u32) << 23) * p;
            let e = if x < 5.0 { e } else { 0.0 };
            g[i] = e;
            sum[i] += e * other[i];
            wt[i] += e;
        }
    }
}

multiversion! {
    fn sum_rows(o: &mut [f32], a: &[f32], b: &[f32]) {
        for ((d, x), y) in o.iter_mut().zip(a).zip(b) {
            *d = *x + *y;
        }
    }
}

/// `out[i]` = the sum of `a[i..i + side]`, put together from sums of 1, 2, 4, 8... values (one per
/// set bit of `side`), each made from the last: 11 values take 5 additions a value, not 10.
/// `pa` and `pb` hold the sums of each width in turn.
fn box_sum(out: &mut [f32], a: &[f32], side: usize, pa: &mut Vec<f32>, pb: &mut Vec<f32>) {
    let n = out.len();
    let (mut width, mut off, mut first) = (1, 0, true);
    // Which holds the sums of `width` values: 0 `a` itself, 1 `pa`, 2 `pb`.
    let mut at = 0;
    loop {
        let cur: &[f32] = [a, &pa[..], &pb[..]][at];
        if side & width != 0 {
            if first {
                out.copy_from_slice(&cur[off..off + n]);
                first = false;
            } else {
                add_row(out, &cur[off..off + n]);
            }
            off += width;
        }
        if width * 2 > side {
            return;
        }
        let len = cur.len() - width;
        // The sums of twice the width, into the buffer not being read.
        match at {
            0 => {
                pa.resize(len, 0.0);
                sum_rows(pa, &a[..len], &a[width..width + len]);
                at = 1;
            }
            1 => {
                pb.resize(len, 0.0);
                sum_rows(pb, &pa[..len], &pa[width..width + len]);
                at = 2;
            }
            _ => {
                pa.resize(len, 0.0);
                sum_rows(pa, &pb[..len], &pb[width..width + len]);
                at = 1;
            }
        }
        width *= 2;
    }
}

multiversion! {
    fn add_scaled(o: &mut [f32], a: &[f32], k: f32) {
        for (d, x) in o.iter_mut().zip(a) {
            *d += *x * k;
        }
    }
}

/// Fast non-local means. Every pixel becomes a weighted mean of the pixels in a (2d+1)² search
/// window; a pixel's weight is exp(-max(D - 2 sigma², 0) / h²), with D the mean squared
/// difference between the (2p+1)² patches around the two pixels. As in skimage's fast mode.
/// `progress` is called with the fraction done.
#[allow(clippy::too_many_arguments)]
pub fn nlm(src: &[f32], w: usize, h: usize, p: usize, d: usize, strength: f64, sigma: f64, stop: &Stop, progress: &(dyn Fn(f64) + Sync)) -> Res<Vec<f32>> {
    nlm_shaped(src, w, h, p, d, strength, sigma, false, false, stop, progress)
}

/// As [`nlm`], optionally weighting each patch by a Gaussian and searching a circle.
#[allow(clippy::too_many_arguments)]
pub fn nlm_shaped(src: &[f32], w: usize, h: usize, p: usize, d: usize, strength: f64, sigma: f64, gauss_patch: bool, circle: bool, stop: &Stop, progress: &(dyn Fn(f64) + Sync)) -> Res<Vec<f32>> {
    // Tiles of 256 px: at 2048², patch 11 and search 31 took 370 ms against 465 with 128 on an
    // M4 Pro, the default settings 38 against 41 to 53. Ryzen 9 9950X, 32 threads: 311 against
    // 407 ms, 40 against 44; 2 threads 2.5 s against 3.2. 192 and 384 were slower on 32 threads.
    const TILE: usize = 256;
    let m = d + p;
    let side = 2 * p + 1;
    let scale = (1.0 / (strength * strength).max(1e-30)) as f32;
    let sub = (2.0 * sigma * sigma) as f32;
    // Weights across a patch: all equal, or Gaussian with sigma = a third of its width.
    let pw: Vec<f32> = (0..side)
        .map(|k| if gauss_patch { let x = k as f64 - p as f64; let s = side as f64 / 3.0; (-x * x / (2.0 * s * s)).exp() as f32 } else { 1.0 })
        .collect();
    let pw_sum: f32 = pw.iter().sum();
    let norm = 1.0 / (pw_sum * pw_sum);
    let pw = &pw;
    let mut offsets = Vec::new();
    for dy in 0..=d as isize {
        for dx in -(d as isize)..=d as isize {
            if (dy > 0 || dx > 0) && (!circle || dx * dx + dy * dy <= (d * d) as isize) {
                offsets.push((dy, dx));
            }
        }
    }
    let total = h.div_ceil(TILE) * w.div_ceil(TILE);
    let done = AtomicUsize::new(0);
    let offsets = &offsets;
    let mut out = vec![0f32; w * h];
    let nbx = w.div_ceil(TILE);
    let out_at = OutPtr(out.as_mut_ptr());
    let out_at = &out_at;
    // Tiles handed out one at a time, not bands of rows: a 4096 px image's 32 bands left some of
    // 14 cores idle. Each thread keeps its buffers from tile to tile (`NLM_BUFFERS`).
    (0..total).into_par_iter().with_max_len(1).try_for_each(|t| NLM_BUFFERS.with(|cell| {
        let mut bf = cell.borrow_mut();
        let NlmBuffers { reg, sum, wt, sq, box_x, boxed, g, col, pa, pb } = &mut *bf;
        {
            stop.check()?;
            let (y0, x0) = ((t / nbx) * TILE, (t % nbx) * TILE);
            let (y1, x1) = ((y0 + TILE).min(h), (x0 + TILE).min(w));
            let (tw, th) = (x1 - x0, y1 - y0);
            // The tile plus the search window: results here receive weights from both ends of
            // each pixel pair. `reg` adds the patch margin and one more search offset.
            let (ew, eh) = (tw + 2 * d, th + 2 * d);
            let (rw, rh) = (tw + 2 * (m + d), th + 2 * (m + d));
            reg.resize(rw * rh, 0f32);
            for j in 0..rh {
                let sy = reflect(y0 as isize + j as isize - (m + d) as isize, h);
                let row = &src[sy * w..(sy + 1) * w];
                for i in 0..rw {
                    reg[j * rw + i] = row[reflect(x0 as isize + i as isize - (m + d) as isize, w)];
                }
            }
            sum.clear();
            sum.resize(ew * eh, 0f32);
            wt.clear();
            wt.resize(ew * eh, 0f32);
            // A pixel always counts itself with full weight.
            for j in 0..eh {
                for i in 0..ew {
                    let v = reg[(j + m) * rw + i + m];
                    sum[j * ew + i] = v;
                    wt[j * ew + i] = 1.0;
                }
            }
            let (bw, bh) = (ew + 2 * p, eh + 2 * p);
            sq.resize(bw * bh, 0f32);
            box_x.resize(ew * bh, 0f32);
            boxed.resize(ew, 0f32);
            col.resize(ew, 0f64);
            g.resize(ew, 0f32);
            for &(dy, dx) in offsets {
                // Squared differences between each pixel and the one at the offset.
                let bx0 = d; // left of the patch area in `reg`
                for j in 0..bh {
                    let ra = (j + d) * rw + bx0;
                    let rb = ((j + d) as isize + dy) as usize * rw + (bx0 as isize + dx) as usize;
                    diff2(&mut sq[j * bw..(j + 1) * bw], &reg[ra..ra + bw], &reg[rb..rb + bw]);
                }
                // Sum across the patch.
                for j in 0..bh {
                    let o = &mut box_x[j * ew..(j + 1) * ew];
                    if gauss_patch {
                        o.copy_from_slice(&sq[j * bw..j * bw + ew]);
                        o.iter_mut().for_each(|v| *v *= pw[0]);
                        for k in 1..side {
                            add_scaled(o, &sq[j * bw + k..j * bw + k + ew], pw[k]);
                        }
                    } else {
                        box_sum(o, &sq[j * bw..(j + 1) * bw], side, pa, pb);
                    }
                }
                let (ody, odx) = (dy as usize, dx);
                for j in 0..eh {
                    // Pixel (i, j) gets the value at (i + dx, j + dy) and the reverse.
                    let (a0, b0) = ((j + m) * rw + m, (j + m + ody) * rw);
                    let bo = (m as isize + odx) as usize;
                    let (sj, wj, other) = (&mut sum[j * ew..(j + 1) * ew], &mut wt[j * ew..(j + 1) * ew], &reg[b0 + bo..b0 + bo + ew]);
                    if gauss_patch {
                        boxed.copy_from_slice(&box_x[j * ew..(j + 1) * ew]);
                        boxed.iter_mut().for_each(|v| *v *= pw[0]);
                        for k in 1..side {
                            add_scaled(boxed, &box_x[(j + k) * ew..(j + k + 1) * ew], pw[k]);
                        }
                        for v in boxed.iter_mut() {
                            *v *= norm;
                        }
                        weights_row(boxed, g, sub, scale);
                        accumulate(sj, wj, g, other);
                    } else if j == 0 {
                        // Down the columns as a running sum: the row entering added, the row
                        // leaving taken away, instead of adding all `side` rows each time; the
                        // weights and their sums in the same pass.
                        // In 64-bit: a bright pixel's squares (about 1e13 for a 16-bit hot pixel)
                        // pass through the running sum, and in 32-bit their rounding stayed in it
                        // for every row below, a weight wrong by up to the whole.
                        for (i, c) in col.iter_mut().enumerate() {
                            *c = (0..side).map(|k| box_x[k * ew + i] as f64).sum();
                        }
                        fused_row(col, &box_x[..ew], &box_x[..ew], g, sj, wj, other, norm, sub, scale, false);
                    } else {
                        fused_row(col, &box_x[(j + side - 1) * ew..(j + side) * ew], &box_x[(j - 1) * ew..j * ew], g, sj, wj, other, norm, sub, scale, true);
                    }
                    if j + ody < eh {
                        // The reverse direction, clipped to the stored area.
                        let t = j + ody;
                        let (ox0, gx0) = if odx >= 0 { (odx as usize, 0) } else { (0, (-odx) as usize) };
                        let n = ew - odx.unsigned_abs();
                        accumulate(&mut sum[t * ew + ox0..t * ew + ox0 + n], &mut wt[t * ew + ox0..t * ew + ox0 + n], &g[gx0..gx0 + n], &reg[a0 + gx0..a0 + gx0 + n]);
                    }
                }
            }
            for j in 0..th {
                // SAFETY: each tile writes only its own pixels.
                let o = unsafe { std::slice::from_raw_parts_mut(out_at.0.add((y0 + j) * w + x0), tw) };
                let (s, t) = (&sum[(j + d) * ew + d..(j + d) * ew + d + tw], &wt[(j + d) * ew + d..(j + d) * ew + d + tw]);
                for ((v, a), b) in o.iter_mut().zip(s).zip(t) {
                    *v = *a / *b;
                }
            }
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            progress(n as f64 / total as f64);
        }
        Ok::<(), Cancelled>(())
    }))?;
    Ok(out)
}

thread_local! {
    /// Each thread's non-local means buffers, kept from tile to tile and from run to run. Made
    /// for each tile (one at a time to a thread, so rayon's per-task set-up ran for each), they
    /// came fresh from the system each time: with mimalloc, which hands freed memory back after
    /// 10 ms, patch 11 and search 31 at 4096 px took 1.8-2.0 s instead of 1.2.
    static NLM_BUFFERS: std::cell::RefCell<NlmBuffers> = std::cell::RefCell::new(NlmBuffers::default());
}

/// A non-local means worker's buffers, kept from tile to tile.
#[derive(Default)]
struct NlmBuffers {
    reg: Vec<f32>,
    sum: Vec<f32>,
    wt: Vec<f32>,
    sq: Vec<f32>,
    box_x: Vec<f32>,
    boxed: Vec<f32>,
    g: Vec<f32>,
    col: Vec<f64>,
    pa: Vec<f32>,
    pb: Vec<f32>,
}

/// The output, written by tiles that never overlap.
struct OutPtr(*mut f32);
// SAFETY: each tile writes a part of the output no other tile writes.
unsafe impl Sync for OutPtr {}

#[cfg(test)]
mod nlm_tests {
    use super::*;

    /// Non-local means worked out directly from its definition, one pixel at a time.
    #[allow(clippy::too_many_arguments)]
    fn nlm_direct(src: &[f32], w: usize, h: usize, p: usize, d: usize, strength: f64, sigma: f64, gauss_patch: bool, circle: bool) -> Vec<f32> {
        let side = 2 * p + 1;
        let pw: Vec<f64> = (0..side).map(|k| if gauss_patch { let x = k as f64 - p as f64; let s = side as f64 / 3.0; (-x * x / (2.0 * s * s)).exp() } else { 1.0 }).collect();
        let pw_sum: f64 = pw.iter().sum();
        let v = |x: isize, y: isize| src[reflect(y, h) * w + reflect(x, w)] as f64;
        let mut out = vec![0f32; w * h];
        for y in 0..h as isize {
            for x in 0..w as isize {
                let (mut s, mut t) = (v(x, y), 1.0);
                for dy in -(d as isize)..=d as isize {
                    for dx in -(d as isize)..=d as isize {
                        if (dx, dy) == (0, 0) || circle && dx * dx + dy * dy > (d * d) as isize {
                            continue;
                        }
                        let mut dist = 0.0;
                        for j in 0..side {
                            for i in 0..side {
                                let (oi, oj) = (i as isize - p as isize, j as isize - p as isize);
                                let e = v(x + oi, y + oj) - v(x + dx + oi, y + dy + oj);
                                dist += pw[i] * pw[j] * e * e;
                            }
                        }
                        let a = ((dist / (pw_sum * pw_sum) - 2.0 * sigma * sigma) / (strength * strength)).max(0.0);
                        let wt = if a < 5.0 { (-a).exp() } else { 0.0 };
                        s += wt * v(x + dx, y + dy);
                        t += wt;
                    }
                }
                out[y as usize * w + x as usize] = (s / t) as f32;
            }
        }
        out
    }

    #[test]
    fn a_hot_pixel_leaves_no_error_in_the_rows_below_it() {
        // Quiet 16-bit counts with one hot pixel near the top of the first tile: its squared
        // differences (about 4e9) pass through the running column sums and must not stay there.
        let (w, h) = (140, 140);
        let mut seed = 99u32;
        let mut src: Vec<f32> = (0..w * h)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                1000.0 + 300.0 * (x * 0.9).sin() * (y * 0.7).cos() + (seed >> 24) as f32 * 0.05
            })
            .collect();
        for x in [20, 40, 60, 80] {
            src[5 * w + x] = 4.0e6;
        }
        // The noise the image has (the hot pixels would inflate an estimate from the image).
        let sigma = 3.7;
        let got = nlm_shaped(&src, w, h, 2, 5, 0.8 * sigma, sigma, false, false, &Stop::never(), &|_| {}).unwrap();
        let want = nlm_direct(&src, w, h, 2, 5, 0.8 * sigma, sigma, false, false);
        // Well below the hot pixel's rows, where any error left in the sums would show.
        let worst = (40 * w..h * w).map(|i| (got[i] - want[i]).abs()).fold(0f32, f32::max);
        assert!(worst < 0.05, "off by {worst} below the hot pixel");
    }

    #[test]
    fn box_sums_match_adding_each_window() {
        let a: Vec<f32> = (0..80).map(|i| ((i * 37) % 11) as f32 - 3.0).collect();
        let (mut pa, mut pb) = (vec![], vec![]);
        for side in 1..=23 {
            let n = a.len() + 1 - side;
            let mut out = vec![0f32; n];
            box_sum(&mut out, &a, side, &mut pa, &mut pb);
            for i in 0..n {
                assert_eq!(out[i], a[i..i + side].iter().sum::<f32>(), "width {side} at {i}");
            }
        }
    }

    #[test]
    fn non_local_means_matches_its_definition() {
        // Larger than one 128 px tile, with a lattice, a step and noise, so weights vary.
        let (w, h) = (150, 133);
        let mut seed = 12345u32;
        let src: Vec<f32> = (0..w * h)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                100.0 + 40.0 * (x * 0.7).sin() * (y * 0.5).cos() + if x > 70.0 { 30.0 } else { 0.0 } + (seed >> 24) as f32 * 0.1
            })
            .collect();
        let sigma = estimate_noise(&src, w, h);
        for (p, d, gauss, circle) in [(2, 5, false, false), (5, 7, false, true), (2, 4, true, false), (1, 3, false, false)] {
            let got = nlm_shaped(&src, w, h, p, d, 0.8 * sigma, sigma, gauss, circle, &Stop::never(), &|_| {}).unwrap();
            let want = nlm_direct(&src, w, h, p, d, 0.8 * sigma, sigma, gauss, circle);
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 2e-3, "patch {p} search {d} gaussian {gauss} circle {circle}: off by {worst}");
        }
    }
}
