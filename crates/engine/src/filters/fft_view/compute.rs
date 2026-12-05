//! Making the FFT picture: binning, the magnitude, its levels and histograms, and the difference of two.

use super::*;

/// The binned pixels of `a` (given in pixels of this copy), as `bw` x `bh`.
pub(super) fn binned(p: &Pixels, a: Area, bin: usize) -> (Vec<f32>, usize, usize) {
    let frame = &p.data[p.offset..p.offset + p.w * p.h];
    let (bw, bh) = ((a.w / bin).max(1), (a.h / bin).max(1));
    let mut out = vec![0f32; bw * bh];
    out.par_chunks_mut(bw).enumerate().for_each(|(j, o)| {
        for k in 0..bin {
            let y = a.y0 + j * bin + k;
            if y >= p.h {
                break;
            }
            let row = &frame[y * p.w..(y + 1) * p.w];
            for (i, v) in o.iter_mut().enumerate() {
                for x in a.x0 + i * bin..(a.x0 + (i + 1) * bin).min(p.w) {
                    *v += row[x];
                }
            }
        }
        let g = 1.0 / (bin * bin) as f32;
        for v in o.iter_mut() {
            *v = if v.is_finite() { *v * g } else { 0.0 };
        }
    });
    (out, bw, bh)
}

/// The magnitude of the windowed, padded transform, centred.
pub(super) fn magnitude(src: &[f32], bw: usize, bh: usize, n: usize, window: Window, round: bool, stop: &Stop) -> Res<Vec<f32>> {
    let mut c = src.to_vec();
    if round {
        // The disc (an ellipse, on an area that isn't square) touching the area's edges.
        let (hx, hy) = (((bw.max(2) - 1) as f64 / 2.0), ((bh.max(2) - 1) as f64 / 2.0));
        c.par_chunks_mut(bw).enumerate().for_each(|(y, o)| {
            let dy = (y as f64 - hy) / hy;
            for (x, v) in o.iter_mut().enumerate() {
                let dx = (x as f64 - hx) / hx;
                *v *= window.radial(dx.hypot(dy));
            }
        });
    } else {
        let (wx, wy) = (window.weights(bw), window.weights(bh));
        c.par_chunks_mut(bw).zip(wy.par_iter()).for_each(|(o, b)| {
            for (v, a) in o.iter_mut().zip(&wx) {
                *v *= a * b;
            }
        });
    }
    let sp = fft::rfft2_padded(&c, bw, bh, n, stop)?;
    drop(c);
    stop.check()?;
    Ok(centred(&sp.data, n))
}

/// The magnitude of a real transform with zero frequency moved to the middle. `data` is as
/// `rfft2_padded` leaves it: one row per x frequency from 0 to n / 2, each holding every y
/// frequency. Negative x frequencies are the mirror images of positive ones.
pub(super) fn centred(data: &[fft::C], n: usize) -> Vec<f32> {
    let half = (n / 2) as isize;
    let mut out = vec![0f32; n * n];
    out.par_chunks_mut(CENTRE_BLOCK * n).enumerate().for_each(|(b, block)| {
        let rows = block.len() / n;
        let y0 = (b * CENTRE_BLOCK) as isize - half;
        for px in 0..n {
            let fx = px as isize - half;
            let (kx, sign) = if fx < 0 { (-fx, -1) } else { (fx, 1) };
            let col = &data[kx as usize * n..(kx as usize + 1) * n];
            for r in 0..rows {
                let ky = (sign * (y0 + r as isize)).rem_euclid(n as isize) as usize;
                block[r * n + px] = col[ky].norm();
            }
        }
    });
    out
}

/// The picture for display: at most `MAX_PICTURE` across. Each pixel is the RMS of the FFT pixels
/// it covers, so that a spot keeps its strength.
pub(super) fn reduced(mag: &Arc<Vec<f32>>, n: usize) -> (Arc<Vec<f32>>, usize, usize) {
    let f = n.div_ceil(MAX_PICTURE).max(1);
    if f == 1 {
        return (mag.clone(), n, 1);
    }
    let m = n / f;
    let mut out = vec![0f32; m * m];
    out.par_chunks_mut(m).enumerate().for_each(|(j, o)| {
        for (i, v) in o.iter_mut().enumerate() {
            let mut sum = 0f32;
            for y in j * f..(j + 1) * f {
                for x in i * f..(i + 1) * f {
                    let a = mag[y * n + x];
                    sum += a * a;
                }
            }
            *v = (sum / (f * f) as f32).sqrt();
        }
    });
    (Arc::new(out), m, f)
}

/// Whether picture pixel (x, y) is outside the central disc.
#[inline]
pub(super) fn outside(x: usize, y: usize, centre: f64, r2: f64) -> bool {
    let (dx, dy) = (x as f64 - centre, y as f64 - centre);
    dx * dx + dy * dy > r2
}

/// The limits of a magnitude picture of side `m`, leaving out a disc of radius `dc` around the
/// centre so that the central peak can't set the scale.
pub fn levels(d: &[f32], m: usize, centre: f64, dc: f64) -> Levels {
    let r2 = dc * dc;
    let (min, max) = d
        .par_chunks(m)
        .enumerate()
        .map(|(y, row)| {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for (x, v) in row.iter().enumerate() {
                lo = lo.min(*v);
                if *v > hi && outside(x, y, centre, r2) {
                    hi = *v;
                }
            }
            (lo, hi)
        })
        .reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    let (min, max) = if min.is_finite() && max.is_finite() && max > min { (min, max) } else { (0.0, 1.0) };
    // Log: black at the median, from a sample.
    let step = (m / 512).max(1);
    let mut s: Vec<f32> = (0..m).step_by(step).flat_map(|y| (0..m).step_by(step).filter(move |x| outside(*x, y, centre, r2)).map(move |x| d[y * m + x])).filter(|v| *v > 0.0).collect();
    let log_max = max.max(1e-30).log10();
    let log_min = if s.is_empty() {
        log_max - 1.0
    } else {
        let mid = s.len() / 2;
        s.select_nth_unstable_by(mid, f32::total_cmp).1.log10()
    };
    let log_min = if log_min < log_max { log_min } else { log_max - 1.0 };
    Levels { min, max, log_min, log_max, limit: max.abs().max(min.abs()).max(1e-30) }
}

/// Histograms of a picture, between its Normal limits and between its Log limits.
pub(super) fn histograms(d: &[f32], l: &Levels) -> [Vec<u32>; 2] {
    let step = (d.len() >> 18).max(1);
    let (mut a, mut b) = (vec![0u32; 256], vec![0u32; 256]);
    let (span, log_span) = ((l.max - l.min).max(1e-30), (l.log_max - l.log_min).max(1e-30));
    for v in d.iter().step_by(step) {
        let t = ((v - l.min) / span).clamp(0.0, 1.0).powf(HIST_POWER);
        a[((t * 255.0) as usize).min(255)] += 1;
        if *v > 0.0 {
            let t = (v.log10() - l.log_min) / log_span;
            if (0.0..=1.0).contains(&t) {
                b[((t * 255.0) as usize).min(255)] += 1;
            }
        }
    }
    [a, b]
}

/// A picture as an image the GPU view can draw. Marked so it can't be confused with a file.
pub(super) fn as_loaded(data: Arc<Vec<f32>>, m: usize) -> Arc<Loaded> {
    let key = 3u64 << 62 | NEXT_PICTURE.fetch_add(1, Ordering::Relaxed);
    Arc::new(Loaded {
        key,
        channel: 0,
        path: PathBuf::new(),
        meta: ThumbMeta { w: m, h: m, frames: 1, dtype: "FFT".into(), ..Default::default() },
        data,
        nframes: 1,
        small: Vec::new(),
        small_wh: (0, 0),
        complete: true,
        shown_now: false,
        sorted: Vec::new(),
        hist: Vec::new(),
        hist_range: (0.0, 1.0),
        read_ms: 0.0,
        stats_ms: 0.0,
        version: 0,
    })
}

/// Work out an FFT for display.
pub fn compute(r: &Request, stop: &Stop) -> Res<FftImage> {
    let t = Instant::now();
    let p = &r.pixels;
    let step = p.step.max(1);
    let grid = Grid::new(p.w, p.h, p.nm_per_px.map(|s| s * step as f64), r.padding);
    let whole = Area { x0: 0, y0: 0, w: p.w * step, h: p.h * step };
    let area = r.area.unwrap_or(whole);
    let here = Area {
        x0: (area.x0 / step).min(p.w.saturating_sub(1)),
        y0: (area.y0 / step).min(p.h.saturating_sub(1)),
        w: (area.w / step).clamp(1, p.w),
        h: (area.h / step).clamp(1, p.h),
    };
    let here = Area { w: here.w.min(p.w - here.x0), h: here.h.min(p.h - here.y0), ..here };
    let (src, bw, bh) = binned(p, here, grid.bin);
    stop.check()?;
    let n = grid.n.max(bw).max(bh);
    let mag = Arc::new(magnitude(&src, bw, bh, n, r.window, r.round && r.area.is_some(), stop)?);
    drop(src);
    stop.check()?;
    // In bins of the unpadded transform: the central peak and its first side lobes.
    let dc_radius = ((r.window.lobe() + 2.5) * n as f64 / bw.min(bh).max(1) as f64).max(3.0);
    Ok(finish(mag, n, 1.0 / (n * grid.bin * step) as f64, p.nm_per_px, grid.bin, dc_radius, area, r.area.is_none(), false, t))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish(mag: Arc<Vec<f32>>, n: usize, df: f64, nm_per_px: Option<f64>, bin: usize, dc_radius: f64, area: Area, whole: bool, signed: bool, t: Instant) -> FftImage {
    let (pic, m, reduce) = reduced_any(&mag, n, signed);
    let centre = (n / 2) as f64 / reduce as f64;
    let lv = if signed { signed_levels(&pic, m, centre, dc_radius / reduce as f64) } else { levels(&pic, m, centre, dc_radius / reduce as f64) };
    let hist = if signed { signed_histogram(&pic, lv.limit) } else { histograms(&pic, &lv) };
    let picture = as_loaded(pic, m);
    FftImage { mag, n, df, nm_per_px, bin, dc_radius, picture, reduce, levels: lv, hist, area, whole, signed, ms: t.elapsed().as_secs_f64() * 1e3, spots: OnceLock::new(), polar: OnceLock::new() }
}

/// As [`reduced`], for a signed picture: each pixel is the mean, so that opposite signs can cancel.
pub(super) fn reduced_any(mag: &Arc<Vec<f32>>, n: usize, signed: bool) -> (Arc<Vec<f32>>, usize, usize) {
    if !signed {
        return reduced(mag, n);
    }
    let f = n.div_ceil(MAX_PICTURE).max(1);
    if f == 1 {
        return (mag.clone(), n, 1);
    }
    let m = n / f;
    let mut out = vec![0f32; m * m];
    out.par_chunks_mut(m).enumerate().for_each(|(j, o)| {
        for (i, v) in o.iter_mut().enumerate() {
            let mut sum = 0f32;
            for y in j * f..(j + 1) * f {
                sum += mag[y * n + i * f..y * n + (i + 1) * f].iter().sum::<f32>();
            }
            *v = sum / (f * f) as f32;
        }
    });
    (Arc::new(out), m, f)
}

/// The limit of a signed picture: symmetric, from the largest size outside the central disc. A
/// removed spot is only a few pixels, so this is the maximum rather than a percentile.
pub fn signed_levels(d: &[f32], m: usize, centre: f64, dc: f64) -> Levels {
    let r2 = dc * dc;
    let limit = d
        .par_chunks(m)
        .enumerate()
        .map(|(y, row)| row.iter().enumerate().filter(|(x, v)| v.is_finite() && outside(*x, y, centre, r2)).fold(0f32, |a, (_, v)| a.max(v.abs())))
        .reduce(|| 0.0, f32::max);
    let limit = if limit > 0.0 { limit } else { 1.0 };
    Levels { min: -limit, max: limit, log_min: -limit, log_max: limit, limit }
}

pub(super) fn signed_histogram(d: &[f32], limit: f32) -> [Vec<u32>; 2] {
    let step = (d.len() >> 18).max(1);
    let mut a = vec![0u32; 256];
    for v in d.iter().step_by(step) {
        let t = (v / limit).clamp(-1.0, 1.0) * 0.5 + 0.5;
        a[((t * 255.0) as usize).min(255)] += 1;
    }
    [a.clone(), a]
}

/// |FFT before| minus |FFT after|. Both must have the same grid.
pub fn difference(before: &FftImage, after: &FftImage) -> Option<FftImage> {
    if before.n != after.n || before.df != after.df {
        return None;
    }
    let t = Instant::now();
    let n = before.n;
    let mut out = vec![0f32; n * n];
    out.par_iter_mut().zip(before.mag.par_iter().zip(after.mag.par_iter())).for_each(|(o, (a, b))| *o = a - b);
    Some(finish(Arc::new(out), n, before.df, before.nm_per_px, before.bin, before.dc_radius, before.area, before.whole, true, t))
}
