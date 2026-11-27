//! Peak search: the same peaks as `skimage.feature.peak_local_max` with `exclude_border=False`,
//! in the same order (brightest first, ties in reading order).
//!
//! A pixel is a peak when it is above the threshold and equals the maximum of the square of
//! side `2 * min_distance + 1` around it. Most pixels fail against one of their 8 neighbours,
//! so those are ruled out first and only the survivors are checked against the full square.
//! When many pixels survive (flat, saturated areas), a sliding maximum filter is used instead,
//! whose cost does not depend on `min_distance`.

use rayon::prelude::*;

use crate::{Control, Error};

const HIST_BINS: usize = 1 << 16;
/// Values are collected for an exact pick once the search has narrowed to this many.
const COLLECT_MAX: usize = 1 << 22;
const CHUNK: usize = 1 << 16;

/// Lowest and highest value. Fails if any value is NaN or infinite.
#[allow(clippy::eq_op)] // `v - v` is the check: it is 0 for every finite value.
pub fn value_range(data: &[f32]) -> Result<(f32, f32), Error> {
    let (lo, hi, bad) = data
        .par_chunks(CHUNK)
        .map(|c| {
            let (mut lo, mut hi, mut acc) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f32);
            for &v in c {
                lo = lo.min(v);
                hi = hi.max(v);
                acc += v - v; // stays 0 unless a value is NaN or infinite
            }
            (lo, hi, acc != 0.0)
        })
        .reduce(|| (f32::INFINITY, f32::NEG_INFINITY, false), |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 || b.2));
    if bad {
        return Err(Error::Invalid("the image contains NaN or infinite values".into()));
    }
    Ok((lo, hi))
}

/// The values at sorted positions `i` and `i + 1`, without copying or sorting the whole image:
/// histograms narrow the range until few enough values remain to sort.
fn order_pair(data: &[f32], i: usize, lo: f32, hi: f32) -> (f32, f32) {
    let last = data.len() - 1;
    let j = (i + 1).min(last);
    let (mut a, mut b) = (lo, hi);
    let mut below = 0usize; // values under `a`
    loop {
        let inside: usize = data.par_chunks(CHUNK).map(|c| c.iter().filter(|&&v| v >= a && v <= b).count()).sum();
        if inside <= COLLECT_MAX || a >= b {
            if a >= b {
                return (a, a);
            }
            let mut vals: Vec<f32> = data.par_iter().copied().filter(|&v| v >= a && v <= b).collect();
            vals.par_sort_unstable_by(f32::total_cmp);
            return (vals[i - below], vals[j - below]);
        }
        let scale = HIST_BINS as f64 / (b as f64 - a as f64);
        let bin = |v: f32| (((v as f64 - a as f64) * scale) as usize).min(HIST_BINS - 1);
        let hist = data
            .par_chunks(CHUNK)
            .fold(
                || vec![0u64; HIST_BINS],
                |mut h, c| {
                    for &v in c {
                        if v >= a && v <= b {
                            h[bin(v)] += 1;
                        }
                    }
                    h
                },
            )
            .reduce(
                || vec![0u64; HIST_BINS],
                |mut x, y| {
                    x.iter_mut().zip(&y).for_each(|(p, q)| *p += q);
                    x
                },
            );
        // The bins holding positions i and j, and how many values lie before the first.
        let (mut seen, mut first, mut end, mut under) = (below, None, HIST_BINS - 1, below);
        for (k, &n) in hist.iter().enumerate() {
            let n = n as usize;
            if first.is_none() && i < seen + n {
                first = Some(k);
                under = seen;
            }
            if j < seen + n {
                end = k;
                break;
            }
            seen += n;
        }
        let first = first.unwrap_or(end);
        // In different bins, position i is the last value of its bin and j the first of its own.
        // Taking them directly also ends the search when the range can't narrow, as when two
        // large groups of equal values meet exactly at i and j.
        if first != end {
            return data
                .par_chunks(CHUNK)
                .map(|c| {
                    let (mut x, mut y) = (f32::NEG_INFINITY, f32::INFINITY);
                    for &v in c {
                        if v >= a && v <= b {
                            let k = bin(v);
                            if k == first {
                                x = x.max(v);
                            } else if k == end {
                                y = y.min(v);
                            }
                        }
                    }
                    (x, y)
                })
                .reduce(|| (f32::NEG_INFINITY, f32::INFINITY), |p, q| (p.0.max(q.0), p.1.min(q.1)));
        }
        // Narrow to the actual values in that bin, so rounding of bin edges loses nothing.
        let (na, nb) = data
            .par_chunks(CHUNK)
            .map(|c| {
                let (mut l, mut h) = (f32::INFINITY, f32::NEG_INFINITY);
                for &v in c {
                    if v >= a && v <= b {
                        let k = bin(v);
                        if k >= first && k <= end {
                            l = l.min(v);
                            h = h.max(v);
                        }
                    }
                }
                (l, h)
            })
            .reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |x, y| (x.0.min(y.0), x.1.max(y.1)));
        below = under;
        a = na;
        b = nb;
    }
}

/// `numpy.percentile(data, q)` with its default linear interpolation.
#[allow(clippy::eq_op)] // numpy's own sum, kept term for term so the result matches it exactly.
pub fn percentile(data: &[f32], q: f64) -> Result<f64, Error> {
    if data.is_empty() {
        return Err(Error::Invalid("empty image".into()));
    }
    let (lo, hi) = value_range(data)?;
    if lo == hi {
        return Ok(lo as f64);
    }
    let n = data.len() as f64;
    let quant = q / 100.0;
    let virt = n * quant + (1.0 + quant * (1.0 - 1.0 - 1.0)) - 1.0;
    let prev = virt.floor().max(0.0);
    let t = virt - prev;
    let (a, b) = order_pair(data, (prev as usize).min(data.len() - 1), lo, hi);
    let diff = (b - a) as f64;
    Ok(if t >= 0.5 { b as f64 - diff * (1.0 - t) } else { a as f64 + diff * t })
}

/// The threshold used by the Python app: `threshold_rel` times the 99.9th percentile, so one hot
/// pixel cannot raise the bar for every real column.
pub fn robust_threshold(sm: &[f32], threshold_rel: f64) -> Result<f32, Error> {
    Ok((threshold_rel * percentile(sm, 99.9)?) as f32)
}

/// Candidates of one row: above the threshold and not below any of the 8 neighbours.
fn row_candidates(sm: &[f32], w: usize, h: usize, y: usize, thr: f32, out: &mut Vec<u32>) {
    let mid = &sm[y * w..(y + 1) * w];
    let u = y.saturating_sub(1);
    let d = (y + 1).min(h - 1);
    let up = &sm[u * w..(u + 1) * w];
    let down = &sm[d * w..(d + 1) * w];
    for (x, &v) in mid.iter().enumerate() {
        if v <= thr {
            continue;
        }
        let l = x.saturating_sub(1);
        let r = (x + 1).min(w - 1);
        let mut ok = true;
        for i in l..=r {
            ok &= up[i] <= v;
            ok &= mid[i] <= v;
            ok &= down[i] <= v;
        }
        if ok {
            out.push(x as u32);
        }
    }
}

#[inline]
fn is_window_max(sm: &[f32], w: usize, h: usize, y: usize, x: usize, d: usize) -> bool {
    let v = sm[y * w + x];
    let (y0, y1) = (y.saturating_sub(d), (y + d).min(h - 1));
    let (x0, x1) = (x.saturating_sub(d), (x + d).min(w - 1));
    for yy in y0..=y1 {
        let mut hit = false;
        for &u in &sm[yy * w + x0..=yy * w + x1] {
            hit |= u > v;
        }
        if hit {
            return false;
        }
    }
    true
}

/// Sliding maximum over `2 * d + 1` samples (van Herk), edges clipped.
fn sliding_max(line: &[f32], d: usize, out: &mut [f32], g: &mut Vec<f32>, hh: &mut Vec<f32>) {
    let n = line.len();
    let size = 2 * d + 1;
    let total = n + 2 * d;
    g.resize(total, 0.0);
    hh.resize(total, 0.0);
    let at = |i: usize| line[i.saturating_sub(d).min(n - 1)];
    for i in 0..total {
        g[i] = if i % size == 0 { at(i) } else { g[i - 1].max(at(i)) };
    }
    for i in (0..total).rev() {
        hh[i] = if i == total - 1 || (i + 1) % size == 0 { at(i) } else { hh[i + 1].max(at(i)) };
    }
    for (i, o) in out.iter_mut().enumerate() {
        *o = hh[i].max(g[i + 2 * d]);
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: used only to write separate columns from separate threads.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// Peaks per row by a full maximum filter. Used on flat or saturated images.
fn max_filter_peaks(sm: &[f32], w: usize, h: usize, d: usize, thr: f32, ctl: &Control) -> Result<Vec<Vec<u32>>, Error> {
    let mut rows = vec![0.0f32; sm.len()];
    rows.par_chunks_mut(w).enumerate().try_for_each_init(
        || (Vec::new(), Vec::new()),
        |(g, hh), (y, o)| {
            if y & 63 == 0 {
                ctl.check()?;
            }
            sliding_max(&sm[y * w..(y + 1) * w], d, o, g, hh);
            Ok::<(), Error>(())
        },
    )?;
    // Columns are handled in blocks so the data is read along rows.
    const BLOCK: usize = 64;
    let mut full = vec![0.0f32; sm.len()];
    let ptr = SendPtr(full.as_mut_ptr());
    (0..w.div_ceil(BLOCK)).into_par_iter().try_for_each_init(
        || (vec![0.0f32; h * BLOCK], vec![0.0f32; h], vec![0.0f32; h], Vec::new(), Vec::new()),
        |(buf, line, col, g, hh), b| {
            ctl.check()?;
            let p = ptr;
            let x0 = b * BLOCK;
            let n = BLOCK.min(w - x0);
            for y in 0..h {
                buf[y * BLOCK..y * BLOCK + n].copy_from_slice(&rows[y * w + x0..y * w + x0 + n]);
            }
            for i in 0..n {
                for y in 0..h {
                    line[y] = buf[y * BLOCK + i];
                }
                sliding_max(line, d, col, g, hh);
                for y in 0..h {
                    // SAFETY: each block writes only its own columns, inside the image.
                    unsafe { *p.0.add(y * w + x0 + i) = col[y] };
                }
            }
            Ok::<(), Error>(())
        },
    )?;
    Ok((0..h)
        .into_par_iter()
        .map(|y| {
            let (s, f) = (&sm[y * w..(y + 1) * w], &full[y * w..(y + 1) * w]);
            (0..w).filter(|&x| s[x] > thr && s[x] == f[x]).map(|x| x as u32).collect()
        })
        .collect())
}

/// Keeps peaks in order, dropping any closer than `spacing` (in the larger of row and column
/// distance) to one already kept.
fn ensure_spacing(coords: Vec<[u32; 2]>, spacing: usize, w: usize, h: usize) -> Vec<[u32; 2]> {
    let cw = w / spacing + 1;
    let ch = h / spacing + 1;
    let mut head = vec![u32::MAX; cw * ch];
    let mut next: Vec<u32> = Vec::with_capacity(coords.len());
    let mut kept: Vec<[u32; 2]> = Vec::with_capacity(coords.len());
    for c in coords {
        let (y, x) = (c[0] as usize, c[1] as usize);
        let (gy, gx) = (y / spacing, x / spacing);
        let mut clear = true;
        'scan: for yy in gy.saturating_sub(1)..=(gy + 1).min(ch - 1) {
            for xx in gx.saturating_sub(1)..=(gx + 1).min(cw - 1) {
                let mut i = head[yy * cw + xx];
                while i != u32::MAX {
                    let o = kept[i as usize];
                    if (o[0] as usize).abs_diff(y) < spacing && (o[1] as usize).abs_diff(x) < spacing {
                        clear = false;
                        break 'scan;
                    }
                    i = next[i as usize];
                }
            }
        }
        if clear {
            let id = kept.len() as u32;
            next.push(head[gy * cw + gx]);
            head[gy * cw + gx] = id;
            kept.push(c);
        }
    }
    kept
}

/// Local maxima of an already smoothed image, as (row, column), brightest first.
/// `threshold` is an absolute level: see [`robust_threshold`].
pub fn find_peaks(sm: &[f32], w: usize, h: usize, min_distance: usize, threshold: f32, ctl: &Control) -> Result<Vec<[u32; 2]>, Error> {
    assert_eq!(sm.len(), w * h);
    if sm.is_empty() {
        return Ok(Vec::new());
    }
    let d = min_distance.max(1);
    let (lo, hi) = value_range(sm)?;
    if lo == hi {
        return Ok(Vec::new()); // a constant image has no peaks
    }
    let mut per_row: Vec<Vec<u32>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut v = Vec::new();
            if y & 63 != 0 || ctl.check().is_ok() {
                row_candidates(sm, w, h, y, threshold, &mut v);
            }
            v
        })
        .collect();
    ctl.check()?;
    ctl.report("finding peaks", 0.3);
    let n_cand: usize = per_row.iter().map(Vec::len).sum();
    let side = 2 * d + 1;
    if d > 1 && n_cand.saturating_mul(side * side) > sm.len().saturating_mul(8) {
        per_row = max_filter_peaks(sm, w, h, d, threshold, ctl)?;
    } else if d > 1 {
        per_row.par_iter_mut().enumerate().for_each(|(y, xs)| {
            xs.retain(|&x| is_window_max(sm, w, h, y, x as usize, d));
        });
    }
    ctl.check()?;
    ctl.report("finding peaks", 0.7);
    let mut found: Vec<(f32, u32, u32)> = per_row
        .iter()
        .enumerate()
        .flat_map(|(y, xs)| xs.iter().map(move |&x| (sm[y * w + x as usize], y as u32, x)))
        .collect();
    found.par_sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let coords: Vec<[u32; 2]> = found.into_iter().map(|(_, y, x)| [y, x]).collect();
    let out = if d > 1 { ensure_spacing(coords, d, w, h) } else { coords };
    ctl.report("finding peaks", 1.0);
    Ok(out)
}

/// Index in `0..n` for a position past the edges, mirroring without repeating the edge value
/// (numpy's `reflect` padding).
#[inline]
pub(crate) fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let p = i.rem_euclid(period);
    (if p < n as isize { p } else { period - p }) as usize
}

/// Sub-pixel (dy, dx) of each peak, clipped to +-1 px: the intensity centroid of the smoothed
/// image in a square of side `2r + 1`, after subtracting the square's minimum.
pub fn subpixel_offsets(sm: &[f32], w: usize, h: usize, coords: &[[u32; 2]], r: usize) -> Vec<[f32; 2]> {
    let k = 2 * r + 1;
    coords
        .par_iter()
        .map_init(
            || vec![0.0f32; k * k],
            |win, c| {
                let (y, x) = (c[0] as isize, c[1] as isize);
                let mut lo = f32::INFINITY;
                for i in 0..k {
                    let yy = reflect(y + i as isize - r as isize, h);
                    for j in 0..k {
                        let xx = reflect(x + j as isize - r as isize, w);
                        let v = sm[yy * w + xx];
                        win[i * k + j] = v;
                        lo = lo.min(v);
                    }
                }
                let (mut tot, mut sy, mut sx) = (0.0f32, 0.0f32, 0.0f32);
                for i in 0..k {
                    let di = i as f32 - r as f32;
                    for j in 0..k {
                        let v = win[i * k + j] - lo;
                        tot += v;
                        sy += v * di;
                        sx += v * (j as f32 - r as f32);
                    }
                }
                let t = tot.max(1e-9);
                [(sy / t).clamp(-1.0, 1.0), (sx / t).clamp(-1.0, 1.0)]
            },
        )
        .collect()
}
