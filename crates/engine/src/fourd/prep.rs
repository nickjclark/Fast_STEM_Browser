//! 4D filters: changes to the patterns themselves, before detectors, centre of mass, PCA, NMF
//! and SSB.
//!
//! - Hot pixels: pattern pixels far brighter than their neighbours in the mean pattern, left out
//!   like the file's mask.
//! - Centre patterns: the bright disc drifts across the scan as the beam is scanned (descan).
//!   Its centre of mass over the scan is fitted with a plane and each pattern is moved back by
//!   the plane's whole-pixel shift there.
//! - Bin: patterns binned 2 x 2.

use rayon::prelude::*;

use super::{Cell, Detector, Held, HeldData, com, full};
use crate::task::Stop;

/// Pattern pixels brighter in the mean pattern than `ratio` times the median of their eight
/// neighbours (and than the median plus `ratio` times the pattern's typical spread).
pub fn hot_pixels(mean: &[f32], det: [usize; 2], ratio: f32) -> Vec<bool> {
    let (h, w) = (det[0], det[1]);
    let mut sorted: Vec<f32> = mean.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(f32::total_cmp);
    let spread = if sorted.is_empty() { 0.0 } else { (sorted[sorted.len() * 3 / 4] - sorted[sorted.len() / 4]).max(1e-6) };
    (0..h * w)
        .into_par_iter()
        .map(|i| {
            let (y, x) = (i / w, i % w);
            let mut nb: Vec<f32> = Vec::with_capacity(8);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                    if (dy, dx) != (0, 0) && (0..h as i64).contains(&yy) && (0..w as i64).contains(&xx) {
                        nb.push(mean[yy as usize * w + xx as usize]);
                    }
                }
            }
            nb.sort_by(f32::total_cmp);
            let med = nb[nb.len() / 2];
            mean[i] > med * ratio && mean[i] > med + ratio * spread
        })
        .collect()
}

/// The descan: a plane fitted to the centre of mass over `region` across the scan, as each scan
/// position's shift (x, y) in held pattern pixels from the mean position.
pub fn descan(held: &Held, region: &Detector) -> Vec<(f64, f64)> {
    let c = com::com(held, region);
    let [sh, sw] = held.scan;
    let b = held.bin as f64;
    let fit = |v: &[f32]| -> [f64; 3] {
        // Least squares for v = a + bx x + by y, the scan centred so the terms are independent.
        let (mx, my) = ((sw as f64 - 1.0) / 2.0, (sh as f64 - 1.0) / 2.0);
        let (mut sv, mut sxv, mut syv, mut sxx, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (i, val) in v.iter().enumerate() {
            let (x, y) = ((i % sw) as f64 - mx, (i / sw) as f64 - my);
            let val = *val as f64;
            sv += val;
            sxv += x * val;
            syv += y * val;
            sxx += x * x;
            syy += y * y;
        }
        let n = v.len().max(1) as f64;
        [sv / n, if sxx > 0.0 { sxv / sxx } else { 0.0 }, if syy > 0.0 { syv / syy } else { 0.0 }]
    };
    let (fx, fy) = (fit(&c.x), fit(&c.y));
    let (mx, my) = ((sw as f64 - 1.0) / 2.0, (sh as f64 - 1.0) / 2.0);
    (0..sh * sw)
        .map(|i| {
            let (x, y) = ((i % sw) as f64 - mx, (i / sw) as f64 - my);
            ((fx[0] + fx[1] * x + fx[2] * y) / b, (fy[0] + fy[1] * x + fy[2] * y) / b)
        })
        .collect()
}

impl Held {
    /// Each pattern moved back by its shift (x, y) in pattern pixels, rounded to whole pixels:
    /// the pixel at p shows what was at p + shift. Pixels moved in from outside are 0.
    pub fn shifted(&self, shift: &[(f64, f64)]) -> Held {
        self.shifted_while(shift, &Stop::never()).expect("never stopped")
    }

    /// As [`Held::shifted`], or `None` once `stop` says so: a full copy of the data, which Stop
    /// must be able to end part-way.
    pub fn shifted_while(&self, shift: &[(f64, f64)], stop: &Stop) -> Option<Held> {
        let n = self.n();
        if let HeldData::Full(f) = &self.data {
            // Full-size frames are moved as they are read; only the mean pattern is made again.
            let g = f.shifted(shift, n);
            let mean = full::mean(&g, n, stop).ok()?;
            return Some(Held { id: crate::ResultId::fresh(), scan: self.scan, det: self.det, bin: self.bin, mean, data: HeldData::Full(g), unread: (0, None), totals: None });
        }
        let (h, w) = (self.det[0], self.det[1]);
        let s: Vec<(i64, i64)> = (0..n).map(|i| shift.get(i).map_or((0, 0), |v| (v.0.round() as i64, v.1.round() as i64))).collect();
        fn go<T: Cell>(d: &[T], n: usize, h: usize, w: usize, s: &[(i64, i64)], stop: &Stop) -> Vec<T> {
            let mut out = vec![T::default(); d.len()];
            out.par_chunks_mut(n.max(1)).enumerate().for_each(|(p, run)| {
                if stop.check().is_err() {
                    return;
                }
                let (py, px) = ((p / w) as i64, (p % w) as i64);
                for (i, r) in run.iter_mut().enumerate() {
                    let (sy, sx) = (py + s[i].1, px + s[i].0);
                    if (0..h as i64).contains(&sy) && (0..w as i64).contains(&sx) {
                        *r = d[(sy as usize * w + sx as usize) * n + i];
                    }
                }
            });
            out
        }
        let data = match &self.data {
            HeldData::U8(d) => HeldData::U8(go(d, n, h, w, &s, stop)),
            HeldData::U16(d) => HeldData::U16(go(d, n, h, w, &s, stop)),
            HeldData::F32(d) => HeldData::F32(go(d, n, h, w, &s, stop)),
            HeldData::Rank(_) => HeldData::F32(go(&self.runs(), n, h, w, &s, stop)),
            HeldData::Full(_) => unreachable!("moved as read, above"),
        };
        stop.check().ok()?;
        Some(Held::made(self.scan, self.det, self.bin, data))
    }

    /// As [`Held::shifted_while`] then [`Held::binned_while`], in one pass: each binned pixel
    /// summed straight from the moved positions, in the same order, so the same numbers, without
    /// the centred copy (8.6 GB more for the 17 GB scan held binned 2 x 2).
    pub fn shifted_binned_while(&self, shift: &[(f64, f64)], b: usize, stop: &Stop) -> Option<Held> {
        let b = b.max(1);
        if b == 1 || matches!(self.data, HeldData::Full(_) | HeldData::Rank(_)) {
            let s = self.shifted_while(shift, stop)?;
            return if b == 1 { Some(s) } else { s.binned_while(b, stop) };
        }
        let n = self.n();
        let (h, w) = (self.det[0], self.det[1]);
        let (dh, dw) = (h / b, w / b);
        let s: Vec<(i64, i64)> = (0..n).map(|i| shift.get(i).map_or((0, 0), |v| (v.0.round() as i64, v.1.round() as i64))).collect();
        #[allow(clippy::too_many_arguments)]
        fn fill<T: Cell, O: Cell>(d: &[T], n: usize, [h, w]: [usize; 2], b: usize, [dh, dw]: [usize; 2], s: &[(i64, i64)], stop: &Stop) -> Vec<O> {
            let mut out = vec![O::default(); dh * dw * n];
            out.par_chunks_mut(n.max(1)).enumerate().for_each_init(|| vec![0f32; n], |buf, (p, run)| {
                if stop.check().is_err() {
                    return;
                }
                buf.fill(0.0);
                let (oy, ox) = (p / dw, p % dw);
                for y in oy * b..(oy + 1) * b {
                    for x in ox * b..(ox + 1) * b {
                        for (i, v) in buf.iter_mut().enumerate() {
                            let (sy, sx) = (y as i64 + s[i].1, x as i64 + s[i].0);
                            if (0..h as i64).contains(&sy) && (0..w as i64).contains(&sx) {
                                *v += d[(sy as usize * w + sx as usize) * n + i].f();
                            }
                        }
                    }
                }
                for (o, v) in run.iter_mut().zip(buf.iter()) {
                    *o = O::of(*v);
                }
            });
            out
        }
        let (hw, out) = ([h, w], [dh, dw]);
        let data = match &self.data {
            HeldData::U8(d) if b * b * 255 <= 65535 => HeldData::U16(fill::<u8, u16>(d, n, hw, b, out, &s, stop)),
            HeldData::U8(d) => HeldData::F32(fill::<u8, f32>(d, n, hw, b, out, &s, stop)),
            HeldData::U16(d) => HeldData::F32(fill::<u16, f32>(d, n, hw, b, out, &s, stop)),
            HeldData::F32(d) => HeldData::F32(fill::<f32, f32>(d, n, hw, b, out, &s, stop)),
            HeldData::Rank(_) | HeldData::Full(_) => unreachable!("in two steps, above"),
        };
        stop.check().ok()?;
        Some(Held::made(self.scan, [dh, dw], self.bin * b, data))
    }

    /// The patterns binned `b` x `b` further.
    pub fn binned(&self, b: usize) -> Held {
        self.binned_while(b, &Stop::never()).expect("never stopped")
    }

    /// As [`Held::binned`], or `None` once `stop` says so.
    pub fn binned_while(&self, b: usize, stop: &Stop) -> Option<Held> {
        let b = b.max(1);
        let n = self.n();
        let (dh, dw) = (self.det[0] / b, self.det[1] / b);
        if let HeldData::Full(f) = &self.data {
            // Full-size frames are binned as they are read; the mean pattern binned is exact.
            let w = self.det[1];
            let mean = (0..dh * dw).map(|p| (0..b * b).map(|k| self.mean[((p / dw) * b + k / b) * w + (p % dw) * b + k % b]).sum()).collect();
            return Some(Held { id: crate::ResultId::fresh(), scan: self.scan, det: [dh, dw], bin: self.bin * b, mean, data: HeldData::Full(f.binned(b)), unread: (0, None), totals: None });
        }
        let sum = |p: usize, run: &mut [f32]| {
            let (oy, ox) = (p / dw, p % dw);
            for y in oy * b..(oy + 1) * b {
                for x in ox * b..(ox + 1) * b {
                    self.add_run(y * self.det[1] + x, run);
                }
            }
        };
        fn fill<T: Cell>(dh: usize, dw: usize, n: usize, sum: &(dyn Fn(usize, &mut [f32]) + Sync), stop: &Stop) -> Vec<T> {
            let mut out = vec![T::default(); dh * dw * n];
            out.par_chunks_mut(n.max(1)).enumerate().for_each_init(|| vec![0f32; n], |buf, (p, run)| {
                if stop.check().is_err() {
                    return;
                }
                buf.fill(0.0);
                sum(p, buf);
                for (o, v) in run.iter_mut().zip(buf.iter()) {
                    *o = T::of(*v);
                }
            });
            out
        }
        // 8-bit counts binned fit in 16 bits up to 16 x 16; anything else is kept in floats.
        let data = match &self.data {
            HeldData::U8(_) if b * b * 255 <= 65535 => HeldData::U16(fill(dh, dw, n, &sum, stop)),
            _ => HeldData::F32(fill(dh, dw, n, &sum, stop)),
        };
        stop.check().ok()?;
        Some(Held::made(self.scan, [dh, dw], self.bin * b, data))
    }

    /// Every pixel's run, written out as floats.
    pub(super) fn runs(&self) -> Vec<f32> {
        let n = self.n();
        let mut out = vec![0f32; self.det[0] * self.det[1] * n];
        out.par_chunks_mut(n.max(1)).enumerate().for_each(|(p, run)| self.add_run(p, run));
        out
    }

    /// This data less each of `patterns` (on these patterns) times its scan map in `maps`,
    /// written out as floats.
    pub fn less(&self, patterns: &[Vec<f32>], maps: &[Vec<f32>]) -> Held {
        let n = self.n();
        let per = self.det[0] * self.det[1];
        let mut out = vec![0f32; per * n];
        if let HeldData::Full(_) = &self.data {
            // Full-size frames are read a frame at a time, a block of them at once.
            let w = self.scan[1].max(1);
            for start in (0..n).step_by(256) {
                let end = (start + 256).min(n);
                let frames: Vec<Vec<f32>> = (start..end).into_par_iter().map(|i| self.pattern(i / w, i % w)).collect();
                for (k, f) in frames.iter().enumerate() {
                    for (p, v) in f.iter().enumerate().take(per) {
                        out[p * n + start + k] = *v;
                    }
                }
            }
        } else {
            out.par_chunks_mut(n.max(1)).enumerate().for_each(|(p, run)| self.add_run(p, run));
        }
        out.par_chunks_mut(n.max(1)).enumerate().for_each(|(p, run)| {
            for (pat, map) in patterns.iter().zip(maps) {
                let a = pat[p];
                if a != 0.0 {
                    run.iter_mut().zip(map).for_each(|(o, m)| *o -= a * m);
                }
            }
        });
        Held::made(self.scan, self.det, self.bin, HeldData::F32(out))
    }

    /// Held data from its parts, the mean pattern worked out.
    pub(super) fn made(scan: [usize; 2], det: [usize; 2], bin: usize, data: HeldData) -> Held {
        let n = scan[0] * scan[1];
        fn means<T: Cell>(d: &[T], n: usize) -> Vec<f32> {
            d.par_chunks(n.max(1)).map(|r| (r.iter().map(|v| v.f() as f64).sum::<f64>() / n.max(1) as f64) as f32).collect()
        }
        let mean = match &data {
            HeldData::U8(d) => means(d, n),
            HeldData::U16(d) => means(d, n),
            HeldData::F32(d) => means(d, n),
            HeldData::Rank(r) => r.mean_pattern(n),
            HeldData::Full(f) => full::mean(f, n, &Stop::never()).unwrap_or_default(),
        };
        Held { id: crate::ResultId::fresh(), scan, det, bin, mean, data, unread: (0, None), totals: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centring_and_binning_stop_when_asked() {
        let held = Held::from_f32([3, 4], [4, 4], (0..16 * 12).map(|v| v as f32).collect());
        let stopped = Stop::flag(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)));
        assert!(held.binned_while(2, &stopped).is_none());
        assert!(held.shifted_while(&[(1.0, 0.0); 12], &stopped).is_none());
        let b = held.binned_while(2, &Stop::never()).unwrap();
        assert_eq!((b.det, b.bin), ([2, 2], 2));
    }

    #[test]
    fn centring_and_binning_in_one_pass_gives_what_two_give() {
        let (scan, det) = ([5, 6], [9, 8]);
        let n = scan[0] * scan[1];
        let shift: Vec<(f64, f64)> = (0..n).map(|i| ((i % 5) as f64 - 2.2, (i % 3) as f64 - 1.4)).collect();
        let bytes: Vec<u8> = (0..det[0] * det[1] * n).map(|i| ((i * 7919) % 251) as u8).collect();
        let floats: Vec<f32> = bytes.iter().map(|v| *v as f32 * 0.5 - 3.0).collect();
        for held in [Held::made(scan, det, 1, HeldData::U8(bytes)), Held::from_f32(scan, det, floats)] {
            for b in [1, 2, 3] {
                let stop = Stop::never();
                let one = held.shifted_binned_while(&shift, b, &stop).unwrap();
                let two = held.shifted_while(&shift, &stop).unwrap().binned_while(b, &stop).unwrap();
                assert_eq!((one.det, one.bin), (two.det, two.bin));
                assert_eq!(one.mean, two.mean);
                assert_eq!(one.runs(), two.runs(), "bin {b}");
            }
        }
    }

    #[test]
    fn a_hot_pixel_is_found_and_its_neighbours_are_not() {
        let mut m = vec![10f32; 400];
        for (i, v) in m.iter_mut().enumerate() {
            *v += (i % 7) as f32;
        }
        m[5 * 20 + 7] = 500.0;
        let hot = hot_pixels(&m, [20, 20], 5.0);
        assert_eq!(hot.iter().filter(|h| **h).count(), 1);
        assert!(hot[5 * 20 + 7]);
    }

    #[test]
    fn patterns_drifting_across_the_scan_are_centred_again() {
        // A 6 x 7 scan of 16 x 16 patterns, each a bright 3 x 3 square that drifts one pixel
        // right with each scan column.
        let (scan, det) = ([6usize, 7usize], [16usize, 16usize]);
        let n = 42;
        let mut data = vec![0f32; 256 * n];
        for i in 0..n {
            let x0 = 3 + i % 7;
            for y in 6..9 {
                for x in x0..x0 + 3 {
                    data[(y * 16 + x) * n + i] = 100.0;
                }
            }
        }
        let held = Held::from_f32(scan, det, data);
        let region = Detector::ring(det, 8.0, 8.0, 0.0, 7.0);
        let shift = descan(&held, &region);
        let centred = held.shifted(&shift);
        // Every pattern's square now sits in the same place: the first and last columns agree.
        let a = centred.pattern(2, 0);
        let b = centred.pattern(2, 6);
        let diff: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff < 1.0, "{diff}");
        // Binned 2 x 2, each binned pixel is the sum of four.
        let b2 = held.binned(2);
        assert_eq!(b2.det, [8, 8]);
        let (full, small) = (held.pattern(1, 1), b2.pattern(1, 1));
        assert_eq!(small[3 * 8 + 3], full[6 * 16 + 6] + full[6 * 16 + 7] + full[7 * 16 + 6] + full[7 * 16 + 7]);
    }
}
