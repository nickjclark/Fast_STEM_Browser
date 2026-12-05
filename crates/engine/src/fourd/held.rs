//! The held data: its sums, images and patterns.

use super::*;

impl Held {
    pub(super) fn with(mut self, d: HeldData) -> Self {
        self.data = d;
        self.id = crate::ResultId::fresh();
        self
    }

    /// A number this held data alone has: results and pictures made from it are kept under it.
    pub fn id(&self) -> crate::ResultId {
        self.id
    }

    /// The memory this data takes in all: its patterns or maps, its mean pattern and its totals.
    pub fn held_bytes(&self) -> u64 {
        self.bytes() + 4 * (self.mean.len() + self.totals.as_ref().map_or(0, |t| t.len())) as u64
    }

    pub(super) fn n(&self) -> usize {
        self.scan[0] * self.scan[1]
    }

    /// Held data from numbers already pixel by pixel (`det` pixels, each a run over the scan).
    /// Spectrum images use it for NMF (`spectrum::nmf`): each energy channel a pattern pixel.
    pub fn from_f32(scan: [usize; 2], det: [usize; 2], data: Vec<f32>) -> Self {
        let n = scan[0] * scan[1];
        let mean = data.chunks(n).map(|r| r.iter().sum::<f32>() / n as f32).collect();
        Held { id: crate::ResultId::fresh(), scan, det, bin: 1, mean, data: HeldData::F32(data), unread: (0, None), totals: None }
    }

    /// Data rebuilt from components: `mean` (one value per pattern pixel; zeros for none) plus
    /// each of `patterns` (on patterns `det`, binned `bin`) times its scan map in `maps`. Read
    /// like any held data, it is never written out: a detector image from k components is k
    /// sums.
    pub fn rank(scan: [usize; 2], det: [usize; 2], bin: usize, mean: Vec<f32>, patterns: Vec<Vec<f32>>, maps: Vec<Vec<f32>>) -> Held {
        let r = Rank { mean, patterns, maps };
        let m = r.mean_pattern(scan[0] * scan[1]);
        Held { id: crate::ResultId::fresh(), scan, det, bin, mean: m, data: HeldData::Rank(r), unread: (0, None), totals: None }
    }

    /// Whether this is data rebuilt from components.
    pub fn is_rebuilt(&self) -> bool {
        matches!(self.data, HeldData::Rank(_))
    }

    /// Add pattern pixel `p`'s values over the scan to `out`, one per scan position.
    pub(crate) fn add_run(&self, p: usize, out: &mut [f32]) {
        let n = self.n();
        if let HeldData::Rank(r) = &self.data {
            for (i, o) in out.iter_mut().enumerate() {
                *o += r.at(p, i);
            }
            return;
        }
        if let HeldData::Full(f) = &self.data {
            return full::add_run(f, n, p, out);
        }
        fn add<T: Cell>(d: &[T], out: &mut [f32]) {
            for (o, v) in out.iter_mut().zip(d) {
                *o += v.f();
            }
        }
        match &self.data {
            HeldData::U8(d) => add(&d[p * n..(p + 1) * n], out),
            HeldData::U16(d) => add(&d[p * n..(p + 1) * n], out),
            HeldData::F32(d) => add(&d[p * n..(p + 1) * n], out),
            HeldData::Rank(_) | HeldData::Full(_) => {}
        }
    }

    /// The pattern at scan row `y`, column `x`, binned.
    pub fn pattern(&self, y: usize, x: usize) -> Vec<f32> {
        let n = self.n();
        let i = y.min(self.scan[0].saturating_sub(1)) * self.scan[1] + x.min(self.scan[1].saturating_sub(1));
        let per = self.det[0] * self.det[1];
        fn get<T: Cell>(d: &[T], n: usize, i: usize, per: usize) -> Vec<f32> {
            (0..per).into_par_iter().map(|p| d[p * n + i].f()).collect()
        }
        match &self.data {
            HeldData::U8(d) => get(d, n, i, per),
            HeldData::U16(d) => get(d, n, i, per),
            HeldData::F32(d) => get(d, n, i, per),
            HeldData::Rank(r) => (0..per).into_par_iter().map(|p| r.at(p, i)).collect(),
            HeldData::Full(f) => f.frame(i, &mut full::Reader::new()).to_vec(),
        }
    }

    /// Add the patterns at the scan positions in `r` (rows `r[0]..r[2]`, columns `r[1]..r[3]`) to
    /// `sum`, one value per pattern pixel, times `sign` (1 to add them, -1 to take them away).
    pub fn add_patterns(&self, sum: &mut [f64], r: [usize; 4], sign: f64) {
        let r = clip(r, self.scan);
        if area(r) == 0 || sum.len() != self.det[0] * self.det[1] {
            return;
        }
        let (n, sw) = (self.n(), self.scan[1]);
        let [y0, x0, y1, x1] = r;
        // Each pattern pixel's run over the scan holds the region as one piece per scan row.
        fn add<T: Cell>(d: &[T], sum: &mut [f64], n: usize, sw: usize, [y0, x0, y1, x1]: [usize; 4], sign: f64) {
            sum.par_iter_mut().enumerate().with_min_len(256).for_each(|(p, s)| {
                let run = &d[p * n..(p + 1) * n];
                let t: f64 = (y0..y1).map(|y| T::run_sum(&run[y * sw + x0..y * sw + x1])).sum();
                *s += sign * t;
            });
        }
        match &self.data {
            HeldData::U8(d) => add(d, sum, n, sw, r, sign),
            HeldData::U16(d) => add(d, sum, n, sw, r, sign),
            HeldData::F32(d) => add(d, sum, n, sw, r, sign),
            HeldData::Full(f) => {
                let _ = full::add_patterns(f, sw, sum, r, sign, &Stop::never());
            }
            HeldData::Rank(rk) => {
                // The mean times the positions, plus each component's pattern times its map's sum.
                let count = area(r) as f64;
                let maps: Vec<f64> = rk.maps.iter().map(|m| (y0..y1).map(|y| m[y * sw + x0..y * sw + x1].iter().map(|v| *v as f64).sum::<f64>()).sum()).collect();
                sum.par_iter_mut().enumerate().with_min_len(256).for_each(|(p, s)| {
                    *s += sign * (count * rk.mean[p] as f64 + rk.patterns.iter().zip(&maps).map(|(pat, a)| pat[p] as f64 * a).sum::<f64>());
                });
            }
        }
    }

    /// The sum of the patterns at the scan positions in `to` (rows `to[0]..to[2]`, columns
    /// `to[1]..to[3]`), the quickest of three ways: directly; from the sum over the whole scan,
    /// less the positions outside; or from `from`, the sum over another region, by the positions
    /// that differ (a region being dragged out changes by a strip at a time). Each reads as many
    /// patterns as it adds or takes away.
    pub fn patterns_sum(&self, to: [usize; 4], from: Option<([usize; 4], &[f64])>) -> Vec<f64> {
        let per = self.det[0] * self.det[1];
        let to = clip(to, self.scan);
        let outside = minus([0, 0, self.scan[0], self.scan[1]], to);
        let from = from.filter(|(_, s)| s.len() == per).map(|(r, s)| (clip(r, self.scan), s));
        let changed = from.map(|(r, _)| (minus(to, r), minus(r, to)));
        let direct = area(to);
        let by_whole: usize = outside.iter().map(|r| area(*r)).sum();
        let by_change = changed.as_ref().map_or(usize::MAX, |(gain, lose)| gain.iter().chain(lose).map(|r| area(*r)).sum());
        match (from, changed) {
            (Some((_, s)), Some((gain, lose))) if by_change <= direct && by_change <= by_whole => {
                let mut out = s.to_vec();
                for r in gain {
                    self.add_patterns(&mut out, r, 1.0);
                }
                for r in lose {
                    self.add_patterns(&mut out, r, -1.0);
                }
                out
            }
            _ if by_whole < direct => {
                let n = self.n() as f64;
                let mut out: Vec<f64> = self.mean.iter().map(|m| *m as f64 * n).collect();
                for r in outside {
                    self.add_patterns(&mut out, r, -1.0);
                }
                out
            }
            _ => {
                let mut out = vec![0f64; per];
                self.add_patterns(&mut out, to, 1.0);
                out
            }
        }
    }

    /// Add `pixels` (pattern pixel, weight) to a scan image: a detector's image from zeros, or a
    /// change to one when a detector moves (weights negative for pixels it leaves).
    pub fn add_pixels(&self, image: &mut [f32], pixels: &[(u32, f32)]) {
        let n = self.n();
        fn add<T: Cell>(d: &[T], n: usize, image: &mut [f32], pixels: &[(u32, f32)]) {
            image.par_chunks_mut(SPAN).enumerate().for_each(|(k, part)| {
                let i0 = k * SPAN;
                for (p, w) in pixels {
                    let run = &d[*p as usize * n + i0..*p as usize * n + i0 + part.len()];
                    for (a, v) in part.iter_mut().zip(run) {
                        *a += w * v.f();
                    }
                }
            });
        }
        let per = (self.det[0] * self.det[1]) as u32;
        let good: Vec<(u32, f32)> = pixels.iter().copied().filter(|(p, _)| *p < per).collect();
        match &self.data {
            HeldData::U8(d) => add(d, n, image, &good),
            HeldData::U16(d) => add(d, n, image, &good),
            HeldData::F32(d) => add(d, n, image, &good),
            HeldData::Full(f) => full::add_pixels(f, image, &good),
            HeldData::Rank(r) => {
                // A detector over rebuilt data: its sum over the mean, plus each component's
                // sum over its pattern times the component's map.
                let c0: f32 = good.iter().map(|(p, w)| w * r.mean[*p as usize]).sum();
                let ck: Vec<f32> = r.patterns.iter().map(|pat| good.iter().map(|(p, w)| w * pat[*p as usize]).sum()).collect();
                image.par_iter_mut().enumerate().for_each(|(i, v)| {
                    *v += c0 + ck.iter().zip(&r.maps).map(|(c, m)| c * m[i]).sum::<f32>();
                });
            }
        }
    }

    /// Each scan position's sum over every pattern pixel.
    pub fn totals(&self) -> Vec<f32> {
        self.totals_while(&Stop::never()).expect("never stopped")
    }

    /// As [`Held::totals`], or an error once `stop` says so.
    pub fn totals_while(&self, stop: &Stop) -> Result<Vec<f32>, String> {
        if let Some(t) = &self.totals {
            return Ok(t.clone());
        }
        if let HeldData::Full(f) = &self.data {
            return full::totals(f, self.n(), stop);
        }
        Ok(self.totals_held())
    }

    /// This data with its totals filled in, so nothing made from it waits to add them up.
    pub fn with_totals(mut self, totals: Vec<f32>) -> Held {
        self.totals = (totals.len() == self.n()).then_some(totals);
        self
    }

    pub(super) fn totals_held(&self) -> Vec<f32> {
        if let Some(t) = &self.totals {
            return t.clone();
        }
        let per = (self.det[0] * self.det[1]) as u32;
        let all: Vec<(u32, f32)> = (0..per).map(|p| (p, 1.0)).collect();
        let mut img = vec![0f32; self.n()];
        self.add_pixels(&mut img, &all);
        img
    }

    /// Detector `to`'s scan image, made the quickest of three ways: from zeros; from `from`, the
    /// image of another detector, by the pixels that differ; or, for a detector covering most of
    /// the pattern, from `totals` (see [`Held::totals`]) less what it leaves out. Each reads the
    /// data of as many pattern pixels as it adds.
    pub fn image_of(&self, to: &Detector, from: Option<(&Detector, &[f32])>, totals: Option<&[f32]>) -> Vec<f32> {
        let n = self.n();
        if let HeldData::Rank(_) | HeldData::Full(_) = self.data {
            // Rebuilt data: a few sums, whatever the detector. Full-size frames: one pass.
            let mut img = vec![0f32; n];
            self.add_pixels(&mut img, &to.pixels);
            return img;
        }
        let per = self.det[0] * self.det[1];
        let mut w = vec![0f32; per];
        for (p, v) in &to.pixels {
            if let Some(x) = w.get_mut(*p as usize) {
                *x += v;
            }
        }
        let left_out = w.iter().filter(|v| **v != 1.0).count();
        let change = from.filter(|(_, img)| img.len() == n).map(|(d, img)| (change(d, to), img));
        let direct = to.pixels.len();
        let by_change = change.as_ref().map_or(usize::MAX, |(c, _)| c.len());
        let by_totals = if totals.is_some_and(|t| t.len() == n) { left_out } else { usize::MAX };
        if by_change <= direct && by_change <= by_totals {
            let (c, img) = change.expect("there is a change");
            let mut out = img.to_vec();
            self.add_pixels(&mut out, &c);
            out
        } else if by_totals < direct {
            let mut out = totals.expect("there are totals").to_vec();
            let less: Vec<(u32, f32)> = w.iter().enumerate().filter(|(_, v)| **v != 1.0).map(|(p, v)| (p as u32, v - 1.0)).collect();
            self.add_pixels(&mut out, &less);
            out
        } else {
            let mut out = vec![0f32; n];
            self.add_pixels(&mut out, &to.pixels);
            out
        }
    }

    /// Each detector's scan image. Detector pixels are in binned pattern pixels.
    pub fn images(&self, dets: &[Detector]) -> Vec<Vec<f32>> {
        let refs: Vec<&[(u32, f32)]> = dets.iter().map(|d| d.pixels.as_slice()).collect();
        self.images_while(&refs, &Stop::never()).expect("never stopped")
    }

    /// Each detector's scan image (its pixels and their weights), or an error once `stop` says
    /// so. Full-size frames give them all in one pass.
    pub fn images_while(&self, dets: &[&[(u32, f32)]], stop: &Stop) -> Result<Vec<Vec<f32>>, String> {
        let n = self.n();
        if let HeldData::Full(f) = &self.data {
            let per = (self.det[0] * self.det[1]) as u32;
            let good: Vec<Vec<(u32, f32)>> = dets.iter().map(|d| d.iter().copied().filter(|(p, _)| *p < per).collect()).collect();
            let refs: Vec<&[(u32, f32)]> = good.iter().map(|d| d.as_slice()).collect();
            let mut out = vec![vec![0f32; n]; dets.len()];
            let mut views: Vec<&mut [f32]> = out.iter_mut().map(|v| v.as_mut_slice()).collect();
            full::images_into(f, &mut views, &refs, stop)?;
            return Ok(out);
        }
        let mut out = Vec::with_capacity(dets.len());
        for d in dets {
            stop.check().map_err(|_| "stopped".to_string())?;
            let mut img = vec![0f32; n];
            self.add_pixels(&mut img, d);
            out.push(img);
        }
        Ok(out)
    }

    /// The sum of the patterns at the scan positions in `r`, as [`Held::patterns_sum`] from
    /// nothing, or an error once `stop` says so.
    pub fn patterns_sum_while(&self, r: [usize; 4], stop: &Stop) -> Result<Vec<f64>, String> {
        let mut out = vec![0f64; self.det[0] * self.det[1]];
        let r = clip(r, self.scan);
        if area(r) == 0 {
            return Ok(out);
        }
        match &self.data {
            HeldData::Full(f) => full::add_patterns(f, self.scan[1], &mut out, r, 1.0, stop)?,
            _ => self.add_patterns(&mut out, r, 1.0),
        }
        Ok(out)
    }

    /// Each group of pattern pixels' summed values over the scan, one run of every scan position
    /// after another; or an error once `stop` says so. Full-size frames give them in one pass.
    pub fn runs_of(&self, groups: &[Vec<usize>], stop: &Stop) -> Result<Vec<f32>, String> {
        let n = self.n();
        if let HeldData::Full(f) = &self.data {
            return full::runs_of(f, n, groups, stop);
        }
        let mut out = vec![0f32; groups.len() * n];
        out.par_chunks_mut(n.max(1)).zip(groups.par_iter()).try_for_each(|(run, g)| -> Result<(), String> {
            stop.check().map_err(|_| "stopped".to_string())?;
            for p in g {
                self.add_run(*p, run);
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// The older way of [`Held::images`], one detector at a time.
    #[cfg(test)]
    pub(super) fn images_one_by_one(&self, dets: &[Detector]) -> Vec<Vec<f32>> {
        dets.iter()
            .map(|d| {
                let mut img = vec![0f32; self.n()];
                self.add_pixels(&mut img, &d.pixels);
                img
            })
            .collect()
    }
}

/// Rectangle `r` (rows `r[0]..r[2]`, columns `r[1]..r[3]`) cut to a scan of `scan` positions.
pub(super) fn clip(r: [usize; 4], scan: [usize; 2]) -> [usize; 4] {
    [r[0].min(scan[0]), r[1].min(scan[1]), r[2].min(scan[0]), r[3].min(scan[1])]
}

/// The positions in rectangle `r`.
pub(super) fn area(r: [usize; 4]) -> usize {
    r[2].saturating_sub(r[0]) * r[3].saturating_sub(r[1])
}

/// The parts of rectangle `b` outside rectangle `a`, as up to four rectangles.
pub(super) fn minus(b: [usize; 4], a: [usize; 4]) -> Vec<[usize; 4]> {
    let [y0, x0, y1, x1] = b;
    let (ay0, ax0, ay1, ax1) = (a[0].clamp(y0, y1), a[1].clamp(x0, x1), a[2].clamp(y0, y1), a[3].clamp(x0, x1));
    let parts = if ay0 >= ay1 || ax0 >= ax1 {
        vec![b]
    } else {
        // Above, below, then left and right of the overlap.
        vec![[y0, x0, ay0, x1], [ay1, x0, y1, x1], [ay0, x0, ay1, ax0], [ay0, ax1, ay1, x1]]
    };
    parts.into_iter().filter(|r| area(*r) > 0).collect()
}

/// The change from detector `from` to detector `to`: pixels `to` gains with their weights, and
/// pixels whose weight changes or goes, with the difference. Applied with `Held::add_pixels`.
pub fn change(from: &Detector, to: &Detector) -> Vec<(u32, f32)> {
    let mut m: std::collections::HashMap<u32, f32> = to.pixels.iter().copied().collect();
    for (p, w) in &from.pixels {
        *m.entry(*p).or_insert(0.0) -= w;
    }
    let mut out: Vec<(u32, f32)> = m.into_iter().filter(|(_, w)| *w != 0.0).collect();
    out.sort_by_key(|(p, _)| *p);
    out
}
