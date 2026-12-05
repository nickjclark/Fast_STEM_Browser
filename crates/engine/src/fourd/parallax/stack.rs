//! The bright-field pixels' images, grouped and summed for the fit.

use super::*;

impl Stack {
    pub fn bytes(&self) -> u64 {
        4 * self.images.len() as u64
    }

    /// How many groups of pixels it has.
    pub fn groups(&self) -> usize {
        self.at.len()
    }

    /// The images moved back by `m` k (k a group's place on the pattern) and added on a grid `u`
    /// times finer than the scan, each value shared between its four nearest points of the grid
    /// and the sums smoothed a little on a finer grid (half a fine pixel, as py4DSTEM's kernel),
    /// so that points few values fell near are not left out. Where no value fell, the image is its
    /// mean. The centre of mass is the moments' sums over the counts' sum, point by point.
    pub fn upsampled(&self, m: [[f64; 2]; 2], u: usize) -> Upsampled {
        let u = u.max(1);
        let size = [self.scan[0] * u, self.scan[1] * u];
        let shifts: Vec<[f64; 2]> = self.at.iter().map(|k| apply(m, *k)).collect();
        let mut s = sums(self, &shifts, u);
        if u > 1 {
            for v in s.iter_mut() {
                *v = smooth(v, size[0], size[1], 0.5);
            }
        }
        let (den, num) = (&s[0], &s[1]);
        let most = den.iter().fold(0f32, |m, v| m.max(*v));
        let level = self.level;
        let image = num.iter().zip(den).map(|(a, d)| if *d > most * 1e-6 { (level * (*a as f64 / *d as f64)) as f32 } else { level as f32 }).collect();
        // Each fine point is reached by only some of the pixels (those whose shift lands near it),
        // whose moments' mean and spread are not the whole detector's. The centre of mass there is
        // taken from the mean those pixels give with no contrast, scaled by the whole detector's
        // spread of moments over theirs (a regression on the moments), and put on the whole
        // detector's mean.
        let com = (s.len() == 9).then(|| {
            let total: f64 = self.weight.iter().sum::<f64>().max(1e-300);
            let all = |f: &dyn Fn(&[f64; 2]) -> f64| self.moments.iter().zip(&self.weight).map(|(m, w)| f(m) * w).sum::<f64>() / total;
            let (ax, ay) = (all(&|m| m[0]), all(&|m| m[1]));
            let whole = [all(&|m| m[0] * m[0]) - ax * ax, all(&|m| m[0] * m[1]) - ax * ay, all(&|m| m[1] * m[1]) - ay * ay];
            let (mut cx, mut cy) = (vec![f32::NAN; num.len()], vec![f32::NAN; num.len()]);
            for i in 0..num.len() {
                if num[i] <= most * 1e-6 {
                    continue;
                }
                let (n, d) = (num[i] as f64, den[i] as f64);
                let (gx, gy) = (s[4][i] as f64 / d, s[5][i] as f64 / d);
                let (sxx, sxy, syy) = (s[6][i] as f64 / d - gx * gx, s[7][i] as f64 / d - gx * gy, s[8][i] as f64 / d - gy * gy);
                let (dx, dy) = (s[2][i] as f64 / n - gx, s[3][i] as f64 / n - gy);
                // The whole detector's spread times the inverse of these pixels' spread, when theirs
                // can be inverted; else as it is.
                let det = sxx * syy - sxy * sxy;
                let (ex, ey) = if det > 1e-6 * (whole[0] * whole[2]).max(1e-300) {
                    let (ix, iy) = ((syy * dx - sxy * dy) / det, (sxx * dy - sxy * dx) / det);
                    (whole[0] * ix + whole[1] * iy, whole[1] * ix + whole[2] * iy)
                } else {
                    (dx, dy)
                };
                cx[i] = (ax + ex) as f32;
                cy[i] = (ay + ey) as f32;
            }
            [cx, cy]
        });
        Upsampled { size, image, com }
    }
}

/// The images of the disc's pixels in square groups (at most `MOST_GROUPS`), each group's found in
/// one pass over the patterns.
pub(super) fn stack_of(held: &Held, centre: [f64; 2], mask: Option<&[bool]>, pick: &Pick, stop: &Stop) -> Result<Stack, String> {
    let n = held.scan[0] * held.scan[1];
    let (dh, dw) = (held.det[0], held.det[1]);
    let mut pixels: Vec<(usize, [f64; 2])> = Vec::new();
    let (mut outside, mut all) = (0f64, 0f64);
    for y in 0..dh {
        for x in 0..dw {
            let p = y * dw + x;
            if mask.is_some_and(|m| m.get(p).copied().unwrap_or(false)) || pick.area.is_some_and(|a| !a.get(p).copied().unwrap_or(false)) {
                continue;
            }
            let counts = held.mean.get(p).map_or(0.0, |v| v.max(0.0) as f64);
            all += counts;
            let k = [x as f64 + 0.5 - centre[0], y as f64 + 0.5 - centre[1]];
            if k[0].hypot(k[1]) < pick.inside {
                pixels.push((p, k));
            } else {
                outside += counts;
            }
        }
    }
    let least = if pick.whole { 4 } else { 1 };
    if pixels.len() < least {
        return Err(if pick.area.is_some() { "the detector is outside the bright disc".into() } else { "too few pixels in the bright disc".into() });
    }
    let mut g = 1usize;
    while pixels.len() > MOST_GROUPS * g * g {
        g += 1;
    }
    let mut blocks: BTreeMap<(i64, i64), Vec<(usize, [f64; 2])>> = BTreeMap::new();
    for (p, k) in pixels {
        blocks.entry(((k[0] / g as f64).floor() as i64, (k[1] / g as f64).floor() as i64)).or_default().push((p, k));
    }
    let blocks: Vec<((i64, i64), Vec<(usize, [f64; 2])>)> = blocks.into_iter().filter(|(_, v)| !pick.whole || 2 * v.len() >= g * g).collect();
    if blocks.len() < least {
        return Err("too few pixels in the bright disc".into());
    }
    let keys: Vec<(i64, i64)> = blocks.iter().map(|b| b.0).collect();
    let mean_of = |v: &[(usize, [f64; 2])], f: &dyn Fn(&(usize, [f64; 2])) -> f64| v.iter().map(f).sum::<f64>() / v.len() as f64;
    let at: Vec<[f64; 2]> = blocks.iter().map(|(_, v)| [mean_of(v, &|p| p.1[0]), mean_of(v, &|p| p.1[1])]).collect();
    let moments: Vec<[f64; 2]> = match pick.moments {
        Some((fx, fy)) => blocks.iter().map(|(_, v)| [mean_of(v, &|p| fx(p.0)), mean_of(v, &|p| fy(p.0))]).collect(),
        None => Vec::new(),
    };
    let lists: Vec<Vec<usize>> = blocks.iter().map(|(_, v)| v.iter().map(|p| p.0).collect()).collect();
    super::super::report(0.0, "Parallax");
    let mut images = held.runs_of(&lists, stop)?;
    let means: Vec<f64> = images.par_chunks(n).map(|r| r.iter().map(|v| *v as f64).sum::<f64>() / n as f64).collect();
    images.par_chunks_mut(n).zip(&means).for_each(|(r, m)| {
        if *m > 0.0 {
            let inv = 1.0 / m;
            for v in r.iter_mut() {
                *v = (*v as f64 * inv - 1.0) as f32;
            }
        } else {
            r.fill(0.0);
        }
    });
    let weight: Vec<f64> = means.iter().map(|m| m.max(0.0)).collect();
    let level: f64 = weight.iter().sum();
    if !(level > 0.0) {
        return Err("no counts in the bright disc".into());
    }
    Ok(Stack { scan: held.scan, images, keys, at, weight, level, group: g, moments, outside: (outside, all) })
}

/// The disc's pixels for the alignment: inside its edge, where pixels are only partly lit.
pub(super) fn groups(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, stop: &Stop) -> Result<Stack, String> {
    let inside = if radius > 4.0 { radius - 0.5 } else { radius };
    stack_of(held, centre, mask, &Pick { inside, area: None, whole: true, moments: None }, stop)
}

/// The images of the pixels of a detector's `area` (true for each held pattern pixel in it) that
/// lie in the bright disc (`centre`, `radius`; its edge, half a pixel out, included), for its
/// image upsampled ([`Stack::upsampled`]), with the centre of mass's weights if `moments` gives
/// them. Pixels of the area outside the disc are left out (they have no shift: a dark-field image
/// is the same from every pixel) and counted.
pub fn stack(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, area: &[bool], moments: Option<Moments>, stop: &Stop) -> Result<Stack, String> {
    stack_of(held, centre, mask, &Pick { inside: radius + 0.5, area: Some(area), whole: false, moments }, stop)
}
