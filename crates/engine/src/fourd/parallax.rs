//! Parallax, or tilt-corrected bright field (tcBF), on held data.
//!
//! Each bright-disc pixel sees the specimen through a tilted beam, so with the probe out of focus
//! its scan image is the bright-field image moved by the defocus times the tilt (turned by the
//! turn between the pattern and the scan, stretched one way by astigmatism). The pixels' images
//! are moved back and added: the bright-field image the focused probe would give, and, since the
//! shifts are fractions of a scan step, sharper than the scan's own grid (Upsample).
//!
//! The disc's pixels are put in square groups (at most `MOST_GROUPS`), each group's scan image
//! found in one pass over the patterns. The shifts are taken to be M k, k the group's place on the
//! pattern from the disc's centre, and M is the one whose images, moved back and added, give the
//! image with the most contrast: first by trying every turn, mirrored and not, and every defocus
//! on a few big groups, then by small changes to M's four numbers on more groups. (py4DSTEM's
//! `Parallax` finds each image's shift by cross-correlation and fits M to them; on the MoS2 scans
//! here, their lattice and few counts per group sent cross-correlation astray, and the image it
//! gave had less contrast than the one found by trying.) The images are then moved back by M k
//! and added on a grid `upsample` times finer than the scan, each value shared between its four
//! nearest points of the grid.
//!
//! M, in metres of shift per radian of tilt, is the defocus turned by the turn: M = R(turn) S,
//! S symmetric, defocus its mean diagonal and two-fold astigmatism the rest (as py4DSTEM's
//! `aberration_fit`). A turn and the same turn plus 180 degrees with the opposite defocus give the
//! same shifts: the turn is given from 0 to 180 degrees, as the centre of mass gives it.

use std::collections::BTreeMap;

use rayon::prelude::*;

use super::Held;
use crate::task::Stop;

/// Groups of disc pixels worked on, at most: the disc's pixels are grouped in squares to keep to
/// it (1,024 group images of a 254 x 255 scan take 265 MB).
pub const MOST_GROUPS: usize = 1024;

/// The groups' images and the shifts fitted to them: what a new upsampling needs.
pub struct Aligned {
    pub scan: [usize; 2],
    /// Each group's image over the scan, as its value over its mean, less 1; one after another.
    images: Vec<f32>,
    /// Each group's place on the pattern, from the disc's centre (x, y), in the held pixels.
    at: Vec<[f64; 2]>,
    /// Each group's weight: its mean counts (0 for a group with none).
    weight: Vec<f64>,
    /// The bright field's mean counts, all groups together.
    level: f64,
    /// The disc's radius and the side of a group, in the held pixels.
    pub radius: f64,
    pub group: usize,
    /// The fitted shift (scan columns, rows) for a place k on the pattern: M k.
    pub m: [[f64; 2]; 2],
    /// Each stage of the search, in order.
    pub rounds: Vec<Round>,
}

/// One stage of the search: how many groups, the shift matrix found, and the image's contrast
/// with it.
#[derive(Clone, Copy, Debug)]
pub struct Round {
    pub groups: usize,
    pub m: [[f64; 2]; 2],
    pub contrast: f64,
}

impl Aligned {
    pub fn bytes(&self) -> u64 {
        4 * self.images.len() as u64
    }

    /// How many groups of pixels were used.
    pub fn groups(&self) -> usize {
        self.at.len()
    }

    /// The image on a grid `upsample` times finer than the scan (rows x columns, row by row).
    pub fn render(&self, upsample: usize) -> Vec<f32> {
        let shifts: Vec<[f64; 2]> = self.at.iter().map(|k| apply(self.m, *k)).collect();
        self.render_with(&shifts, upsample.max(1))
    }

    /// The plain bright field: every group's image as it is, added.
    pub fn plain(&self) -> Vec<f32> {
        self.render_with(&vec![[0.0, 0.0]; self.at.len()], 1)
    }

    fn render_with(&self, shifts: &[[f64; 2]], u: usize) -> Vec<f32> {
        let n = self.scan[0] * self.scan[1];
        let contrast = splat(&self.images, n, self.scan, shifts, &self.weight, u);
        contrast.into_iter().map(|c| (self.level * (1.0 + c as f64)) as f32).collect()
    }

    /// The optics the fitted shifts say: `rad_per_px` the tilt of one held pattern pixel, `step`
    /// the scan step (nm).
    pub fn found(&self, rad_per_px: f64, step: f64) -> Found {
        found(self.m, rad_per_px, step)
    }
}

/// The optics the shifts were fitted to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Found {
    /// Defocus, nm, with the sign the turn below gives it.
    pub defocus: f64,
    /// Two-fold astigmatism, nm.
    pub astig: f64,
    /// The turn from the pattern's axes to the scan's, 0 to 180 degrees, and whether the pattern
    /// is mirrored (its axes swapped first, as `com::turned`).
    pub turn: f64,
    pub mirror: bool,
}

/// The optics of shift matrix `m` (scan pixels per pattern pixel), with `rad_per_px` the tilt of
/// a pattern pixel and `step` the scan step (nm).
pub fn found(m: [[f64; 2]; 2], rad_per_px: f64, step: f64) -> Found {
    let k = step / rad_per_px;
    let mut a = [[m[0][0] * k, m[0][1] * k], [m[1][0] * k, m[1][1] * k]];
    let mirror = a[0][0] * a[1][1] - a[0][1] * a[1][0] < 0.0;
    if mirror {
        a = [[a[0][1], a[0][0]], [a[1][1], a[1][0]]];
    }
    // The nearest turn, and what is left: S = R(-turn) a, symmetric.
    let t = (a[1][0] - a[0][1]).atan2(a[0][0] + a[1][1]);
    let (c, s) = (t.cos(), t.sin());
    let s00 = c * a[0][0] + s * a[1][0];
    let s01 = c * a[0][1] + s * a[1][1];
    let s10 = -s * a[0][0] + c * a[1][0];
    let s11 = -s * a[0][1] + c * a[1][1];
    let mut defocus = 0.5 * (s00 + s11);
    let astig = (0.5 * (s00 - s11)).hypot(0.5 * (s01 + s10));
    let mut turn = t.to_degrees().rem_euclid(360.0);
    if turn >= 180.0 {
        turn -= 180.0;
        defocus = -defocus;
    }
    Found { defocus, astig, turn, mirror }
}

fn apply(m: [[f64; 2]; 2], k: [f64; 2]) -> [f64; 2] {
    [m[0][0] * k[0] + m[0][1] * k[1], m[1][0] * k[0] + m[1][1] * k[1]]
}

/// The groups' images and fitted shifts. `centre` and `radius` are the bright disc's, in the held
/// pattern's pixels (pixel centres at +0.5); `mask` (on the held patterns) leaves pixels out.
/// `seed`, a shift matrix found already (on these patterns' pixels: the binned copy's divided by
/// the binning), skips the trying of every turn and defocus.
pub fn align(held: &Held, centre: [f64; 2], radius: f64, mask: Option<&[bool]>, seed: Option<[[f64; 2]; 2]>, stop: &Stop) -> Result<Aligned, String> {
    let [h, w] = held.scan;
    let n = h * w;
    if h < 4 || w < 4 {
        return Err("the scan is too small".into());
    }
    let (dh, dw) = (held.det[0], held.det[1]);
    // The disc's pixels, less its edge, where pixels are only partly lit.
    let inside = if radius > 4.0 { radius - 0.5 } else { radius };
    let mut pixels: Vec<(usize, [f64; 2])> = Vec::new();
    for y in 0..dh {
        for x in 0..dw {
            let p = y * dw + x;
            let k = [x as f64 + 0.5 - centre[0], y as f64 + 0.5 - centre[1]];
            if k[0].hypot(k[1]) < inside && !mask.is_some_and(|m| m.get(p).copied().unwrap_or(false)) {
                pixels.push((p, k));
            }
        }
    }
    if pixels.len() < 4 {
        return Err("too few pixels in the bright disc".into());
    }
    let mut g = 1usize;
    while pixels.len() > MOST_GROUPS * g * g {
        g += 1;
    }
    let mut blocks: BTreeMap<(i64, i64), Vec<(usize, [f64; 2])>> = BTreeMap::new();
    for (p, k) in pixels {
        blocks.entry(((k[0] / g as f64).floor() as i64, (k[1] / g as f64).floor() as i64)).or_default().push((p, k));
    }
    // A group at the disc's edge with under half its pixels is left out.
    let blocks: Vec<((i64, i64), Vec<(usize, [f64; 2])>)> = blocks.into_iter().filter(|(_, v)| 2 * v.len() >= g * g).collect();
    if blocks.len() < 4 {
        return Err("too few pixels in the bright disc".into());
    }
    let keys: Vec<(i64, i64)> = blocks.iter().map(|b| b.0).collect();
    let at: Vec<[f64; 2]> = blocks.iter().map(|(_, v)| {
        let c = v.len() as f64;
        [v.iter().map(|p| p.1[0]).sum::<f64>() / c, v.iter().map(|p| p.1[1]).sum::<f64>() / c]
    }).collect();
    let lists: Vec<Vec<usize>> = blocks.iter().map(|(_, v)| v.iter().map(|p| p.0).collect()).collect();
    super::report(0.0, "Parallax");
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
    // The search, on groups put together into about 6 across the disc: each turn, mirrored and
    // not, and each shift at the disc's edge up to a sixth of the scan, without astigmatism.
    let across = 2.0 * radius / g as f64;
    let coarse = Level::of(&images, n, &keys, &at, &weight, (across / 6.0).round().max(1.0) as i64);
    let most = (h.min(w) as f64 / 6.0).max(2.0);
    let step = (most / 40.0).max(0.5);
    let edges: Vec<f64> = (-(most / step).floor() as i64..=(most / step).floor() as i64).map(|i| i as f64 * step).collect();
    let mut tries: Vec<[[f64; 2]; 2]> = seed.into_iter().collect();
    for mirror in [false, true].into_iter().filter(|_| seed.is_none()) {
        for t in (0..30).map(|i| (i as f64 * 6.0).to_radians()) {
            for e in &edges {
                let k = e / radius;
                let r = [[k * t.cos(), -k * t.sin()], [k * t.sin(), k * t.cos()]];
                tries.push(if mirror { [[r[0][1], r[0][0]], [r[1][1], r[1][0]]] } else { r });
            }
        }
    }
    let scores = coarse.scores(&images, n, held.scan, &tries, stop)?;
    let best = scores.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, s)| if *s > b.1 { (i, *s) } else { b });
    let mut m = tries[best.0];
    let mut rounds = vec![Round { groups: coarse.at.len(), m, contrast: best.1 }];
    super::report(0.5, "Parallax");
    // Then each of M's four numbers in turn, on groups about 16 across the disc (all of them if
    // fewer), a step either way, the step halved when neither is better, down to a fiftieth of a
    // pixel at the disc's edge. Astigmatism and mirroring come in here.
    let fine = Level::of(&images, n, &keys, &at, &weight, (across / 16.0).round().max(1.0) as i64);
    let mut now = fine.scores(&images, n, held.scan, &[m], stop)?[0];
    let (first, last) = (if seed.is_some() { 0.5 } else { 0.5 * step } / radius, 0.02 / radius);
    let mut d = first;
    while d > last {
        let near: Vec<[[f64; 2]; 2]> = (0..8).map(|i| {
            let mut c = m;
            c[i / 4][(i / 2) % 2] += if i % 2 == 0 { d } else { -d };
            c
        }).collect();
        let s = fine.scores(&images, n, held.scan, &near, stop)?;
        let (i, top) = s.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, s)| if *s > b.1 { (i, *s) } else { b });
        if top > now {
            (m, now) = (near[i], top);
        } else {
            d *= 0.5;
        }
        super::report(0.5 + 0.5 * ((first / d).log2() / (first / last).log2()).min(1.0) as f32, "Parallax");
    }
    rounds.push(Round { groups: fine.at.len(), m, contrast: now });
    Ok(Aligned { scan: held.scan, images, at, weight, level, radius, group: g, m, rounds })
}

/// The groups put together into bigger squares of `l` x `l` groups.
struct Level {
    /// The bigger groups' images, or None when `l` is 1 (the groups' own).
    images: Option<Vec<f32>>,
    at: Vec<[f64; 2]>,
    weight: Vec<f64>,
}

impl Level {
    fn of(images: &[f32], n: usize, keys: &[(i64, i64)], at: &[[f64; 2]], weight: &[f64], l: i64) -> Level {
        if l <= 1 {
            return Level { images: None, at: at.to_vec(), weight: weight.to_vec() };
        }
        let mut joined: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        for (j, k) in keys.iter().enumerate() {
            joined.entry((k.0.div_euclid(l), k.1.div_euclid(l))).or_default().push(j);
        }
        let parts: Vec<Vec<usize>> = joined.into_values().filter(|v| v.iter().any(|j| weight[*j] > 0.0)).collect();
        let mut out = vec![0f32; parts.len() * n];
        out.par_chunks_mut(n).zip(&parts).for_each(|(o, js)| {
            let total: f64 = js.iter().map(|j| weight[*j]).sum();
            for j in js {
                let f = (weight[*j] / total) as f32;
                for (a, v) in o.iter_mut().zip(&images[j * n..(j + 1) * n]) {
                    *a += f * v;
                }
            }
        });
        let at = parts.iter().map(|js| {
            let total: f64 = js.iter().map(|j| weight[*j]).sum();
            [js.iter().map(|j| weight[*j] * at[*j][0]).sum::<f64>() / total, js.iter().map(|j| weight[*j] * at[*j][1]).sum::<f64>() / total]
        }).collect();
        let weight = parts.iter().map(|js| js.iter().map(|j| weight[*j]).sum()).collect();
        Level { images: Some(out), at, weight }
    }

    fn images<'a>(&'a self, own: &'a [f32]) -> &'a [f32] {
        self.images.as_deref().unwrap_or(own)
    }

    /// The contrast of the image each shift matrix in `tries` makes (see [`contrast`]), the tries
    /// shared out between the cores.
    fn scores(&self, own: &[f32], n: usize, scan: [usize; 2], tries: &[[[f64; 2]; 2]], stop: &Stop) -> Result<Vec<f64>, String> {
        let images = self.images(own);
        tries
            .par_iter()
            .map_init(
                || (vec![0f32; n], vec![0f32; n]),
                |(num, den), m| {
                    stop.check().map_err(|_| "stopped".to_string())?;
                    num.fill(0.0);
                    den.fill(0.0);
                    for (j, k) in self.at.iter().enumerate() {
                        if self.weight[j] > 0.0 {
                            splat_one(&images[j * n..(j + 1) * n], scan, apply(*m, *k), self.weight[j] as f32, 1, num, den);
                        }
                    }
                    Ok(contrast(num, den, scan))
                },
            )
            .collect()
    }
}

/// How much the image varies: the standard deviation of the weighted mean (`num` over `den`),
/// smoothed by a pixel so that a shift of a fraction of a pixel, which shares values between
/// neighbours, isn't marked down for it, inside an eighth of the scan from its edges.
fn contrast(num: &[f32], den: &[f32], scan: [usize; 2]) -> f64 {
    let [h, w] = scan;
    let most = den.iter().fold(0f32, |m, v| m.max(*v));
    let v: Vec<f32> = num.iter().zip(den).map(|(a, d)| if *d > most * 1e-6 { a / d } else { 0.0 }).collect();
    // A Gaussian of one pixel, rows then columns, inside the margin and its reach only.
    let k = [0.054f32, 0.242, 0.399, 0.242, 0.054];
    let (my, mx) = ((h / 8).max(2), (w / 8).max(2));
    let mut rows = vec![0f32; h * w];
    for y in my - 2..h - my + 2 {
        for x in mx..w - mx {
            rows[y * w + x] = (0..5).map(|i| k[i] * v[y * w + x + i - 2]).sum();
        }
    }
    let (mut s, mut s2, mut c) = (0f64, 0f64, 0f64);
    for y in my..h - my {
        for x in mx..w - mx {
            let a = (0..5).map(|i| k[i] * rows[(y + i - 2) * w + x]).sum::<f32>() as f64;
            s += a;
            s2 += a * a;
            c += 1.0;
        }
    }
    if c < 1.0 {
        return 0.0;
    }
    let mean = s / c;
    (s2 / c - mean * mean).max(0.0).sqrt()
}

/// Images moved back by `shifts` (scan columns, rows) and added on a grid `u` times finer, each
/// weighted by `weight`, each value shared between the four nearest points of the grid. On a
/// finer grid, both sums are smoothed a little (half a fine pixel), as py4DSTEM's kernel, so that
/// points few values fell near are not left out. Returns the weighted mean at each point.
fn splat(images: &[f32], n: usize, scan: [usize; 2], shifts: &[[f64; 2]], weight: &[f64], u: usize) -> Vec<f32> {
    let [h, w] = scan;
    let (hu, wu) = (h * u, w * u);
    let (mut num, mut den) = sums(images, n, scan, shifts, weight, u);
    if u > 1 {
        num = smooth(&num, hu, wu, 0.5);
        den = smooth(&den, hu, wu, 0.5);
    }
    let most = den.iter().fold(0f32, |m, v| m.max(*v));
    num.iter().zip(&den).map(|(a, d)| if *d > most * 1e-6 { a / d } else { 0.0 }).collect()
}

/// The two sums of [`splat`], before they are smoothed and divided: the weighted values at each
/// point of the grid, and the weights.
fn sums(images: &[f32], n: usize, scan: [usize; 2], shifts: &[[f64; 2]], weight: &[f64], u: usize) -> (Vec<f32>, Vec<f32>) {
    let len = scan[0] * u * scan[1] * u;
    let used: Vec<usize> = (0..shifts.len()).filter(|j| weight[*j] > 0.0 && shifts[*j][0].is_finite() && shifts[*j][1].is_finite()).collect();
    let chunk = used.len().div_ceil(rayon::current_num_threads().max(1)).max(1);
    let (num, den) = used
        .par_chunks(chunk)
        .map(|js| {
            let (mut num, mut den) = (vec![0f32; len], vec![0f32; len]);
            for &j in js {
                splat_one(&images[j * n..(j + 1) * n], scan, shifts[j], weight[j] as f32, u, &mut num, &mut den);
            }
            (num, den)
        })
        .reduce(
            || (Vec::new(), Vec::new()),
            |a, b| {
                if a.0.is_empty() {
                    return b;
                }
                if b.0.is_empty() {
                    return a;
                }
                let (mut an, mut ad) = a;
                an.iter_mut().zip(&b.0).for_each(|(x, y)| *x += y);
                ad.iter_mut().zip(&b.1).for_each(|(x, y)| *x += y);
                (an, ad)
            },
        );
    if num.is_empty() { (vec![0.0; len], vec![0.0; len]) } else { (num, den) }
}

/// One image moved back by `shift` and added to the sums with weight `wt` (negative to take it
/// away again).
fn splat_one(img: &[f32], scan: [usize; 2], shift: [f64; 2], wt: f32, u: usize, num: &mut [f32], den: &mut [f32]) {
    let [h, w] = scan;
    let (hu, wu) = (h * u, w * u);
    // Where pixel (y, x) lands: (y - shift) u + (u - 1) / 2, the same fraction for all.
    let oy = -shift[1] * u as f64 + (u as f64 - 1.0) / 2.0;
    let ox = -shift[0] * u as f64 + (u as f64 - 1.0) / 2.0;
    let (fy, fx) = (oy.floor(), ox.floor());
    let (ty, tx) = ((oy - fy) as f32, (ox - fx) as f32);
    let (fy, fx) = (fy as i64, fx as i64);
    for y in 0..h {
        for (dy, wy) in [(0i64, 1.0 - ty), (1, ty)] {
            let row = (y * u) as i64 + fy + dy;
            if wy == 0.0 || row < 0 || row >= hu as i64 {
                continue;
            }
            let (nr, dr) = (&mut num[row as usize * wu..(row as usize + 1) * wu], &mut den[row as usize * wu..(row as usize + 1) * wu]);
            let src = &img[y * w..(y + 1) * w];
            for (x, v) in src.iter().enumerate() {
                for (dx, wx) in [(0i64, 1.0 - tx), (1, tx)] {
                    let col = (x * u) as i64 + fx + dx;
                    if col >= 0 && col < wu as i64 {
                        let f = wt * wy * wx;
                        nr[col as usize] += f * v;
                        dr[col as usize] += f;
                    }
                }
            }
        }
    }
}

/// A Gaussian blur of `sigma` pixels, rows then columns.
fn smooth(v: &[f32], h: usize, w: usize, sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as i64;
    let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32).collect();
    let mut rows = vec![0f32; h * w];
    rows.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for (x, a) in o.iter_mut().enumerate() {
            for (i, kv) in k.iter().enumerate() {
                let xx = x as i64 + i as i64 - r;
                if xx >= 0 && xx < w as i64 {
                    *a += kv * v[y * w + xx as usize];
                }
            }
        }
    });
    let mut out = vec![0f32; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        for (i, kv) in k.iter().enumerate() {
            let yy = y as i64 + i as i64 - r;
            if yy >= 0 && yy < h as i64 {
                for (a, b) in o.iter_mut().zip(&rows[yy as usize * w..(yy as usize + 1) * w]) {
                    *a += kv * b;
                }
            }
        }
    });
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The specimen: soft bumps, and a point (a bump of 0.5 pixels) at (23.3, 20.6), away from them.
    fn specimen(x: f64, y: f64) -> f64 {
        let bump = |cx: f64, cy: f64, s: f64| (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * s * s)).exp();
        bump(10.0, 12.0, 2.0) + 0.8 * bump(36.0, 9.0, 3.0) + 0.6 * bump(14.0, 37.0, 1.5) + 0.9 * bump(38.0, 34.0, 2.5) + 0.5 * bump(28.0, 41.0, 1.8) + bump(23.3, 20.6, 0.5)
    }

    /// A 48 x 48 scan of 24 x 24 patterns, a bright disc of radius 8 at (12, 12): each disc pixel
    /// at k (pattern pixels from the centre) sees the specimen moved by `per_px` R(`turn`) k scan
    /// pixels. Pixels in `left_out` are huge.
    pub(crate) fn made_up(per_px: f64, turn: f64, left_out: &[usize]) -> Held {
        let (scan, det) = ([48usize, 48usize], [24usize, 24usize]);
        let n = scan[0] * scan[1];
        let (c, s) = (turn.to_radians().cos(), turn.to_radians().sin());
        let mut data = vec![1f32; det[0] * det[1] * n];
        for p in 0..det[0] * det[1] {
            let k = [(p % det[1]) as f64 + 0.5 - 12.0, (p / det[1]) as f64 + 0.5 - 12.0];
            if left_out.contains(&p) {
                data[p * n..(p + 1) * n].fill(1e7);
                continue;
            }
            if k[0].hypot(k[1]) >= 8.0 {
                continue;
            }
            let sh = [per_px * (c * k[0] - s * k[1]), per_px * (s * k[0] + c * k[1])];
            for i in 0..n {
                let (x, y) = ((i % scan[1]) as f64, (i / scan[1]) as f64);
                data[p * n + i] = (100.0 * (1.0 + 0.3 * specimen(x - sh[0], y - sh[1]))) as f32;
            }
        }
        Held::from_f32(scan, det, data)
    }

    /// The point's contrast: the most over its 3 x 3 scan pixels, over the mean of the image.
    fn point(img: &[f32], u: usize) -> f64 {
        let (w, mean) = (48 * u, img.iter().map(|v| *v as f64).sum::<f64>() / img.len() as f64);
        let (cx, cy) = ((23.3 * u as f64 + (u as f64 - 1.0) / 2.0).round() as usize, (20.6 * u as f64 + (u as f64 - 1.0) / 2.0).round() as usize);
        let r = 2 * u;
        (cy - r..=cy + r).flat_map(|y| (cx - r..=cx + r).map(move |x| img[y * w + x] as f64 / mean - 1.0)).fold(f64::MIN, f64::max)
    }

    #[test]
    fn the_defocus_and_turn_come_back_and_the_point_is_sharper() {
        // 0.5 scan pixels a pattern pixel; a pattern pixel 2.5 mrad, the step 0.1 nm: 20 nm.
        for (per_px, turn, want_df, want_turn) in [(0.5, 30.0, 20.0, 30.0), (-0.5, 120.0, -20.0, 120.0), (0.5, 250.0, -20.0, 70.0)] {
            let held = made_up(per_px, turn, &[]);
            let (c, r) = crate::fourd::bright_disc(&held.mean, held.det).unwrap();
            let a = align(&held, c, r, None, None, &Stop::never()).unwrap();
            let f = a.found(2.5e-3, 0.1);
            assert!((f.defocus - want_df).abs() < 0.4, "defocus {} against {want_df}", f.defocus);
            assert!((f.turn - want_turn).abs() < 1.0, "turn {} against {want_turn}", f.turn);
            assert!(f.astig < 0.4 && !f.mirror, "{f:?}");
            let (plain, one, two) = (point(&a.plain(), 1), point(&a.render(1), 1), point(&a.render(2), 2));
            assert!(one > 3.0 * plain && two > 3.0 * plain && two > one, "plain {plain}, corrected {one}, upsampled {two}");
        }
    }

    #[test]
    fn a_mirrored_pattern_is_found_mirrored() {
        // Mirrored: the pattern's axes swapped, then turned.
        let m = [[0.0, 0.5], [0.5, 0.0]];
        let f = found(m, 2.5e-3, 0.1);
        assert!(f.mirror && (f.defocus - 20.0).abs() < 1e-9 && f.turn.abs() < 1e-9, "{f:?}");
        let t = 40f64.to_radians();
        let r = [[t.cos(), -t.sin()], [t.sin(), t.cos()]];
        let m = [[0.5 * r[0][1], 0.5 * r[0][0]], [0.5 * r[1][1], 0.5 * r[1][0]]];
        let f = found(m, 2.5e-3, 0.1);
        assert!(f.mirror && (f.defocus - 20.0).abs() < 1e-9 && (f.turn - 40.0).abs() < 1e-9, "{f:?}");
    }

    #[test]
    fn pixels_left_out_are_not_used() {
        let left = [11 * 24 + 12, 13 * 24 + 9, 5 * 24 + 14];
        let held = made_up(0.5, 30.0, &left);
        let mut mask = vec![false; 24 * 24];
        for p in left {
            mask[p] = true;
        }
        let a = align(&held, [12.0, 12.0], 8.0, Some(&mask), None, &Stop::never()).unwrap();
        let f = a.found(2.5e-3, 0.1);
        assert!((f.defocus - 20.0).abs() < 0.4 && (f.turn - 30.0).abs() < 1.0, "{f:?}");
        let img = a.render(2);
        let mean = img.iter().map(|v| *v as f64).sum::<f64>() / img.len() as f64;
        assert!(img.iter().all(|v| v.is_finite() && (*v as f64) < 2.0 * mean));
    }
}
