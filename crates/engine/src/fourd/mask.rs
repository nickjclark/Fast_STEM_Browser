//! The pattern pixels a scan leaves out, and filling them in.
//!
//! Every scan has a mask, on from the start: the file's own (pyxem keeps one), the detector's
//! cross, hot pixels and blinking pixels. Every step after (detectors, centre of mass, PCA and
//! NMF, SSB, profiles) leaves those pixels out. Heal fills them instead, in every pattern, from
//! their kept neighbours.
//!
//! - Cross: a Merlin Quad's raw frames have a cross between its four chips, two pixels wide,
//!   whose pixels are wider than the rest and read higher. Found in the mean pattern as columns
//!   (and rows) whose values stand apart from those four pixels to either side, all down the
//!   pattern ([`find_cross`]). Files that spread the wide pixels out (pyxem's 515 x 515) have
//!   none to find.
//! - Hot pixels: far brighter than their neighbours in the mean pattern (`prep::hot_pixels`).
//! - Blinking pixels: bright in some frames only. Each pixel's largest value over the scan, in
//!   one pass, against its neighbours' ([`blinking`]).

use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use super::{Cell, Cube, Held, HeldData, prep};
use crate::task::Stop;

/// What a pixel of [`Marks`] is left out for: bits, any of them together.
pub const FILE: u8 = 1;
pub const CROSS: u8 = 2;
pub const HOT: u8 = 4;
pub const BLINKING: u8 = 8;

/// Where the cross is: on, off, or found in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CrossMode {
    #[default]
    Auto,
    Off,
    On,
}

/// The mask's settings for a file's scan. A number that is NaN is Auto: found in the file.
#[derive(Clone, Copy, Debug)]
pub struct MaskSettings {
    pub cross: CrossMode,
    /// The cross's column and row (full pattern pixels, from the left and top edges: 256 is
    /// between pixels 255 and 256), and the width of each arm in pixels: Width the up-and-down
    /// arm's, Height the across arm's.
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub hot: bool,
    pub blinking: bool,
}

impl Default for MaskSettings {
    fn default() -> Self {
        MaskSettings { cross: CrossMode::Auto, x: f64::NAN, y: f64::NAN, width: f64::NAN, height: f64::NAN, hot: true, blinking: true }
    }
}

/// Equal when every setting is, Auto (NaN) equal to Auto.
impl PartialEq for MaskSettings {
    fn eq(&self, o: &Self) -> bool {
        let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
        self.cross == o.cross && self.hot == o.hot && self.blinking == o.blinking && same(self.x, o.x) && same(self.y, o.y) && same(self.width, o.width) && same(self.height, o.height)
    }
}

impl MaskSettings {
    /// A number that differs for different settings, and is 0 for the defaults.
    pub fn key(&self) -> u64 {
        if *self == Self::default() {
            return 0;
        }
        let mut k: u64 = 0xcbf2_9ce4_8422_2325;
        let mut add = |v: u64| k = (k ^ v).wrapping_mul(0x100_0000_01b3);
        add(self.cross as u64 + 1);
        for v in [self.x, self.y, self.width, self.height] {
            add(if v.is_nan() { u64::MAX } else { v.to_bits() });
        }
        add(self.hot as u64 + 2 * self.blinking as u64 + 7);
        k | 1
    }

    /// The cross to leave out, `found` filling in the numbers that are Auto: none if Off, or if
    /// Auto found none and none is set by hand. On with nothing found, the middle, two pixels.
    pub fn cross_of(&self, found: Option<Cross>, det: [usize; 2]) -> Option<Cross> {
        let set = [self.x, self.y, self.width, self.height];
        let by_hand = set.iter().any(|v| v.is_finite());
        let base = match (self.cross, found) {
            (CrossMode::Off, _) => return None,
            (CrossMode::Auto, None) if !by_hand => return None,
            (_, Some(f)) => f,
            (_, None) => Cross::middle(det),
        };
        let pick = |v: f64, b: f64| if v.is_finite() { v } else { b };
        Some(Cross { x: pick(self.x, base.x), y: pick(self.y, base.y), width: pick(self.width, base.width).max(0.0), height: pick(self.height, base.height).max(0.0) })
    }
}

/// A cross on the patterns, in full pattern pixels: the middle of its up-and-down arm at column
/// `x`, of its across arm at row `y`, each `width` and `height` pixels wide (0: no such arm).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cross {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Cross {
    /// The middle of patterns `det`, two pixels wide each way: a Merlin Quad's raw frames.
    pub fn middle(det: [usize; 2]) -> Cross {
        Cross { x: (det[1] / 2) as f64, y: (det[0] / 2) as f64, width: 2.0, height: 2.0 }
    }

    /// Whether full pattern pixel column (or row) `v` is in an arm about `at`, `wide` across: its
    /// centre from `at - wide / 2` up to, not including, `at + wide / 2`.
    fn within(v: usize, at: f64, wide: f64) -> bool {
        let c = v as f64 + 0.5;
        wide > 0.0 && c >= at - wide / 2.0 && c < at + wide / 2.0
    }

    /// The cross on patterns `det` binned `bin` x `bin` (of full patterns `det` times `bin`): a
    /// binned pixel is in it if any full pixel in it is.
    pub fn covers(&self, det: [usize; 2], bin: usize) -> Vec<bool> {
        let b = bin.max(1);
        let cols: Vec<bool> = (0..det[1]).map(|x| (x * b..(x + 1) * b).any(|v| Self::within(v, self.x, self.width))).collect();
        let rows: Vec<bool> = (0..det[0]).map(|y| (y * b..(y + 1) * b).any(|v| Self::within(v, self.y, self.height))).collect();
        (0..det[0] * det[1]).map(|p| rows[p / det[1]] || cols[p % det[1]]).collect()
    }
}

/// How far either side the cross's columns are compared with: crosses up to 7 pixels wide.
const SIDE: usize = 4;

/// The cross in a mean pattern `det` binned `bin`, in full pattern pixels: each arm a run of up
/// to 8 columns (rows) whose values stand apart from those `SIDE` pixels to either side all down
/// the pattern. The pattern is cut into 8 bands across the arm; in at least 7 of them the column's
/// sum over the band is over 1.25 or under 0.8 times the mean of the two side columns' sums
/// (the other band may hold the other arm). The bright disc, or a Bragg disc, stands apart in a
/// few bands only. Of several such runs, the one that stands apart most. None if neither arm is
/// found.
pub fn find_cross(mean: &[f32], det: [usize; 2], bin: usize) -> Option<Cross> {
    if mean.len() != det[0] * det[1] {
        return None;
    }
    let (h, w) = (det[0], det[1]);
    let b = bin.max(1) as f64;
    let cols = arm(w, h, &|along, across| mean[across * w + along]);
    let rows = arm(h, w, &|along, across| mean[along * w + across]);
    if cols.is_none() && rows.is_none() {
        return None;
    }
    let (x, width) = cols.map_or(((w / 2) as f64 * b, 0.0), |(a, n)| (a * b, n * b));
    let (y, height) = rows.map_or(((h / 2) as f64 * b, 0.0), |(a, n)| (a * b, n * b));
    Some(Cross { x, y, width, height })
}

/// Bands the pattern is cut into across an arm.
const BANDS: usize = 8;

/// One arm: (its middle, its width) in pixels of the pattern given, along an axis `len` long,
/// each line `other` long; `at(along, across)` is the mean pattern's value.
fn arm(len: usize, other: usize, at: &(dyn Fn(usize, usize) -> f32 + Sync)) -> Option<(f64, f64)> {
    if len < 2 * SIDE + 2 || other < 2 * BANDS {
        return None;
    }
    // Each line's ratio in each band, and their typical size (the median band's).
    let ratio: Vec<f32> = (0..len)
        .into_par_iter()
        .map(|v| {
            if v < SIDE || v + SIDE >= len {
                return 1.0;
            }
            let mut r: Vec<f32> = (0..BANDS)
                .map(|k| {
                    let (mut x, mut side) = (0f64, 0f64);
                    for u in k * other / BANDS..(k + 1) * other / BANDS {
                        let (a, l, rr) = (at(v, u), at(v - SIDE, u), at(v + SIDE, u));
                        if a.is_finite() && l.is_finite() && rr.is_finite() {
                            x += a as f64;
                            side += 0.5 * (l + rr) as f64;
                        }
                    }
                    if side > 0.0 { (x / side) as f32 } else if x > 0.0 { f32::INFINITY } else { 1.0 }
                })
                .collect();
            r.sort_by(f32::total_cmp);
            let (low, high) = (r[BANDS - 2], r[1]);
            // Apart in all but one band, the same way.
            if high > 1.25 { high } else if low < 0.8 { low } else { 1.0 }
        })
        .collect();
    let apart = |r: f32| !(0.8..=1.25).contains(&r);
    let mut best: Option<(f64, f64, f32)> = None;
    let mut v = 0;
    while v < len {
        if !apart(ratio[v]) {
            v += 1;
            continue;
        }
        let start = v;
        while v < len && apart(ratio[v]) {
            v += 1;
        }
        let n = v - start;
        if n <= 8 {
            let strength: f32 = ratio[start..v].iter().map(|r| r.ln().abs()).sum::<f32>() / n as f32;
            if best.is_none_or(|b| strength > b.2) {
                best = Some(((start + v) as f64 / 2.0, n as f64, strength));
            }
        }
    }
    best.map(|(a, n, _)| (a, n))
}

/// What each pixel of a scan's finest patterns is left out for (bits [`FILE`], [`CROSS`],
/// [`HOT`], [`BLINKING`]), on patterns `det` binned `bin`. Copies binned further leave out a
/// binned pixel if any pixel in it is left out ([`Marks::on`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Marks {
    pub det: [usize; 2],
    pub bin: usize,
    pub kind: Vec<u8>,
}

impl Marks {
    /// The pixels left out, on patterns `det` binned `bin` (a multiple of this one's binning);
    /// None if nothing is left out, or the binning doesn't fit.
    pub fn on(&self, det: [usize; 2], bin: usize) -> Option<Vec<bool>> {
        let k = bin / self.bin.max(1);
        if k == 0 || bin % self.bin.max(1) != 0 || det[0] * k > self.det[0] || det[1] * k > self.det[1] || !self.kind.iter().any(|v| *v != 0) {
            return None;
        }
        let mut out = vec![false; det[0] * det[1]];
        for y in 0..det[0] * k {
            for x in 0..det[1] * k {
                if self.kind[y * self.det[1] + x] != 0 {
                    out[(y / k) * det[1] + x / k] = true;
                }
            }
        }
        Some(out)
    }

    /// How many pixels each kind leaves out (a pixel counts for the first of file, cross, hot,
    /// blinking it is left out for).
    pub fn counts(&self) -> [usize; 4] {
        let mut c = [0; 4];
        for v in &self.kind {
            if let Some(i) = [FILE, CROSS, HOT, BLINKING].iter().position(|b| v & b != 0) {
                c[i] += 1;
            }
        }
        c
    }

    /// These marks with `bit` cleared, then set where `on` is.
    pub fn with(&self, bit: u8, on: Option<&[bool]>) -> Marks {
        let mut kind: Vec<u8> = self.kind.iter().map(|v| v & !bit).collect();
        if let Some(on) = on.filter(|o| o.len() == kind.len()) {
            for (k, o) in kind.iter_mut().zip(on) {
                if *o {
                    *k |= bit;
                }
            }
        }
        Marks { kind, ..*self }
    }

    /// Each mark moved as each pattern is moved by its shift (x, y) in these pixels (the pixel at
    /// p shows what was at p + shift): a pixel is left out if it is in any pattern.
    pub fn moved(&self, shifts: &[(i64, i64)]) -> Marks {
        let mut s: Vec<(i64, i64)> = shifts.to_vec();
        s.sort_unstable();
        s.dedup();
        let (h, w) = (self.det[0] as i64, self.det[1] as i64);
        let kind = (0..self.kind.len())
            .into_par_iter()
            .map(|p| {
                let (y, x) = ((p as i64) / w, (p as i64) % w);
                s.iter().fold(0u8, |a, (sx, sy)| {
                    let (yy, xx) = (y + sy, x + sx);
                    if (0..h).contains(&yy) && (0..w).contains(&xx) { a | self.kind[(yy * w + xx) as usize] } else { a }
                })
            })
            .collect();
        Marks { kind, ..*self }
    }
}

/// A scan's mask as its settings make it, from the file `cube` and its finest patterns `finest`
/// (the full-size copy when there is one): the cross used, and the marks (None if nothing is left
/// out). Blinking pixels take a pass over every pattern, kept for the next time.
pub fn scan_marks(cube: &Cube, finest: &Held, s: &MaskSettings, stop: &Stop) -> (Option<Cross>, Option<Marks>) {
    let (det, bin) = (finest.det, finest.bin.max(1));
    let full = [det[0] * bin, det[1] * bin];
    let found = find_cross(&finest.mean, det, bin).or_else(|| (cube.quad && cube.mask.is_none()).then(|| Cross::middle(full)));
    let cross = s.cross_of(found, full);
    let mut kind = vec![0u8; det[0] * det[1]];
    if let Some(m) = cube.mask_binned(bin, None) {
        for (k, v) in kind.iter_mut().zip(m) {
            *k |= v as u8 * FILE;
        }
    }
    if let Some(c) = &cross {
        for (k, v) in kind.iter_mut().zip(c.covers(det, bin)) {
            *k |= v as u8 * CROSS;
        }
    }
    if s.hot {
        for (k, v) in kind.iter_mut().zip(prep::hot_pixels(&finest.mean, det, 5.0)) {
            if *k == 0 && v {
                *k = HOT;
            }
        }
    }
    if s.blinking {
        if let Ok(most) = pixel_max(finest, stop) {
            let already: Vec<bool> = kind.iter().map(|k| *k != 0).collect();
            for (k, v) in kind.iter_mut().zip(blinking(&most, det, &already)) {
                if v {
                    *k = BLINKING;
                }
            }
        }
    }
    let marks = kind.iter().any(|k| *k != 0).then_some(Marks { det, bin, kind });
    (cross, marks)
}

/// The largest values found last, by the patterns they are of.
static MOST: Mutex<Vec<(crate::ResultId, Arc<Vec<f32>>)>> = Mutex::new(Vec::new());

/// Each pattern pixel's largest value over the scan: one pass, kept for the same patterns.
pub fn pixel_max(held: &Held, stop: &Stop) -> Result<Arc<Vec<f32>>, String> {
    if let Some(m) = MOST.lock().unwrap().iter().find(|m| m.0 == held.id()) {
        return Ok(m.1.clone());
    }
    let (n, per) = (held.n(), held.det[0] * held.det[1]);
    fn most<T: Cell>(d: &[T], n: usize) -> Vec<f32> {
        d.par_chunks(n.max(1)).map(|r| r.iter().fold(f32::NEG_INFINITY, |a, v| a.max(v.f()))).collect()
    }
    let out = match &held.data {
        HeldData::U8(d) => most(d, n),
        HeldData::U16(d) => most(d, n),
        HeldData::F32(d) => most(d, n),
        HeldData::Full(f) => {
            let states = f.pass(n, &|k| k, stop, &|| vec![f32::NEG_INFINITY; per], &|s, _, fr| {
                for (a, v) in s.iter_mut().zip(fr) {
                    *a = a.max(*v);
                }
            }, &|_| {})?;
            let mut m = vec![f32::NEG_INFINITY; per];
            for s in states {
                for (a, v) in m.iter_mut().zip(s) {
                    *a = a.max(v);
                }
            }
            m
        }
        HeldData::Rank(_) => {
            let mut m = vec![0f32; per];
            m.par_iter_mut().enumerate().for_each(|(p, v)| {
                let mut run = vec![0f32; n];
                held.add_run(p, &mut run);
                *v = run.iter().fold(f32::NEG_INFINITY, |a, x| a.max(*x));
            });
            m
        }
    };
    stop.check().map_err(|_| "stopped".to_string())?;
    let out = Arc::new(out);
    let mut kept = MOST.lock().unwrap();
    kept.insert(0, (held.id(), out.clone()));
    kept.truncate(4);
    Ok(out)
}

/// Blinking pixels: a pixel whose largest value over the scan (`most`) is over 3 times its
/// neighbours' (the fourth largest of the 24 within two pixels, so that the edge of the bright
/// disc, where many neighbours are dark, is not taken) plus 3 times the pattern's typical largest
/// value (the median), so that a dark pixel's few counts don't count. Pixels `already` left out
/// are not looked at, nor taken as neighbours.
pub fn blinking(most: &[f32], det: [usize; 2], already: &[bool]) -> Vec<bool> {
    let (h, w) = (det[0], det[1]);
    if most.len() != h * w {
        return vec![false; most.len()];
    }
    let mut all: Vec<f32> = most.iter().zip(already).filter(|(v, a)| !**a && v.is_finite()).map(|(v, _)| *v).collect();
    if all.is_empty() {
        return vec![false; most.len()];
    }
    let k = all.len() / 2;
    let typical = all.select_nth_unstable_by(k, f32::total_cmp).1.abs().max(1e-6);
    (0..h * w)
        .into_par_iter()
        .map(|i| {
            if already.get(i).copied().unwrap_or(false) || !most[i].is_finite() {
                return false;
            }
            let (y, x) = (i / w, i % w);
            let mut nb: Vec<f32> = Vec::with_capacity(24);
            for dy in -2i64..=2 {
                for dx in -2i64..=2 {
                    let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                    if (dy, dx) != (0, 0) && (0..h as i64).contains(&yy) && (0..w as i64).contains(&xx) {
                        let j = yy as usize * w + xx as usize;
                        if !already.get(j).copied().unwrap_or(false) && most[j].is_finite() {
                            nb.push(most[j]);
                        }
                    }
                }
            }
            if nb.len() < 8 {
                return false;
            }
            nb.sort_by(|a, b| b.total_cmp(a));
            most[i] > 3.0 * nb[3] + 3.0 * typical
        })
        .collect()
}

/// How to fill each left-out pixel of patterns `det` from kept ones: its value is the sum of
/// theirs times the weights. Filled in rings from the kept pixels inwards, each pixel the mean of
/// its eight neighbours that are kept or filled in an earlier ring; a pixel with no kept pixel
/// anywhere is 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Fill {
    pub det: [usize; 2],
    pub each: Vec<(u32, Vec<(u32, f32)>)>,
}

impl Fill {
    pub fn of(mask: &[bool], det: [usize; 2]) -> Fill {
        let (h, w) = (det[0], det[1]);
        let mut known: Vec<Option<Vec<(u32, f32)>>> = mask.iter().enumerate().map(|(p, m)| (!*m).then(|| vec![(p as u32, 1.0)])).collect();
        let mut left: Vec<usize> = (0..mask.len()).filter(|p| mask[*p]).collect();
        let mut each = Vec::with_capacity(left.len());
        while !left.is_empty() {
            let ring: Vec<(usize, Vec<(u32, f32)>)> = left
                .iter()
                .filter_map(|&p| {
                    let (y, x) = (p / w, p % w);
                    let mut from: Vec<&Vec<(u32, f32)>> = Vec::new();
                    for dy in -1i64..=1 {
                        for dx in -1i64..=1 {
                            let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                            if (dy, dx) != (0, 0) && (0..h as i64).contains(&yy) && (0..w as i64).contains(&xx) {
                                if let Some(k) = &known[yy as usize * w + xx as usize] {
                                    from.push(k);
                                }
                            }
                        }
                    }
                    if from.is_empty() {
                        return None;
                    }
                    let share = 1.0 / from.len() as f32;
                    let mut sum: Vec<(u32, f32)> = from.iter().flat_map(|k| k.iter().map(|(q, wt)| (*q, wt * share))).collect();
                    sum.sort_by_key(|q| q.0);
                    let mut merged: Vec<(u32, f32)> = Vec::with_capacity(sum.len());
                    for (q, wt) in sum {
                        match merged.last_mut() {
                            Some(l) if l.0 == q => l.1 += wt,
                            _ => merged.push((q, wt)),
                        }
                    }
                    Some((p, merged))
                })
                .collect();
            if ring.is_empty() {
                // Nothing kept anywhere near: 0.
                each.extend(left.iter().map(|p| (*p as u32, Vec::new())));
                break;
            }
            for (p, k) in ring {
                each.push((p as u32, k.clone()));
                known[p] = Some(k);
            }
            left.retain(|p| known[*p].is_none());
        }
        each.sort_by_key(|e| e.0);
        Fill { det, each }
    }

    /// `values` (one pattern, or a mean pattern) with the left-out pixels filled.
    pub fn filled(&self, values: &[f32]) -> Vec<f32> {
        let mut out = values.to_vec();
        if values.len() != self.det[0] * self.det[1] {
            return out;
        }
        for (p, from) in &self.each {
            out[*p as usize] = from.iter().map(|(q, wt)| values[*q as usize] * wt).sum();
        }
        out
    }

    /// The same, in place, into a frame.
    pub(crate) fn fill_in(&self, values: &mut [f32]) {
        if values.len() != self.det[0] * self.det[1] {
            return;
        }
        for (p, from) in &self.each {
            values[*p as usize] = from.iter().map(|(q, wt)| values[*q as usize] * wt).sum();
        }
    }
}

/// A mean pattern with the pixels `mask` leaves out filled from their neighbours, for finding the
/// bright disc: a raw Merlin's cross reads higher than the pixels about it. As it is if nothing
/// is left out.
pub fn mean_without(mean: &[f32], det: [usize; 2], mask: Option<&[bool]>) -> Vec<f32> {
    match mask.filter(|m| m.len() == mean.len() && m.iter().any(|v| *v)) {
        Some(m) => Fill::of(m, det).filled(mean),
        None => mean.to_vec(),
    }
}

impl Held {
    /// Every pattern with the pixels `fill` fills filled from their kept neighbours. Full-size
    /// frames are filled as they are read: nothing is copied. Other held data is copied, in its
    /// own type (whole numbers rounded). None once `stop` says so.
    pub fn healed_while(&self, fill: &Arc<Fill>, stop: &Stop) -> Option<Held> {
        let n = self.n();
        if fill.det != self.det {
            return None;
        }
        if let HeldData::Full(f) = &self.data {
            let mean = fill.filled(&self.mean);
            let g = f.healed(fill.clone());
            return Some(Held { id: crate::ResultId::fresh(), scan: self.scan, det: self.det, bin: self.bin, mean, data: HeldData::Full(g), unread: (0, None), totals: None });
        }
        let per = self.det[0] * self.det[1];
        let mut at: Vec<Option<usize>> = vec![None; per];
        for (k, (p, _)) in fill.each.iter().enumerate() {
            at[*p as usize] = Some(k);
        }
        fn go<T: Cell>(d: &[T], n: usize, fill: &Fill, at: &[Option<usize>], stop: &Stop) -> Vec<T> {
            let mut out = vec![T::default(); d.len()];
            out.par_chunks_mut(n.max(1)).enumerate().for_each_init(|| vec![0f32; n], |buf, (p, run)| {
                if stop.check().is_err() {
                    return;
                }
                match at[p] {
                    None => run.copy_from_slice(&d[p * n..(p + 1) * n]),
                    Some(k) => {
                        buf.fill(0.0);
                        for (q, wt) in &fill.each[k].1 {
                            for (b, v) in buf.iter_mut().zip(&d[*q as usize * n..(*q as usize + 1) * n]) {
                                *b += wt * v.f();
                            }
                        }
                        for (o, b) in run.iter_mut().zip(buf.iter()) {
                            *o = T::near(*b);
                        }
                    }
                }
            });
            out
        }
        let data = match &self.data {
            HeldData::U8(d) => HeldData::U8(go(d, n, fill, &at, stop)),
            HeldData::U16(d) => HeldData::U16(go(d, n, fill, &at, stop)),
            HeldData::F32(d) => HeldData::F32(go(d, n, fill, &at, stop)),
            HeldData::Rank(_) => HeldData::F32(go(&self.runs(), n, fill, &at, stop)),
            HeldData::Full(_) => unreachable!("filled as read, above"),
        };
        stop.check().ok()?;
        Some(Held::made(self.scan, self.det, self.bin, data))
    }
}

impl Held {
    /// Whether the patterns are held as numbers in memory (not full-size frames read as they
    /// are needed, nor rebuilt from components).
    pub fn in_memory(&self) -> bool {
        matches!(self.data, HeldData::U8(_) | HeldData::U16(_) | HeldData::F32(_))
    }

    /// Heal `self`, made from `raw` moved by `shift` (whole pixels, as [`Held::shifted_while`]
    /// rounds them) and binned `b` x `b`, as if `raw` had been healed first: each left-out pixel's
    /// part of each pattern is taken back out and its filled value put in. Moving and binning add
    /// values up, so this is the same as healing first, without a healed copy of `raw`. Only
    /// for patterns held in memory. Nothing once `stop` says so.
    pub fn heal_made_from(&mut self, raw: &Held, fill: &Fill, shift: Option<&[(f64, f64)]>, b: usize, stop: &Stop) -> Result<(), String> {
        let n = raw.n();
        let b = b.max(1);
        let ([h, w], [dh, dw]) = (raw.det, self.det);
        if !raw.in_memory() || !self.in_memory() || fill.det != raw.det || self.n() != n || dh != h / b || dw != w / b {
            return Err("can't heal these patterns".into());
        }
        let s: Vec<(i64, i64)> = (0..n).map(|i| shift.and_then(|s| s.get(i)).map_or((0, 0), |v| (v.0.round() as i64, v.1.round() as i64))).collect();
        // Each left-out pixel's place among the binned ones, pattern by pattern.
        let place = |m: usize, i: usize| -> Option<usize> {
            let (y, x) = ((m / w) as i64 - s[i].1, (m % w) as i64 - s[i].0);
            ((0..(dh * b) as i64).contains(&y) && (0..(dw * b) as i64).contains(&x)).then(|| (y as usize / b) * dw + x as usize / b)
        };
        let value = |p: usize, i: usize| -> f32 {
            match &raw.data {
                HeldData::U8(d) => d[p * n + i] as f32,
                HeldData::U16(d) => d[p * n + i] as f32,
                HeldData::F32(d) => d[p * n + i],
                _ => 0.0,
            }
        };
        // Patterns in stretches, each stretch on one core: a stretch writes only its own
        // patterns' values.
        const STRETCH: usize = 256;
        fn go<T: Cell>(out: &mut [T], n: usize, fill: &Fill, place: &(dyn Fn(usize, usize) -> Option<usize> + Sync), value: &(dyn Fn(usize, usize) -> f32 + Sync), stop: &Stop) -> Result<(), String> {
            let o = super::SharedOut(out.as_mut_ptr());
            (0..n.div_ceil(STRETCH)).into_par_iter().try_for_each(|k| -> Result<(), String> {
                stop.check().map_err(|_| "stopped".to_string())?;
                for i in k * STRETCH..((k + 1) * STRETCH).min(n) {
                    for (m, from) in &fill.each {
                        let m = *m as usize;
                        let Some(q) = place(m, i) else { continue };
                        let healed: f32 = from.iter().map(|(p, wt)| wt * value(*p as usize, i)).sum();
                        // SAFETY: pattern i is written by its own stretch alone.
                        let at = unsafe { &mut *o.at(q * n + i) };
                        *at = T::near(at.f() - value(m, i) + healed);
                    }
                }
                Ok(())
            })
        }
        match &mut self.data {
            HeldData::U8(d) => go(d, n, fill, &place, &value, stop)?,
            HeldData::U16(d) => go(d, n, fill, &place, &value, stop)?,
            HeldData::F32(d) => go(d, n, fill, &place, &value, stop)?,
            _ => unreachable!("checked above"),
        }
        let data = std::mem::replace(&mut self.data, HeldData::F32(Vec::new()));
        let h = Held::made(self.scan, self.det, self.bin, data);
        (self.data, self.mean) = (h.data, h.mean);
        self.id = crate::ResultId::fresh();
        self.totals = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mean pattern 64 x 64: a background falling off from the middle, a bright disc, and
    /// a cross of two columns and two rows through (32, 32) that read 2.5 times higher.
    fn quad_mean(cross: bool) -> Vec<f32> {
        (0..64 * 64)
            .map(|i| {
                let (x, y) = ((i % 64) as f64 + 0.5, (i / 64) as f64 + 0.5);
                let r = (x - 30.0).hypot(y - 34.0);
                let v = if r < 8.0 { 500.0 } else { 40.0 / (1.0 + r / 10.0) };
                let wide = cross && ((i % 64) / 2 == 15 + 1 || (i / 64) / 2 == 16);
                (v * if wide { 2.5 } else { 1.0 }) as f32
            })
            .collect()
    }

    #[test]
    fn the_cross_is_found_where_it_is_and_nowhere_without_one() {
        let c = find_cross(&quad_mean(true), [64, 64], 1).expect("found");
        assert_eq!(c, Cross { x: 33.0, y: 33.0, width: 2.0, height: 2.0 });
        assert_eq!(find_cross(&quad_mean(false), [64, 64], 1), None);
        // Found on patterns binned 2 x 2, in full pattern pixels.
        let m = quad_mean(true);
        let binned: Vec<f32> = (0..32 * 32).map(|p| (0..4).map(|k| m[((p / 32) * 2 + k / 2) * 64 + (p % 32) * 2 + k % 2]).sum()).collect();
        let c = find_cross(&binned, [32, 32], 2).expect("found binned");
        assert_eq!((c.x, c.y, c.width, c.height), (33.0, 33.0, 2.0, 2.0));
        // A cross of zeros (a gap) is found too.
        let gap: Vec<f32> = quad_mean(false).iter().enumerate().map(|(i, v)| if i % 64 == 20 { 0.0 } else { *v }).collect();
        let c = find_cross(&gap, [64, 64], 1).expect("gap");
        assert_eq!((c.x, c.width, c.height), (20.5, 1.0, 0.0));
    }

    #[test]
    fn the_cross_covers_its_columns_and_rows_and_its_settings_fill_in_auto() {
        let c = Cross { x: 4.0, y: 3.5, width: 2.0, height: 1.0 };
        let m = c.covers([8, 8], 1);
        let cols: Vec<usize> = (0..8).filter(|x| m[7 * 8 + x]).collect();
        let rows: Vec<usize> = (0..8).filter(|y| m[y * 8]).collect();
        assert_eq!((cols, rows), (vec![3, 4], vec![3]));
        // Binned 2 x 2: columns 1 and 2 hold full columns 3 and 4.
        let b = c.covers([4, 4], 2);
        assert_eq!((0..4).filter(|x| b[3 * 4 + x]).collect::<Vec<_>>(), vec![1, 2]);
        let found = Some(Cross { x: 256.0, y: 256.0, width: 2.0, height: 2.0 });
        let det = [512, 512];
        let auto = MaskSettings::default();
        assert_eq!(auto.cross_of(found, det), found);
        assert_eq!(auto.cross_of(None, det), None);
        assert_eq!(MaskSettings { cross: CrossMode::Off, ..auto }.cross_of(found, det), None);
        assert_eq!(MaskSettings { cross: CrossMode::On, ..auto }.cross_of(None, det), Some(Cross::middle(det)));
        let moved = MaskSettings { x: 250.0, height: 4.0, ..auto };
        assert_eq!(moved.cross_of(found, det), Some(Cross { x: 250.0, y: 256.0, width: 2.0, height: 4.0 }));
        // Set by hand, Auto with nothing found still has it.
        assert_eq!(moved.cross_of(None, det), Some(Cross { x: 250.0, y: 256.0, width: 2.0, height: 4.0 }));
        assert_eq!(auto.key(), 0);
        assert_ne!(moved.key(), 0);
        assert_ne!(moved.key(), MaskSettings { x: 251.0, ..moved }.key());
    }

    #[test]
    fn blinking_pixels_are_found_and_the_bright_disc_is_not() {
        let (h, w) = (40, 40);
        // Largest values: a disc of 90 (its edge beside a background of 3), and two pixels that
        // flash to 60 and 200 in the background.
        let mut most: Vec<f32> = (0..h * w).map(|i| if ((i % w) as f64 - 20.0).hypot((i / w) as f64 - 20.0) < 9.0 { 90.0 } else { 3.0 }).collect();
        most[5 * w + 5] = 60.0;
        most[33 * w + 30] = 200.0;
        let none = vec![false; h * w];
        let b = blinking(&most, [h, w], &none);
        let found: Vec<usize> = (0..h * w).filter(|i| b[*i]).collect();
        assert_eq!(found, vec![5 * w + 5, 33 * w + 30]);
        // One already left out is not found again.
        let mut already = none.clone();
        already[5 * w + 5] = true;
        assert_eq!(blinking(&most, [h, w], &already).iter().filter(|v| **v).count(), 1);
    }

    #[test]
    fn healing_fills_each_pixel_from_its_kept_neighbours() {
        // 5 x 5, values 10 y + x; the middle column (x = 2) and pixel (0, 0) left out.
        let det = [5, 5];
        let vals: Vec<f32> = (0..25).map(|p| (10 * (p / 5) + p % 5) as f32).collect();
        let mask: Vec<bool> = (0..25).map(|p| p % 5 == 2 || p == 0).collect();
        let fill = Fill::of(&mask, det);
        let got = fill.filled(&vals);
        // A column pixel: the mean of its kept neighbours either side (the row's own value, but
        // at the top and bottom, which have neighbours on one side only).
        for y in 1..4 {
            assert!((got[y * 5 + 2] - (10 * y + 2) as f32).abs() < 1e-4, "row {y}: {}", got[y * 5 + 2]);
        }
        assert!((got[2] - (1.0 + 3.0 + 11.0 + 13.0) / 4.0).abs() < 1e-4);
        // The corner: the mean of (0, 1), (1, 0), (1, 1).
        assert!((got[0] - (1.0 + 10.0 + 11.0) / 3.0).abs() < 1e-4);
        // Kept pixels are as they were.
        assert!((0..25).filter(|p| !mask[*p]).all(|p| got[p] == vals[p]));
        // A pixel two in from the kept ones is filled from the ring before it.
        let wide: Vec<bool> = (0..49).map(|p| (2..5).contains(&(p % 7))).collect();
        let g = Fill::of(&wide, [7, 7]).filled(&vec![4.0; 49]);
        assert!(g.iter().all(|v| (v - 4.0).abs() < 1e-5));
        // Held data healed: each pattern filled as one pattern is.
        let n = 6;
        let mut data = vec![0f32; 25 * n];
        for p in 0..25 {
            for i in 0..n {
                data[p * n + i] = vals[p] * (i + 1) as f32;
            }
        }
        data[2 * n + 3] = 1e6;
        let held = Held::from_f32([2, 3], det, data);
        let healed = held.healed_while(&Arc::new(fill.clone()), &Stop::never()).unwrap();
        for i in 0..n {
            let pat = healed.pattern(i / 3, i % 3);
            let want = fill.filled(&held.pattern(i / 3, i % 3));
            assert_eq!(pat, want);
            assert!(pat.iter().all(|v| *v < 1e5));
        }
        // Whole numbers are rounded.
        let bytes = Held::made([1, 1], [1, 3], 1, HeldData::U8(vec![1, 9, 2]));
        let f = Arc::new(Fill::of(&[false, true, false], [1, 3]));
        assert_eq!(bytes.healed_while(&f, &Stop::never()).unwrap().pattern(0, 0), vec![1.0, 2.0, 2.0]);
    }

    #[test]
    fn marks_bin_move_and_count() {
        let mut kind = vec![0u8; 16];
        kind[5] = CROSS;
        kind[6] = HOT | CROSS;
        kind[15] = BLINKING;
        let m = Marks { det: [4, 4], bin: 1, kind };
        assert_eq!(m.counts(), [0, 2, 0, 1]);
        assert_eq!(m.on([2, 2], 2), Some(vec![true, true, false, true]));
        assert_eq!(m.on([4, 4], 1).unwrap().iter().filter(|v| **v).count(), 3);
        // Moved one pixel either way: each mark also one to the left.
        let moved = m.moved(&[(0, 0), (1, 0)]);
        assert_eq!(moved.on([4, 4], 1).unwrap().iter().filter(|v| **v).count(), 5);
        assert_eq!(m.with(CROSS, None).counts(), [0, 0, 1, 1]);
    }
}
