//! Patch-PCA denoising of one image, or of several registered channels sharing patch positions.
//!
//! Patches are cut around atom columns (plus a grid over any area the columns leave uncovered),
//! decomposed, rebuilt from the leading components and pasted back through a Hann window.
//! Patches are cut on demand, so no stack of patches is held in memory.

use rayon::prelude::*;

use crate::decomp::{self, Decomposition, Method, Options, RowSource, Scaling, Scores};
use crate::filter::gaussian;
use crate::lattice::{Spacing, estimate_spacings};
use crate::peaks::{find_peaks, reflect, robust_threshold, subpixel_offsets, value_range};
use crate::{Control, Error, Setting};

/// Components computed. Useful cut-offs are almost always below 60.
pub const K_PROBE: usize = 80;
/// Above this many patches, a quick result from a subset is published first.
const PREVIEW_ABOVE: usize = 8000;
const PREVIEW_FIT: usize = 4000;

/// The controls. Each is a value or `Auto`; see [`resolve`] for what `Auto` fills in.
#[derive(Clone, Debug)]
pub struct PatchSettings {
    /// Patch half-size in pixels. Auto: `template_nm` converted with the calibration, or 12.
    pub half: Setting<usize>,
    /// Physical patch size that `half: Auto` aims for.
    pub template_nm: f64,
    /// Smallest distance between peaks in pixels. Auto: 0.6 of the finest lattice spacing, or 8.
    pub min_distance: Setting<usize>,
    /// Peak threshold relative to the 99.9th percentile. Auto: 0.25.
    pub threshold: Setting<f64>,
    /// Blur before the peak search, in pixels. Auto: 0.15 of the lattice spacing (at least 0.8),
    /// or 1.5.
    pub smooth_sigma: Setting<f64>,
    /// Components kept. Auto: where the components' images turn to noise.
    pub components: Setting<usize>,
    /// Poisson scaling. Auto: on for one channel of non-negative data, off otherwise.
    pub poisson: Setting<bool>,
    /// Align patches to sub-pixel column centres. Auto: off.
    pub subpixel: Setting<bool>,
    /// Exact or randomized solver. Auto: whichever needs less arithmetic.
    pub exact: Setting<bool>,
    /// Rounds of denoise, re-finding the peaks on each result. Auto: 1.
    pub passes: Setting<usize>,
    /// Channel whose peaks position the patches. Auto: the first.
    pub peak_channel: Setting<usize>,
    /// Component numbers to leave out, counted from 1.
    pub exclude: Vec<usize>,
    /// Radius in pixels of the central spike to flatten in the mean and first component; 0 = off.
    pub mask_centre: usize,
    /// Round patches: only the disc inside each square is fitted, and it is pasted back through a
    /// round window. Off (square patches) as in the Python app.
    pub round: bool,
    /// Publish a quick result from a subset of patches before the full fit.
    pub preview: bool,
    /// Limit on working memory, in bytes.
    pub memory_limit: usize,
}

impl Default for PatchSettings {
    fn default() -> Self {
        PatchSettings {
            half: Setting::Auto,
            template_nm: 1.0,
            min_distance: Setting::Auto,
            threshold: Setting::Auto,
            smooth_sigma: Setting::Auto,
            components: Setting::Auto,
            poisson: Setting::Auto,
            subpixel: Setting::Auto,
            exact: Setting::Auto,
            passes: Setting::Auto,
            peak_channel: Setting::Auto,
            exclude: Vec::new(),
            mask_centre: 0,
            round: false,
            preview: true,
            memory_limit: 8 << 30,
        }
    }
}

/// The settings actually used, with `Auto` filled in.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    pub half: usize,
    pub min_distance: usize,
    pub threshold: f64,
    pub smooth_sigma: f64,
    pub poisson: bool,
    pub subpixel: bool,
    pub passes: usize,
    pub peak_channel: usize,
    /// The lattice spacings the automatic values came from.
    pub lattice: Vec<Spacing>,
}

/// The patch half-size for a physical size and a pixel size in nm (0 if unknown).
pub fn half_from_nm(template_nm: f64, scale_nm: f64) -> usize {
    if scale_nm > 0.0 { ((0.5 * template_nm / scale_nm).round_ties_even() as usize).max(3) } else { 12 }
}

/// Patches wider than this are made 0.8 times the size by `half: Auto` (Nick, 28 Nov): at high
/// magnification 1 nm is over a hundred pixels, slow, and its neighbouring columns add little.
pub const LARGE_PATCH_PX: usize = 64;

/// The patch half-size `half: Auto` gives: `template_nm`, or 0.8 of it where that would be wider
/// than [`LARGE_PATCH_PX`].
pub fn auto_half(template_nm: f64, scale_nm: f64) -> usize {
    let h = half_from_nm(template_nm, scale_nm);
    if 2 * h + 1 > LARGE_PATCH_PX { half_from_nm(0.8 * template_nm, scale_nm) } else { h }
}

/// Spacing that sets the peak sampling: the finest, skipping one that looks like a harmonic of a
/// stronger, coarser lattice.
fn sampling_spacing(lat: &[Spacing]) -> Option<f64> {
    let mut c: Vec<&Spacing> = lat.iter().collect();
    c.sort_by(|a, b| a.spacing_px.partial_cmp(&b.spacing_px).unwrap());
    let first = c.first()?.spacing_px;
    Some(
        c.iter()
            .find(|s| !lat.iter().any(|o| (o.spacing_px - 2.0 * s.spacing_px).abs() < 0.15 * o.spacing_px && o.strength > s.strength))
            .map_or(first, |s| s.spacing_px),
    )
}

fn check_input(channels: &[&[f32]], w: usize, h: usize) -> Result<(), Error> {
    if channels.is_empty() {
        return Err(Error::Invalid("no image given".into()));
    }
    if w == 0 || h == 0 {
        return Err(Error::Invalid("the image is empty".into()));
    }
    if channels.iter().any(|c| c.len() != w * h) {
        return Err(Error::Invalid("all channels must have the same size".into()));
    }
    Ok(())
}

/// Fill in every `Auto`, except the number of components, which needs the decomposition.
pub fn resolve(channels: &[&[f32]], w: usize, h: usize, scale_nm: f64, s: &PatchSettings) -> Result<Resolved, Error> {
    check_input(channels, w, h)?;
    let peak_channel = s.peak_channel.or_auto(|| 0);
    if peak_channel >= channels.len() {
        return Err(Error::Invalid(format!("there is no channel {peak_channel}")));
    }
    let needs_lattice = s.min_distance.is_auto() || s.smooth_sigma.is_auto();
    let lattice = if needs_lattice { estimate_spacings(channels[peak_channel], w, h, scale_nm, 2, 0.15, 0.70) } else { Vec::new() };
    let sp = sampling_spacing(&lattice);
    let poisson = if channels.len() > 1 {
        false
    } else {
        match s.poisson {
            Setting::Value(v) => v,
            Setting::Auto => value_range(channels[0])?.0 >= 0.0,
        }
    };
    Ok(Resolved {
        half: s.half.or_auto(|| auto_half(s.template_nm, scale_nm)).max(1),
        min_distance: s.min_distance.or_auto(|| sp.map_or(8, |v| (0.6 * v).max(2.0).round_ties_even() as usize)).max(1),
        threshold: s.threshold.or_auto(|| 0.25),
        smooth_sigma: s.smooth_sigma.or_auto(|| sp.map_or(1.5, |v| (0.15 * v).max(0.8))),
        poisson,
        subpixel: s.subpixel.or_auto(|| false),
        passes: s.passes.or_auto(|| 1).max(1),
        peak_channel,
        lattice,
    })
}

/// Grid centres added wherever peak patches leave the frame uncovered, after the peaks.
/// A pixel counts as covered only by the central half of a patch, where the window has weight.
pub fn coverage_grid(peaks: &[[u32; 2]], w: usize, h: usize, half: usize) -> Vec<[u32; 2]> {
    let eff = (half / 2).max(1);
    let mut cov = vec![false; w * h];
    for p in peaks {
        let (y, x) = (p[0] as usize, p[1] as usize);
        let (x0, x1) = (x.saturating_sub(eff), (x + eff + 1).min(w));
        for yy in y.saturating_sub(eff)..(y + eff + 1).min(h) {
            cov[yy * w + x0..yy * w + x1].fill(true);
        }
    }
    let mut out = peaks.to_vec();
    for gy in (eff..h).step_by(eff) {
        for gx in (eff..w).step_by(eff) {
            if !cov[gy * w + gx] {
                out.push([gy as u32, gx as u32]);
            }
        }
    }
    out
}

/// Separable Hann window, peak 1.
pub fn make_window(size: usize) -> Vec<f32> {
    let w1: Vec<f64> = if size < 2 {
        vec![1.0; size]
    } else {
        (0..size).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (size - 1) as f64).cos()).collect()
    };
    let mut out: Vec<f32> = w1.iter().flat_map(|&a| w1.iter().map(move |&b| (a * b) as f32)).collect();
    let peak = out.iter().copied().fold(0.0f32, f32::max);
    if peak > 0.0 {
        out.iter_mut().for_each(|v| *v /= peak);
    }
    out
}

/// Round Hann window, peak 1: `0.5 + 0.5 cos(pi r / half)` out to `half` pixels from the
/// centre, zero beyond, so it fades to nothing at the edge of the disc a round patch keeps.
pub fn make_round_window(size: usize) -> Vec<f32> {
    let half = size.saturating_sub(1) / 2;
    if half == 0 {
        return vec![1.0; size * size];
    }
    let c = half as f64;
    (0..size)
        .flat_map(|y| {
            (0..size).map(move |x| {
                let r = ((y as f64 - c).powi(2) + (x as f64 - c).powi(2)).sqrt();
                if r < c { (0.5 + 0.5 * (std::f64::consts::PI * r / c).cos()) as f32 } else { 0.0 }
            })
        })
        .collect()
}

/// Noise scale of a channel: standard deviation of the image minus a 1 px blur.
pub fn channel_noise(img: &[f32], w: usize, h: usize, ctl: &Control) -> Result<f32, Error> {
    let sm = gaussian(img, w, h, 1.0, ctl)?;
    let n = img.len() as f64;
    let (sum, sq) = img
        .par_iter()
        .zip(sm.par_iter())
        .map(|(&a, &b)| {
            let r = (a - b) as f64;
            (r, r * r)
        })
        .reduce(|| (0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1));
    let var = (sq / n - (sum / n) * (sum / n)).max(0.0);
    Ok((var.sqrt() as f32).max(1e-9))
}

/// How well each component looks like an image: lag-1 correlation of its pixels. Structure
/// scores about 0.5 to 0.9 and pixel noise about 0.
pub fn component_structure(d: &Decomposition, p: usize, c: usize) -> Vec<f32> {
    (0..d.n_components)
        .into_par_iter()
        .map(|k| {
            let v = d.component(k);
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for plane in v.chunks_exact(p * p).take(c) {
                let mean = plane.iter().map(|&x| x as f64).sum::<f64>() / (p * p) as f64;
                let t: Vec<f64> = plane.iter().map(|&x| x as f64 - mean).collect();
                den += t.iter().map(|x| x * x).sum::<f64>();
                for i in 0..p {
                    for j in 1..p {
                        num += t[i * p + j] * t[i * p + j - 1];
                        num += t[j * p + i] * t[(j - 1) * p + i];
                    }
                }
            }
            (num / (2.0 * den.max(1e-12))) as f32
        })
        .collect()
}

/// Component cut-off from the structure scores: keep everything before the score settles at the
/// noise floor measured from the last components.
pub fn suggest_k(scores: &[f32]) -> usize {
    let (floor_tail, min_k, run) = (20usize, 2usize, 3usize);
    let n = scores.len();
    if n <= min_k {
        return n;
    }
    let tail = &scores[n - floor_tail.min((n / 4).max(4)).min(n)..];
    let mut sorted: Vec<f32> = tail.to_vec();
    sorted.sort_by(f32::total_cmp);
    let m = sorted.len();
    let median = if m % 2 == 1 { sorted[m / 2] as f64 } else { (sorted[m / 2 - 1] as f64 + sorted[m / 2] as f64) / 2.0 };
    let mean = tail.iter().map(|&v| v as f64).sum::<f64>() / m as f64;
    let std = (tail.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / m as f64).sqrt();
    let thr = (median + (4.0 * std).max(0.05)) as f32;
    let mut consec = 0;
    for (i, &s) in scores.iter().enumerate() {
        consec = if s < thr { consec + 1 } else { 0 };
        if consec >= run {
            return min_k.max(i + 1 - run);
        }
    }
    n
}

/// Patches read on demand from the channels.
struct PatchRows<'a> {
    channels: &'a [&'a [f32]],
    /// Each channel is divided by this as it is read.
    divide: &'a [f32],
    w: usize,
    h: usize,
    half: usize,
    centres: &'a [[u32; 2]],
    offsets: Option<&'a [[f32; 2]]>,
    /// For round patches, the pixels kept: the rest are set to zero, which leaves them out of
    /// the fit (they are the same in every patch).
    keep: Option<&'a [bool]>,
}

impl PatchRows<'_> {
    fn cut(&self, img: &[f32], top: isize, left: isize, out: &mut [f32]) {
        let p = 2 * self.half + 1;
        let (w, h) = (self.w, self.h);
        let inside = top >= 0 && left >= 0 && top as usize + p <= h && left as usize + p <= w;
        if inside {
            let (t, l) = (top as usize, left as usize);
            for (i, row) in out.chunks_exact_mut(p).enumerate() {
                row.copy_from_slice(&img[(t + i) * w + l..(t + i) * w + l + p]);
            }
        } else {
            for (i, row) in out.chunks_exact_mut(p).enumerate() {
                let y = reflect(top + i as isize, h);
                for (j, o) in row.iter_mut().enumerate() {
                    *o = img[y * w + reflect(left + j as isize, w)];
                }
            }
        }
    }

    fn fill(&self, idx: usize, row: &mut [f32], tmp: &mut [f32]) {
        let p = 2 * self.half + 1;
        let (y, x) = (self.centres[idx][0] as isize, self.centres[idx][1] as isize);
        let h = self.half as isize;
        for (c, plane) in row.chunks_exact_mut(p * p).enumerate() {
            let img = self.channels[c];
            match self.offsets {
                None => self.cut(img, y - h, x - h, plane),
                Some(off) => {
                    let (fy, fx, a, b) = split_offset(off[idx]);
                    let (t, l) = (y + fy - h, x + fx - h);
                    plane.fill(0.0);
                    for (dy, wy) in [(0isize, 1.0 - a), (1, a)] {
                        for (dx, wx) in [(0isize, 1.0 - b), (1, b)] {
                            self.cut(img, t + dy, l + dx, tmp);
                            let g = wy * wx;
                            plane.iter_mut().zip(tmp.iter()).for_each(|(o, &v)| *o += g * v);
                        }
                    }
                }
            }
            let s = self.divide[c];
            if s != 1.0 {
                plane.iter_mut().for_each(|v| *v /= s);
            }
            if let Some(keep) = self.keep {
                plane.iter_mut().zip(keep).filter(|(_, k)| !**k).for_each(|(v, _)| *v = 0.0);
            }
        }
    }
}

/// Whole-pixel step and fraction of a sub-pixel offset.
#[inline]
fn split_offset(o: [f32; 2]) -> (isize, isize, f32, f32) {
    let (oy, ox) = (o[0].clamp(-0.999, 0.999), o[1].clamp(-0.999, 0.999));
    let (fy, fx) = (oy.floor(), ox.floor());
    (fy as isize, fx as isize, oy - fy, ox - fx)
}

impl RowSource for PatchRows<'_> {
    fn n_rows(&self) -> usize {
        self.centres.len()
    }
    fn n_cols(&self) -> usize {
        let p = 2 * self.half + 1;
        self.channels.len() * p * p
    }
    fn read(&self, start: usize, out: &mut [f32]) -> Result<(), String> {
        let f = self.n_cols();
        let p = 2 * self.half + 1;
        out.par_chunks_mut(f).enumerate().for_each_init(|| vec![0.0f32; p * p], |tmp, (i, row)| self.fill(start + i, row, tmp));
        Ok(())
    }
    fn read_rows(&self, rows: &[usize], out: &mut [f32]) -> Result<(), String> {
        let f = self.n_cols();
        let p = 2 * self.half + 1;
        out.par_chunks_mut(f).zip(rows.par_iter()).for_each_init(|| vec![0.0f32; p * p], |tmp, (row, &i)| self.fill(i, row, tmp));
        Ok(())
    }
}

/// A fitted patch model: rebuild the image at any number of components without refitting.
#[derive(Clone, Debug)]
pub struct PatchModel {
    pub w: usize,
    pub h: usize,
    pub half: usize,
    pub n_channels: usize,
    /// Patch centres as (row, column): peaks first, then grid fill.
    pub centres: Vec<[u32; 2]>,
    pub n_peaks: usize,
    pub offsets: Option<Vec<[f32; 2]>>,
    /// Round patches (see [`PatchSettings::round`]).
    pub round: bool,
    /// Noise scale each channel was divided by (1 for a single channel).
    pub noise: Vec<f32>,
    pub decomposition: Decomposition,
    pub scores: Scores,
    /// Image-likeness of each component.
    pub structure: Vec<f32>,
    /// The automatic number of components.
    pub suggested: usize,
}

/// One patch of the first channel, in the image's brightness.
#[derive(Clone, Debug)]
pub struct ExamplePatch {
    /// Patch centre as (row, column).
    pub centre: [u32; 2],
    pub measured: Vec<f32>,
    /// The same patch rebuilt from the kept components.
    pub rebuilt: Vec<f32>,
}

/// One denoised image per channel.
#[derive(Clone, Debug)]
pub struct Rebuilt {
    pub images: Vec<Vec<f32>>,
    /// Pixels that received patch weight.
    pub covered: Vec<bool>,
}

impl Rebuilt {
    /// Put the original pixel back wherever no patch reached, as the Python app does. Those
    /// pixels otherwise come out at or near zero. `channels` are the images the model was fitted on.
    pub fn restore_uncovered(&mut self, channels: &[&[f32]]) {
        let covered = &self.covered;
        for (img, orig) in self.images.iter_mut().zip(channels) {
            img.par_iter_mut().zip(orig.par_iter()).zip(covered.par_iter()).for_each(|((o, v), c)| {
                if !*c {
                    *o = *v;
                }
            });
        }
    }
}

fn disk(p: usize, radius: usize) -> Vec<bool> {
    let c = (p / 2) as isize;
    let r2 = (radius * radius) as isize;
    (0..p as isize).flat_map(|y| (0..p as isize).map(move |x| (y - c) * (y - c) + (x - c) * (x - c) <= r2)).collect()
}

fn fill_centre(plane: &mut [f32], p: usize, radius: usize) {
    let inner = disk(p, radius);
    let outer = disk(p, radius + radius.max(2));
    let (mut sum, mut n) = (0.0f32, 0usize);
    for i in 0..plane.len() {
        if outer[i] && !inner[i] {
            sum += plane[i];
            n += 1;
        }
    }
    // A radius reaching the patch's corners leaves no ring to take the level from: then nothing
    // is changed, rather than the whole patch set to zero.
    if n == 0 {
        return;
    }
    let v = sum / n as f32;
    for i in 0..plane.len() {
        if inner[i] {
            plane[i] = v;
        }
    }
}

impl PatchModel {
    /// Component `k` (from 0) as a picture of the first channel, `2 * half + 1` pixels square,
    /// with any scaling of the patches undone so that it looks as it does in the image.
    pub fn component_picture(&self, k: usize) -> Vec<f32> {
        let p = 2 * self.half + 1;
        let v = &self.decomposition.component(k)[..p * p];
        match &self.decomposition.col_scale {
            Some(cs) => v.iter().zip(cs).map(|(a, s)| (*a as f64 * s) as f32).collect(),
            None => v.to_vec(),
        }
    }

    /// How much of component `k` (from 0) each patch has, one value per centre in the order of
    /// `centres`: the patch's coordinate on that component. Empty if `k` wasn't projected.
    pub fn component_weights(&self, k: usize) -> Vec<f32> {
        let s = &self.scores;
        if k >= s.k {
            return Vec::new();
        }
        (0..self.centres.len()).map(|i| s.data[i * s.k + k]).collect()
    }

    /// `count` patches spread evenly through the peaks (or all patches if there are no peaks),
    /// as measured and as rebuilt from the first `k` components. `channels` are the images the
    /// model was fitted on, in the same order.
    pub fn example_patches(&self, channels: &[&[f32]], k: usize, count: usize) -> Vec<ExamplePatch> {
        let pool = if self.n_peaks > 0 { self.n_peaks } else { self.centres.len() };
        let count = count.min(pool);
        if count == 0 || channels.len() != self.n_channels {
            return Vec::new();
        }
        let p = 2 * self.half + 1;
        let f = self.n_channels * p * p;
        let k = k.clamp(1, self.decomposition.singular_values.len().min(self.scores.k).max(1));
        let comps: Vec<usize> = (0..k).collect();
        let keep = self.round.then(|| disk(p, self.half));
        let src = PatchRows { channels, divide: &self.noise, w: self.w, h: self.h, half: self.half, centres: &self.centres, offsets: self.offsets.as_deref(), keep: keep.as_deref() };
        let (mut row, mut tmp, mut out) = (vec![0f32; f], vec![0f32; p * p], vec![0f32; f]);
        let scale = self.noise[0];
        (0..count)
            .map(|j| {
                let i = (2 * j + 1) * pool / (2 * count);
                src.fill(i, &mut row, &mut tmp);
                self.decomposition.reconstruct_row(&self.scores, i, &comps, &mut out);
                ExamplePatch {
                    centre: self.centres[i],
                    measured: row[..p * p].iter().map(|v| v * scale).collect(),
                    rebuilt: out[..p * p].iter().map(|v| v * scale).collect(),
                }
            })
            .collect()
    }

    /// Rebuild the channels from the first `k` components, leaving out `exclude` (counted from
    /// 1). `mask_centre > 0` flattens the central spike in the mean and the first component.
    pub fn rebuild(&self, k: usize, exclude: &[usize], mask_centre: usize, ctl: &Control) -> Result<Rebuilt, Error> {
        let p = 2 * self.half + 1;
        let c = self.n_channels;
        let f = c * p * p;
        let k = k.clamp(1, self.decomposition.singular_values.len().min(self.scores.k).max(1));
        let comps: Vec<usize> = (0..k).filter(|i| !exclude.contains(&(i + 1))).collect();
        let window = if self.round { make_round_window(p) } else { make_window(p) };

        let masked;
        let d: &Decomposition = if mask_centre > 0 {
            let mut m = self.decomposition.clone();
            let cs = m.col_scale.clone();
            let fix = |vec: &mut [f32]| {
                if let Some(cs) = &cs {
                    vec.iter_mut().zip(cs).for_each(|(v, &s)| *v = (*v as f64 * s) as f32);
                }
                vec.chunks_exact_mut(p * p).for_each(|pl| fill_centre(pl, p, mask_centre));
                if let Some(cs) = &cs {
                    vec.iter_mut().zip(cs).for_each(|(v, &s)| *v = if s > 0.0 { (*v as f64 / s) as f32 } else { 0.0 });
                }
            };
            if let Some(mean) = m.mean.as_mut() {
                fix(mean);
            }
            fix(&mut m.components[..f]);
            masked = m;
            &masked
        } else {
            &self.decomposition
        };

        let e = self.half + usize::from(self.offsets.is_some());
        let (ew, eh) = (self.w + 2 * e, self.h + 2 * e);
        let stride = c * ew; // accumulator rows hold all the channels side by side
        let mut acc = vec![0.0f32; stride * eh];
        let mut wsum = vec![0.0f32; ew * eh];

        // Patches are grouped in bands twice their height: bands of one colour cannot touch, so
        // they are pasted in parallel, one colour after the other.
        let band = p + 2;
        let n_groups = eh / (2 * band) + 2;
        let mut groups: [Vec<Vec<u32>>; 2] = [vec![Vec::new(); n_groups], vec![Vec::new(); n_groups]];
        let top_of = |i: usize| -> usize {
            let y = self.centres[i][0] as isize;
            let fy = self.offsets.as_ref().map_or(0, |o| split_offset(o[i]).0 + 1);
            (y + fy) as usize
        };
        for i in 0..self.centres.len() {
            let t = top_of(i);
            let colour = (t / band) % 2;
            let g = if colour == 0 { t / (2 * band) } else { (t - band) / (2 * band) };
            groups[colour][g].push(i as u32);
        }

        let total = self.centres.len().max(1) as f64;
        let done = std::sync::atomic::AtomicUsize::new(0);
        // Patches rebuilt per product (it built each patch component by component): 32 at a time,
        // about 6 MB a core at 223 px patches; 5 at a time kept it near 1 MB but was 30 % slower.
        let chunk_n: usize = 32;
        let kc = comps.len().max(1);
        // The kept components, one after another (f values each): an f x kc matrix by columns.
        let gathered: Vec<f32>;
        let vsel: &[f32] = if comps.iter().enumerate().all(|(q, &c)| q == c) {
            &d.components[..comps.len() * f]
        } else {
            gathered = comps.iter().flat_map(|&c| d.components[c * f..(c + 1) * f].iter().copied()).collect();
            &gathered
        };
        for colour in 0..2 {
            ctl.check()?;
            let skip = colour * band;
            let acc_part = &mut acc[(skip * stride).min(stride * eh)..];
            let wsum_part = &mut wsum[(skip * ew).min(ew * eh)..];
            acc_part
                .par_chunks_mut(2 * band * stride)
                .zip(wsum_part.par_chunks_mut(2 * band * ew))
                .zip(groups[colour].par_iter())
                .enumerate()
                .try_for_each_init(
                    || (vec![0.0f32; f * chunk_n], vec![0.0f32; kc * chunk_n]),
                    |(pbuf, sbuf), (g, ((a, ws), list))| {
                        for (n, chunk) in list.chunks(chunk_n).enumerate() {
                            if n & 1 == 0 {
                                ctl.check()?;
                            }
                            let cn = chunk.len();
                            // Scores of the chunk's patches on the kept components (kc x cn), then
                            // the patches (f x cn) = V (f x kc) x S in one product.
                            for (j, &i) in chunk.iter().enumerate() {
                                let sc = &self.scores.data[i as usize * self.scores.k..(i as usize + 1) * self.scores.k];
                                for (q, &c) in comps.iter().enumerate() {
                                    sbuf[j * kc + q] = sc[c];
                                }
                            }
                            crate::decomp::gemm_f32(f, cn, comps.len(), vsel, f, &sbuf[..kc * cn], kc, &mut pbuf[..f * cn], f);
                            for (j, &i) in chunk.iter().enumerate() {
                            let i = i as usize;
                            let buf = &mut pbuf[j * f..(j + 1) * f];
                            d.finish_row(i, buf);
                            let (y, x) = (self.centres[i][0] as isize, self.centres[i][1] as isize);
                            let y0 = (skip + g * 2 * band) as isize;
                            match &self.offsets {
                                None => {
                                    let (ty, tx) = ((y - y0) as usize, x as usize);
                                    paste(a, ws, buf, &window, &self.noise, ty, tx, p, c, stride, ew, 1.0);
                                }
                                Some(off) => {
                                    let (fy, fx, ry, rx) = split_offset(off[i]);
                                    let (ty, tx) = (y + fy + 1 - y0, x + fx + 1);
                                    for (dy, wy) in [(0isize, 1.0 - ry), (1, ry)] {
                                        for (dx, wx) in [(0isize, 1.0 - rx), (1, rx)] {
                                            let g = wy * wx;
                                            if g > 0.0 {
                                                paste(a, ws, buf, &window, &self.noise, (ty + dy) as usize, (tx + dx) as usize, p, c, stride, ew, g);
                                            }
                                        }
                                    }
                                }
                            }
                            }
                        }
                        let so_far = done.fetch_add(list.len(), std::sync::atomic::Ordering::Relaxed) + list.len();
                        ctl.report("rebuilding", so_far as f64 / total);
                        Ok::<(), Error>(())
                    },
                )?;
        }

        let (w, h) = (self.w, self.h);
        let mut images = Vec::with_capacity(c);
        for ch in 0..c {
            let mut img = vec![0.0f32; w * h];
            img.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                let a = &acc[(y + e) * stride + ch * ew + e..(y + e) * stride + ch * ew + e + w];
                let ws = &wsum[(y + e) * ew + e..(y + e) * ew + e + w];
                row.iter_mut().zip(a).zip(ws).for_each(|((o, &v), &s)| *o = v / s.max(1e-6));
            });
            images.push(img);
        }
        let mut covered = vec![false; w * h];
        covered.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let ws = &wsum[(y + e) * ew + e..(y + e) * ew + e + w];
            row.iter_mut().zip(ws).for_each(|(o, &s)| *o = s > 1e-6);
        });
        Ok(Rebuilt { images, covered })
    }
}

/// Add one patch (all channels) to the accumulators, weighted by the window and `g`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn paste(acc: &mut [f32], wsum: &mut [f32], patch: &[f32], window: &[f32], noise: &[f32], ty: usize, tx: usize, p: usize, c: usize, stride: usize, ew: usize, g: f32) {
    for i in 0..p {
        let win = &window[i * p..(i + 1) * p];
        let ws = &mut wsum[(ty + i) * ew + tx..(ty + i) * ew + tx + p];
        ws.iter_mut().zip(win).for_each(|(s, &q)| *s += g * q);
        for ch in 0..c {
            let line = &patch[ch * p * p + i * p..ch * p * p + (i + 1) * p];
            let start = (ty + i) * stride + ch * ew + tx;
            let n = noise[ch];
            let a = &mut acc[start..start + p];
            for ((o, &v), &q) in a.iter_mut().zip(line).zip(win) {
                *o += g * q * v * n;
            }
        }
    }
}

/// The result of a run.
#[derive(Clone, Debug)]
pub struct PatchResult {
    /// One denoised image per channel.
    pub images: Vec<Vec<f32>>,
    pub used_k: usize,
    pub settings: Resolved,
    /// The last fit, to rebuild at another number of components straight away.
    pub model: PatchModel,
}

/// Where the patches go in one pass.
struct Layout {
    centres: Vec<[u32; 2]>,
    n_peaks: usize,
    offsets: Option<Vec<[f32; 2]>>,
}

fn locate(peak_img: &[f32], w: usize, h: usize, r: &Resolved, ctl: &Control) -> Result<Layout, Error> {
    let sm = gaussian(peak_img, w, h, r.smooth_sigma, &ctl.part(0.0, 0.6))?;
    let thr = robust_threshold(&sm, r.threshold)?;
    let peaks = find_peaks(&sm, w, h, r.min_distance, thr, &ctl.part(0.6, 1.0))?;
    if peaks.len() < 8 {
        return Err(Error::Invalid(format!("Only {} peaks found", peaks.len())));
    }
    let centres = coverage_grid(&peaks, w, h, r.half);
    let offsets = r.subpixel.then(|| {
        let o = subpixel_offsets(&sm, w, h, &peaks, (r.min_distance / 3).max(2));
        let mut all = vec![[0.0f32; 2]; centres.len()];
        all[..o.len()].copy_from_slice(&o);
        all
    });
    Ok(Layout { n_peaks: peaks.len(), centres, offsets })
}

/// Fit the model on the patches of a layout, using every `fit_every`-th patch. `cache`: the first
/// pass's measurements from a fit on the same patches (the quick preview's), used again rather
/// than measured again.
#[allow(clippy::too_many_arguments)]
fn fit_model(channels: &[&[f32]], noise: &[f32], layout: &Layout, w: usize, h: usize, r: &Resolved, s: &PatchSettings, fit_every: usize, ctl: &Control, cache: &mut Option<decomp::ScanCache>) -> Result<PatchModel, Error> {
    let keep = s.round.then(|| disk(2 * r.half + 1, r.half));
    let src = PatchRows { channels, divide: noise, w, h, half: r.half, centres: &layout.centres, offsets: layout.offsets.as_deref(), keep: keep.as_deref() };
    let scaling = if r.poisson { Scaling::PoissonClipped } else { Scaling::None };
    let opts = Options {
        components: K_PROBE,
        centre: true,
        scaling,
        method: match s.exact {
            Setting::Auto => Method::Auto,
            Setting::Value(true) => Method::Exact,
            Setting::Value(false) => Method::Randomized,
        },
        memory_limit: s.memory_limit,
        fit_every,
        ..Options::default()
    };
    let mut d = decomp::decompose_reusing(&src, &opts, &ctl.part(0.0, 0.8), cache)?;
    let k = d.n_components;
    let scores = d.project(&src, k, s.memory_limit, &ctl.part(0.8, 1.0))?;
    let p = 2 * r.half + 1;
    let structure = component_structure(&d, p, channels.len());
    let suggested = suggest_k(&structure);
    Ok(PatchModel {
        w,
        h,
        half: r.half,
        n_channels: channels.len(),
        centres: layout.centres.clone(),
        n_peaks: layout.n_peaks,
        offsets: layout.offsets.clone(),
        round: s.round,
        noise: noise.to_vec(),
        decomposition: d,
        scores,
        structure,
        suggested,
    })
}

/// Denoise one image or several registered channels.
///
/// `emit` receives each intermediate result (one image per channel): a quick result from a
/// subset of patches on large images, then the result of each pass. After a cancel, the last
/// emitted result is the one to keep. `scale_nm` is nm per pixel, or 0 if unknown.
pub fn run(
    channels: &[&[f32]],
    w: usize,
    h: usize,
    scale_nm: f64,
    s: &PatchSettings,
    ctl: &Control,
    emit: &mut dyn FnMut(Vec<Vec<f32>>),
) -> Result<PatchResult, Error> {
    run_marked(channels, w, h, scale_nm, s, ctl, &mut |images, _| emit(images))
}

/// As [`run`], also telling `emit` whether this is the final result. Quick results and the
/// results of earlier passes are not: they are for showing while the work goes on.
pub fn run_marked(
    channels: &[&[f32]],
    w: usize,
    h: usize,
    scale_nm: f64,
    s: &PatchSettings,
    ctl: &Control,
    emit: &mut dyn FnMut(Vec<Vec<f32>>, bool),
) -> Result<PatchResult, Error> {
    run_marked_on(channels, None, w, h, scale_nm, s, ctl, emit)
}

/// As [`run_marked`], with the first pass finding its peaks on `peaks` (the same size as the
/// channels) instead of on the peak channel: a smoothed or already denoised copy, say. The
/// patches are always cut from `channels`.
#[allow(clippy::too_many_arguments)]
pub fn run_marked_on(
    channels: &[&[f32]],
    peaks: Option<&[f32]>,
    w: usize,
    h: usize,
    scale_nm: f64,
    s: &PatchSettings,
    ctl: &Control,
    emit: &mut dyn FnMut(Vec<Vec<f32>>, bool),
) -> Result<PatchResult, Error> {
    if peaks.is_some_and(|p| p.len() != w * h) {
        return Err(Error::Invalid("the image to find peaks on is not the size of the image".into()));
    }
    let r = resolve(channels, w, h, scale_nm, s)?;
    if s.half.is_auto() && (2 * r.half + 1) > w.min(h) {
        return Err(Error::Invalid("the image is smaller than one patch".into()));
    }
    let noise: Vec<f32> = if channels.len() > 1 {
        let mut v = Vec::with_capacity(channels.len());
        for c in channels {
            v.push(channel_noise(c, w, h, ctl)?);
        }
        v
    } else {
        vec![1.0]
    };
    let mut peak_img: Vec<f32> = peaks.unwrap_or(channels[r.peak_channel]).to_vec();
    let mut last = None;
    for pass in 0..r.passes {
        let (a, b) = (pass as f64 / r.passes as f64, (pass + 1) as f64 / r.passes as f64);
        let pc = ctl.part(a, b);
        let layout = locate(&peak_img, w, h, &r, &pc.part(0.0, 0.1))?;
        let n = layout.centres.len();
        let mut cache = None;
        // Quick result from a subset of the patches.
        let mut prog = pc.part(0.1, 1.0);
        if s.preview && n > PREVIEW_ABOVE {
            let quick = fit_model(channels, &noise, &layout, w, h, &r, s, n.div_ceil(PREVIEW_FIT), &pc.part(0.1, 0.3), &mut cache)?;
            let k = s.components.or_auto(|| non_zero(quick.suggested, quick.decomposition.n_components));
            let mut img = quick.rebuild(k, &s.exclude, s.mask_centre, &pc.part(0.3, 0.4))?;
            img.restore_uncovered(channels);
            emit(img.images, false);
            prog = pc.part(0.4, 1.0);
        }
        let model = fit_model(channels, &noise, &layout, w, h, &r, s, 1, &prog.part(0.0, 0.8), &mut cache)?;
        let k = s.components.or_auto(|| non_zero(model.suggested, model.decomposition.n_components));
        let mut built = model.rebuild(k, &s.exclude, s.mask_centre, &prog.part(0.8, 1.0))?;
        built.restore_uncovered(channels);
        peak_img.copy_from_slice(&built.images[r.peak_channel]);
        emit(built.images.clone(), pass + 1 == r.passes);
        last = Some((built.images, k, model));
    }
    let (images, used_k, model) = last.expect("at least one pass");
    ctl.report("done", 1.0);
    Ok(PatchResult { images, used_k, settings: r, model })
}

/// Denoise in one pass with patches around the `peaks` given, as (row, column), instead of
/// searching for them: the caller has already found them, and shown them to the user. Patches
/// are cut from `channels`, with a grid filling any area the peaks leave uncovered. The peak
/// settings in `s` are not used. With `s.subpixel` on, each peak's patch is aligned to the
/// intensity centroid of `peak_img` around it, over `centroid_r` pixels (the Python app uses a
/// third of the peak distance, at least 2).
#[allow(clippy::too_many_arguments)]
pub fn run_with_peaks(
    channels: &[&[f32]],
    peaks: &[[u32; 2]],
    peak_img: &[f32],
    centroid_r: usize,
    w: usize,
    h: usize,
    scale_nm: f64,
    s: &PatchSettings,
    ctl: &Control,
    emit: &mut dyn FnMut(Vec<Vec<f32>>, bool),
) -> Result<PatchResult, Error> {
    let fixed = PatchSettings { min_distance: Setting::Value(1), smooth_sigma: Setting::Value(0.0), passes: Setting::Value(1), ..s.clone() };
    if peak_img.len() != w * h {
        return Err(Error::Invalid("the image the peaks were found on is not the size of the image".into()));
    }
    let r = resolve(channels, w, h, scale_nm, &fixed)?;
    if (2 * r.half + 1) > w.min(h) {
        return Err(Error::Invalid("the image is smaller than one patch".into()));
    }
    if peaks.len() < 8 {
        return Err(Error::Invalid(format!("only {} peaks: at least 8 are needed", peaks.len())));
    }
    if peaks.iter().any(|p| p[0] as usize >= h || p[1] as usize >= w) {
        return Err(Error::Invalid("a peak lies outside the image".into()));
    }
    let noise: Vec<f32> = if channels.len() > 1 {
        let mut v = Vec::with_capacity(channels.len());
        for c in channels {
            v.push(channel_noise(c, w, h, ctl)?);
        }
        v
    } else {
        vec![1.0]
    };
    let centres = coverage_grid(peaks, w, h, r.half);
    let offsets = r.subpixel.then(|| {
        let o = subpixel_offsets(peak_img, w, h, peaks, centroid_r.max(2));
        let mut all = vec![[0.0f32; 2]; centres.len()];
        all[..o.len()].copy_from_slice(&o);
        all
    });
    let layout = Layout { centres, n_peaks: peaks.len(), offsets };
    let n = layout.centres.len();
    let mut cache = None;
    let mut prog = ctl.part(0.0, 1.0);
    if s.preview && n > PREVIEW_ABOVE {
        let quick = fit_model(channels, &noise, &layout, w, h, &r, s, n.div_ceil(PREVIEW_FIT), &ctl.part(0.0, 0.2), &mut cache)?;
        let k = s.components.or_auto(|| non_zero(quick.suggested, quick.decomposition.n_components));
        let mut img = quick.rebuild(k, &s.exclude, s.mask_centre, &ctl.part(0.2, 0.3))?;
        img.restore_uncovered(channels);
        emit(img.images, false);
        prog = ctl.part(0.3, 1.0);
    }
    let model = fit_model(channels, &noise, &layout, w, h, &r, s, 1, &prog.part(0.0, 0.8), &mut cache)?;
    let k = s.components.or_auto(|| non_zero(model.suggested, model.decomposition.n_components));
    let mut built = model.rebuild(k, &s.exclude, s.mask_centre, &prog.part(0.8, 1.0))?;
    built.restore_uncovered(channels);
    emit(built.images.clone(), true);
    ctl.report("done", 1.0);
    Ok(PatchResult { images: built.images, used_k: k, settings: r, model })
}

/// The Python app falls back to 36 components when the automatic cut-off finds nothing.
fn non_zero(k: usize, n: usize) -> usize {
    if k > 0 { k } else { n.min(36) }
}
