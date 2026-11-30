//! Patch-PCA as a layer. It runs through the engine's slow-layer route: in the background, with
//! progress and Stop, publishing each result as soon as there is one.
//!
//! It finds the atom columns on its input, and cuts the patches from the level of the stack
//! chosen in **Patches from**: the original image unless told otherwise. So a blur below it
//! smooths only the peak search, and a second Patch-PCA on top finds its peaks on the first one's
//! result while still cutting from the original, as the Python app's second pass did. Each has its
//! own settings.
//!
//! The peak search is its own quick step (`crate::columns`), separate from the slow fit: it runs
//! again whenever a peak setting or the input changes, so the peaks can be watched while the
//! settings are tuned (the Peaks view), and the fit uses exactly the peaks shown. The FFT
//! spacing, the flattened image and the candidates for each distance are kept for the last
//! input, so moving the threshold only filters.
//!
//! Every number is a value or Auto. Changing only the number of components rebuilds the image
//! from the last fit, without fitting again.

use std::sync::{Arc, Mutex, Weak};

use fsb_pca::patch::{self, PatchModel, PatchSettings, Resolved};
use fsb_pca::{Control, Error, Setting};

use super::tool_data::{ComponentMaps, Marks, Tile, TileGroup, ToolData};
use super::{Cx, Filter, FilterError, ImageInfo, Kind, LayerView, Link, Offer, OpensOn, ParamDef, Params, Plane, Quality, SlowReport, Stop, Unit, Value, ViewKind};
use crate::columns::{self, Candidates, Spacing};

/// Which setting is which.
const PATCH: usize = 0;
const DISTANCE: usize = 1;
const THRESHOLD: usize = 2;
const COMPONENTS: usize = 3;
const CHANNELS: usize = 4;
const SOURCE: usize = 5;
const LEAVE_OUT: usize = 6;
const CENTRE: usize = 7;
const SCALING: usize = 8;
const SUBPIXEL: usize = 9;
const SHAPE: usize = 10;
/// Hidden: the finest spacing of a lattice fitted by an FFT peak mask (Bragg) in the same stack,
/// in pixels, which the window keeps up to date. Auto Peak distance then comes from it rather
/// than from this layer's own look at the FFT (Nick, 28 Nov: the lattice sets the default).
pub const LATTICE_HINT: usize = 11;

/// The index of the setting holding the number of components.
pub const COMPONENTS_PARAM: usize = COMPONENTS;
/// The index of the setting listing the components left out (numbers from 1).
pub const LEAVE_OUT_PARAM: usize = LEAVE_OUT;

/// The components left out, counted from 1.
pub fn left_out(v: &Params) -> Vec<usize> {
    v.get(LEAVE_OUT).map_or(Vec::new(), Value::numbers)
}

/// Component images and example patches shown in the window.
const SHOWN_COMPONENTS: usize = 24;
const SHOWN_PATCHES: usize = 6;
/// Components with a map.
const MAPPED: usize = 24;
/// The automatic peak threshold (see `crate::columns`).
pub const AUTO_THRESHOLD: f64 = 0.25;
/// Candidate lists kept, one per peak distance tried.
const KEPT_DISTANCES: usize = 6;

const VIEWS: &[LayerView] = &[
    LayerView { name: "Peaks", kind: ViewKind::Marks, follows: &[DISTANCE, THRESHOLD] },
    LayerView { name: "Components", kind: ViewKind::Tiles, follows: &[] },
    LayerView { name: "Component maps", kind: ViewKind::Maps, follows: &[] },
];

/// A fit kept, to rebuild at another number of components.
struct Fit {
    /// What the peaks were found on: the layer's input. Not kept alive by the fit.
    input: Weak<Vec<f32>>,
    /// What the patches were cut from.
    patches: Plane,
    others: Vec<Plane>,
    key: [u64; 9],
    model: Arc<PatchModel>,
    resolved: Resolved,
}

/// What the peak search has worked out for the last input.
struct PeakCache {
    input: Weak<Vec<f32>>,
    spacing: Option<Spacing>,
    /// The input with its background taken off.
    flat: Arc<Vec<f32>>,
    /// Candidates for each distance tried, the latest last.
    candidates: Vec<(usize, Arc<Candidates>)>,
}

/// The peaks for some settings, and how they were found.
pub struct Located {
    /// As (row, column), brightest first.
    pub peaks: Vec<[u32; 2]>,
    pub distance: usize,
    pub threshold: f64,
    pub spacing: Option<Spacing>,
    pub distance_auto: bool,
}

impl Located {
    /// The peaks in numbers, for over the image.
    pub fn text(&self) -> String {
        let spacing = match (&self.spacing, self.distance_auto) {
            (Some(s), true) => match s.nm_per_px {
                Some(nm) => format!(" · FFT spacing {:.3} nm", s.px * nm),
                None => format!(" · FFT spacing {:.1} px", s.px),
            },
            _ => String::new(),
        };
        format!("{} peaks · {} px · threshold {:.2}{spacing}", self.peaks.len(), self.distance, self.threshold)
    }
}

/// Fits and peak searches kept, the latest last. The registry holds one filter object that every
/// Patch-PCA layer, video run and save shares: with one of each kept, two passes, or a save
/// beside the window, threw each other's away and fitted again from scratch.
const KEPT_FITS: usize = 3;

#[derive(Default)]
pub struct PatchPca {
    fit: Mutex<Vec<Fit>>,
    peaks: Mutex<Vec<PeakCache>>,
}

/// Keep `item` as the latest of at most `KEPT_FITS`, in place of any that `same` matches.
fn keep_latest<T>(list: &mut Vec<T>, item: T, same: impl Fn(&T) -> bool) {
    list.retain(|x| !same(x));
    list.push(item);
    if list.len() > KEPT_FITS {
        list.remove(0);
    }
}

impl PatchPca {
    /// The peaks these settings find on `input`, using what was kept from the last search on it.
    pub fn locate(&self, input: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<Located, FilterError> {
        let msg = |e: String| if stop.stale() { FilterError::Cancelled } else { FilterError::Msg(e) };
        let key = Arc::downgrade(&input.data);
        let kept = {
            let g = self.peaks.lock().unwrap();
            g.iter().find(|c| c.input.ptr_eq(&key)).map(|c| (c.spacing.clone(), c.flat.clone(), c.candidates.clone()))
        };
        let (spacing, flat, mut candidates) = match kept {
            Some(k) => k,
            None => {
                let info = ImageInfo { w: input.w, h: input.h, ..info.clone() };
                // An image the FFT can't take (too small) simply has no measured spacing.
                let spacing = columns::fft_spacing(&input.data, &info, stop).ok().flatten();
                if stop.stale() {
                    return Err(FilterError::Cancelled);
                }
                let across = spacing.as_ref().map_or(columns::FALLBACK_DISTANCE as f64 / columns::DISTANCE_SHARE, |s| s.px);
                let flat = Arc::new(columns::flatten(&input.data, input.w, input.h, across, stop).map_err(msg)?);
                let mut g = self.peaks.lock().unwrap();
                // Searches on images no longer held go first.
                g.retain(|c| c.input.strong_count() > 0);
                keep_latest(&mut g, PeakCache { input: key.clone(), spacing: spacing.clone(), flat: flat.clone(), candidates: Vec::new() }, |c| c.input.ptr_eq(&key));
                (spacing, flat, Vec::new())
            }
        };
        let n = v[DISTANCE].num();
        let distance_auto = n.is_nan();
        let lattice = v.get(LATTICE_HINT).map(|x| x.num()).filter(|d| d.is_finite() && *d > 0.0);
        let distance = match (distance_auto, lattice) {
            (false, _) => (n.round() as usize).max(1),
            (true, Some(d)) => columns::auto_distance(d),
            (true, None) => spacing.as_ref().map_or(columns::FALLBACK_DISTANCE, |s| s.distance()),
        };
        let t = v[THRESHOLD].num();
        let threshold = if t.is_nan() { AUTO_THRESHOLD } else { t.clamp(0.0, 1.0) };
        let found = match candidates.iter().find(|c| c.0 == distance) {
            Some(c) => c.1.clone(),
            None => {
                let c = Arc::new(Candidates::find(&flat, input.w, input.h, distance, stop).map_err(msg)?);
                candidates.push((distance, c.clone()));
                if candidates.len() > KEPT_DISTANCES {
                    candidates.remove(0);
                }
                if let Some(cache) = self.peaks.lock().unwrap().iter_mut().find(|c| c.input.ptr_eq(&key)) {
                    cache.candidates = candidates;
                }
                c
            }
        };
        Ok(Located { peaks: found.above(threshold), distance, threshold, spacing, distance_auto })
    }
}

fn auto(label: &'static str, min: f64, max: f64, log: bool, int: bool, unit: Unit) -> ParamDef {
    ParamDef { label, kind: Kind::Auto { min, max, log, int, unit }, default: Value::Num(f64::NAN), show_if: None }
}

fn setting<T>(v: &Value, f: impl Fn(f64) -> T) -> Setting<T> {
    let x = v.num();
    if x.is_nan() { Setting::Auto } else { Setting::Value(f(x)) }
}

/// Half the patch width in pixels for a Patch size in the image's length unit (pixels if it has
/// no calibration): the nearest odd number of pixels, halves rounding up.
fn half_px(size: f64, info: &ImageInfo) -> usize {
    (((size / info.px_len() - 1.0) / 2.0).round().max(1.0)) as usize
}

/// The patch width in pixels these settings give, Auto included.
fn side_px(v: &Params, info: &ImageInfo) -> usize {
    match v[PATCH].num() {
        x if x.is_nan() => 2 * patch::auto_half(PatchSettings::default().template_nm, info.nm_per_px().unwrap_or(0.0)) + 1,
        x => 2 * half_px(x, info) + 1,
    }
}

/// Where the patches come from: the level chosen, if it is the size of the layer's input.
fn patches_from<'a>(chosen: Option<&'a Plane>, input: &'a Plane) -> &'a Plane {
    chosen.filter(|p| (p.w, p.h) == (input.w, input.h)).unwrap_or(input)
}

fn settings(v: &Params, info: &ImageInfo) -> PatchSettings {
    PatchSettings {
        // The control shows the patch's full width as a length; the library takes half of it in
        // pixels.
        half: setting(&v[PATCH], |x| half_px(x, info)),
        // The peaks are found here (`PatchPca::locate`) and handed to the library.
        min_distance: Setting::Value(1),
        threshold: Setting::Value(0.0),
        // Smoothing for the peak search is a layer of its own below this one.
        smooth_sigma: Setting::Value(0.0),
        components: setting(&v[COMPONENTS], |x| (x.round() as usize).max(1)),
        exclude: left_out(v),
        poisson: match v.get(SCALING).map_or(0, |c| c.choice()) {
            1 => Setting::Value(true),
            2 => Setting::Value(false),
            _ => Setting::Auto,
        },
        subpixel: Setting::Value(v.get(SUBPIXEL).is_some_and(|c| c.choice() == 1)),
        mask_centre: v.get(CENTRE).map_or(0, |c| c.num().max(0.0).round() as usize),
        round: round(v),
        memory_limit: crate::system_ram().map_or(4 << 30, |r| (r / 2) as usize).min(16 << 30),
        ..PatchSettings::default()
    }
}

/// Settings that need a new fit (everything except the number of components).
/// Round patches chosen.
fn round(v: &Params) -> bool {
    v.get(SHAPE).is_some_and(|c| c.choice() == 1)
}

fn fit_key(v: &Params) -> [u64; 9] {
    let choice = |i: usize| v.get(i).map_or(0, |c| c.choice()) as u64;
    // A lattice's spacing counts only through the Auto peak distance it gives (`locate`): with the
    // distance set by hand, or a spacing giving the same distance, a Bragg edit is no new fit.
    let hint = match v[DISTANCE].num().is_nan() {
        true => v.get(LATTICE_HINT).map(|x| x.num()).filter(|d| d.is_finite() && *d > 0.0).map_or(0, |d| columns::auto_distance(d) as u64 + 1),
        false => 0,
    };
    [v[PATCH].num().to_bits(), v[DISTANCE].num().to_bits(), v[THRESHOLD].num().to_bits(), choice(CHANNELS), choice(SOURCE), choice(SCALING), choice(SUBPIXEL), choice(SHAPE), hint]
}

/// How many components these settings keep with this fit.
fn kept(components: Setting<usize>, model: &PatchModel) -> usize {
    match components {
        Setting::Value(k) => k.min(model.decomposition.n_components),
        Setting::Auto if model.suggested > 0 => model.suggested,
        Setting::Auto => model.decomposition.n_components.min(36),
    }
}

/// The component images and example patches of a fit.
fn tiles(model: &PatchModel, channels: &[&[f32]], k: usize, out: &[usize]) -> Vec<TileGroup> {
    let p = 2 * model.half + 1;
    let share = model.decomposition.explained_ratio();
    let components = (0..model.decomposition.n_components.min(SHOWN_COMPONENTS))
        .map(|c| Tile {
            label: format!("{}  ·  {:.2} %", c + 1, share.get(c).copied().unwrap_or(0.0) * 100.0),
            w: p,
            h: p,
            data: model.component_picture(c),
            range: None,
            keep: Some(c + 1),
            left_out: out.contains(&(c + 1)),
            rgba: None,
        })
        .collect();
    let examples = model.example_patches(channels, k, SHOWN_PATCHES);
    let pair: Vec<[f32; 2]> = examples
        .iter()
        .map(|e| {
            // Set by the rebuilt patch: a few noisy pixels would otherwise flatten it to one grey.
            let (lo, hi) = e.rebuilt.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            let margin = 0.15 * (hi - lo);
            [lo - margin, if hi > lo { hi + margin } else { super::engine::flat_top(lo) }]
        })
        .collect();
    let row = |name: &str, pick: fn(&fsb_pca::patch::ExamplePatch) -> &Vec<f32>| -> Vec<Tile> {
        examples.iter().zip(&pair).map(|(e, r)| Tile { label: name.to_string(), w: p, h: p, data: pick(e).clone(), range: Some(*r), keep: None, left_out: false, rgba: None }).collect()
    };
    let mut patches = row("Measured", |e| &e.measured);
    patches.extend(row(&format!("Rebuilt, {k}"), |e| &e.rebuilt));
    let auto = if model.suggested > 0 { format!(" · auto {}", model.suggested) } else { String::new() };
    vec![
        TileGroup {
            title: format!("Components · {k} kept{auto}"),
            columns: 6,
            tiles: components,
        },
        TileGroup {
            title: "Example patches".into(),
            columns: examples.len().max(1),
            tiles: patches,
        },
    ]
}

/// Patches of `side` pixels cut around `count` peaks spread through the list, on one grey
/// scale, so that the patch size can be judged before running: the Python app's template-size
/// step. Edges are mirrored, as the run does.
fn sample_patches(img: &Plane, peaks: &[[u32; 2]], side: usize, count: usize, round: bool) -> TileGroup {
    let n = count.min(peaks.len());
    let half = (side / 2) as isize;
    // A round patch keeps the disc inside the square; the corners are shown at the darkest grey.
    let kept = |dy: isize, dx: isize| !round || dy * dy + dx * dx <= half * half;
    let cut = |c: [u32; 2]| -> Vec<f32> {
        let mut out = Vec::with_capacity(side * side);
        for dy in -half..=half {
            let y = super::dsp::reflect(c[0] as isize + dy, img.h);
            for dx in -half..=half {
                let x = super::dsp::reflect(c[1] as isize + dx, img.w);
                out.push(if kept(dy, dx) { img.data[y * img.w + x] } else { f32::NAN });
            }
        }
        out
    };
    let mut picked: Vec<Vec<f32>> = (0..n).map(|j| cut(peaks[(2 * j + 1) * peaks.len() / (2 * n.max(1))])).collect();
    let (lo, hi) = picked.iter().flatten().filter(|v| !v.is_nan()).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let range = if hi > lo { [lo, hi] } else { [lo, super::engine::flat_top(lo)] };
    picked.iter_mut().flatten().filter(|v| v.is_nan()).for_each(|v| *v = lo);
    TileGroup {
        title: format!("{side} × {side} px"),
        columns: 6,
        tiles: picked.into_iter().map(|data| Tile { label: String::new(), w: side, h: side, data, range: Some(range), keep: None, left_out: false, rgba: None }).collect(),
    }
}

/// How much of each of the first components each patch has.
fn maps(model: &PatchModel) -> ComponentMaps {
    let n = model.decomposition.n_components.min(model.scores.k).min(MAPPED);
    ComponentMaps {
        id: crate::ResultId::fresh(),
        centres: Arc::new(model.centres.iter().map(|c| [c[1] as f32 + 0.5, c[0] as f32 + 0.5]).collect()),
        n_peaks: model.n_peaks,
        weights: (0..n).map(|c| model.component_weights(c)).collect(),
        patch: 2 * model.half + 1,
        // About a third of the typical distance between peaks.
        dot: (0.3 * ((model.w * model.h) as f64 / model.n_peaks.max(1) as f64).sqrt()) as f32,
        share: model.decomposition.explained_ratio().into_iter().take(n).collect(),
    }
}

/// How closely two components must match, as the cosine of the angle between their patterns, for
/// one left out of an earlier fit to stay out of a new one.
const SAME_COMPONENT: f64 = 0.9;

/// The components of `new` matching those numbered `out` (from 1) in `old`: each by the cosine of
/// the angle between their patterns, best first, each new one used once. One with no match at
/// `SAME_COMPONENT` is dropped, as is everything when the patches differ in size.
fn matched_left_out(old: &PatchModel, new: &PatchModel, out: &[usize]) -> Vec<usize> {
    let (a, b) = (&old.decomposition, &new.decomposition);
    if a.n_cols != b.n_cols {
        return Vec::new();
    }
    let cos = |p: &[f32], q: &[f32]| {
        let (mut d, mut np, mut nq) = (0f64, 0f64, 0f64);
        for (x, y) in p.iter().zip(q) {
            d += *x as f64 * *y as f64;
            np += (*x as f64).powi(2);
            nq += (*y as f64).powi(2);
        }
        (d / (np * nq).sqrt().max(f64::MIN_POSITIVE)).abs()
    };
    let mut pairs: Vec<(f64, usize, usize)> = out
        .iter()
        .filter(|n| **n >= 1 && **n <= a.n_components)
        .flat_map(|&n| (0..b.n_components).map(move |j| (n, j)))
        .map(|(n, j)| (cos(a.component(n - 1), b.component(j)), n, j + 1))
        .filter(|p| p.0 >= SAME_COMPONENT)
        .collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let (mut taken_old, mut got) = (Vec::new(), Vec::new());
    for (_, n, j) in pairs {
        if !taken_old.contains(&n) && !got.contains(&j) {
            taken_old.push(n);
            got.push(j);
        }
    }
    got.sort();
    got
}

fn report(cx: &Cx, model: &PatchModel, r: &Resolved, at: &Located, k: usize, channels: usize, left_out: Option<Vec<usize>>) {
    let scree = model.decomposition.explained_ratio();
    let text = format!(
        "{} peaks, {} × {} px patches, {k} component{}{}",
        model.n_peaks,
        2 * r.half + 1,
        2 * r.half + 1,
        if k == 1 { "" } else { "s" },
        if channels > 1 { format!(", {channels} channels together") } else { String::new() }
    );
    cx.set_slow_report(SlowReport {
        values: vec![(PATCH, (2 * r.half + 1) as f64 * cx.info.px_len()), (DISTANCE, at.distance as f64), (THRESHOLD, at.threshold), (COMPONENTS, k as f64)],
        scree: scree.into_iter().take(60).collect(),
        used: k,
        suggested: model.suggested,
        peaks: Arc::new(model.centres[..model.n_peaks].to_vec()),
        text,
        left_out,
    });
}

impl Filter for PatchPca {
    /// Patch size goes in the bar under the image with the rest (Nick, 28 Nov).
    fn main_settings(&self) -> &'static [usize] {
        &[COMPONENTS]
    }
    /// Patch size in pixels, under its slider.
    fn in_pixels(&self, i: usize, value: f64, info: &ImageInfo) -> Option<usize> {
        (i == PATCH && info.calibrated() && value.is_finite()).then(|| 2 * half_px(value, info) + 1)
    }
    fn details_tab(&self) -> Option<&'static str> {
        Some("Components")
    }
    fn before_level(&self, v: &Params) -> Option<usize> {
        Some(v[SOURCE].choice())
    }
    fn views(&self) -> &'static [LayerView] {
        VIEWS
    }
    fn repeat(&self) -> Option<&'static str> {
        Some("Add a second pass")
    }
    fn live_tool_data(&self) -> bool {
        true
    }
    /// The peaks for the current settings, found at once, and the components of the last fit if
    /// it is of this image with these settings. Never fits again.
    fn tool_data(&self, input: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let at = self.locate(input, v, info, stop)?;
        let radius = (at.distance as f32 * 0.35).max(1.5);
        let side = side_px(v, info);
        let marks = Marks { id: crate::ResultId::fresh(), points: Arc::new(at.peaks.iter().map(|p| [p[1] as f32 + 0.5, p[0] as f32 + 0.5]).collect()), radius, square: Some(side as f32), round: round(v), text: at.text() };
        let key = fit_key(v);
        let found = {
            let g = self.fit.lock().unwrap();
            g.iter().rev().find(|f| f.key == key && f.input.ptr_eq(&Arc::downgrade(&input.data))).map(|f| (f.model.clone(), f.patches.clone(), f.others.clone()))
        };
        let values = vec![(PATCH, side as f64 * info.px_len()), (DISTANCE, at.distance as f64), (THRESHOLD, at.threshold)];
        let Some((model, first, others)) = found else {
            let tiles = if at.peaks.is_empty() || side > input.w.min(input.h) { Vec::new() } else { vec![sample_patches(input, &at.peaks, side, 12, round(v))] };
            return Ok(ToolData { marks: Some(marks), tiles, values, ..Default::default() });
        };
        let mut refs: Vec<&[f32]> = vec![first.data.as_slice()];
        refs.extend(others.iter().map(|p| p.data.as_slice()));
        let k = kept(settings(v, info).components, &model);
        Ok(ToolData { tiles: tiles(&model, &refs, k, &left_out(v)), marks: Some(marks), maps: Some(maps(&model)), values, ..Default::default() })
    }
    fn id(&self) -> &'static str {
        "patch_pca"
    }
    fn opens_on(&self) -> OpensOn {
        OpensOn::Beside
    }
    /// A lattice in the stack (Bragg, switched on) sets the automatic peak distance.
    fn links(&self) -> &'static [Link] {
        &[Link { setting: LATTICE_HINT, takes: Offer::Spacing }]
    }
    /// A new fit renumbers its components, and with them the list left out.
    fn renumbers(&self) -> Option<usize> {
        Some(LEAVE_OUT)
    }
    fn name(&self) -> &'static str {
        "Patch-PCA"
    }
    fn group(&self) -> &'static str {
        "Denoise"
    }
    fn slow(&self) -> bool {
        true
    }
    fn params(&self, info: &ImageInfo) -> Vec<ParamDef> {
        let side = info.w.min(info.h).max(16) as f64;
        let mut channels = ParamDef {
            label: "Channels",
            kind: Kind::Choice(&["This channel", "All together"]),
            default: Value::Choice(0),
            show_if: None,
        };
        if info.channels.len() < 2 {
            // Offered only when the file has several channels.
            channels.show_if = Some((CHANNELS, &[]));
        }
        vec![
            auto("Patch size", 7.0 * info.px_len(), side.min(301.0) * info.px_len(), true, !info.calibrated(), Unit::Length),
            auto("Peak distance", 2.0, 80.0, true, true, Unit::Px),
            auto("Peak threshold", 0.0, 1.0, false, false, Unit::None),
            auto("Components", 1.0, 80.0, true, true, Unit::None),
            channels,
            ParamDef {
                label: "Patches from",
                kind: Kind::Level,
                default: Value::Choice(0),
                show_if: None,
            },
            ParamDef {
                label: "Left out",
                kind: Kind::Points,
                default: Value::Weights(vec![]),
                show_if: None,
            },
            ParamDef {
                label: "Centre spike fix",
                kind: Kind::Num { min: 0.0, max: 12.0, log: false, int: true, unit: Unit::Px },
                default: Value::Num(0.0),
                show_if: None,
            },
            ParamDef {
                label: "Noise scaling",
                kind: Kind::Choice(&["Auto", "Poisson", "None"]),
                default: Value::Choice(0),
                show_if: None,
            },
            ParamDef {
                label: "Sub-pixel alignment",
                kind: Kind::Choice(&["Off", "On"]),
                default: Value::Choice(0),
                show_if: None,
            },
            ParamDef {
                label: "Patch shape",
                kind: Kind::Choice(&["Square", "Round"]),
                default: Value::Choice(0),
                show_if: None,
            },
            ParamDef {
                label: "Lattice spacing",
                kind: Kind::Auto { min: 0.0, max: 1e6, log: false, int: false, unit: Unit::Px },
                default: Value::Num(f64::NAN),
                // Never shown: set by the window from a Bragg lattice.
                show_if: Some((CHANNELS, &[])),
            },
        ]
    }
    fn second_input(&self, v: &Params) -> Option<usize> {
        Some(v[SOURCE].choice())
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let manual = [PATCH, DISTANCE, THRESHOLD, COMPONENTS].iter().filter(|i| !v[**i].num().is_nan()).count();
        let what = if manual == 0 { "automatic".to_string() } else { format!("{manual} setting{} fixed", if manual == 1 { "" } else { "s" }) };
        let out = left_out(v);
        let what = if out.is_empty() { what } else { format!("{what}, {} left out", out.len()) };
        if v[CHANNELS].choice() == 1 { format!("{what}, all channels") } else { what }
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    /// A slow layer doesn't run here: see [`Filter::iterate`].
    fn apply(&self, p: &Plane, _: &Params, _: &Cx) -> Result<Vec<f32>, FilterError> {
        Ok(p.data.to_vec())
    }
    fn iterate(&self, input: &Plane, v: &Params, cx: &Cx, emit: &mut dyn FnMut(Vec<f32>)) -> Result<(), FilterError> {
        self.iterate_marked(input, v, cx, &mut |d, q| {
            if q == Quality::Complete {
                emit(d);
            }
        })
    }
    fn iterate_marked(&self, input: &Plane, v: &Params, cx: &Cx, emit: &mut dyn FnMut(Vec<f32>, Quality)) -> Result<(), FilterError> {
        let stop = || cx.stop.stale();
        // Its stage in words as well as how far: the words were thrown away.
        let progress = |stage: &'static str, f: f64| {
            cx.report(f);
            cx.say(stage.to_string());
        };
        let ctl = Control::new(&stop, &progress);
        let fail = |e: Error| match e {
            Error::Cancelled => FilterError::Cancelled,
            other => FilterError::Msg(other.to_string()),
        };
        // This channel first: it positions the patches, and its result is the one shown.
        let mut others = Vec::new();
        if v[CHANNELS].choice() == 1 {
            for k in (0..cx.info.channels.len()).filter(|k| *k != cx.info.channel) {
                let p = cx.channels.get(k).map_err(FilterError::Msg)?;
                if (p.w, p.h) != (input.w, input.h) {
                    let name = cx.info.channels.get(k).map_or("A channel", |s| s.as_str());
                    return Err(FilterError::Msg(format!("{name} is {} × {} px, this image is {} × {}", p.w, p.h, input.w, input.h)));
                }
                others.push(p);
            }
        }
        let s = settings(v, cx.info);
        let key = fit_key(v);
        // The patches come from the chosen level, the peaks from this layer's input. A level below a
        // crop, bin or rotate is another size: the layer's own input stands in for it (it stopped
        // the layer with an error, and Patches from starts at the original).
        let patches = patches_from(cx.second, input).clone();
        let cached = {
            let g = self.fit.lock().unwrap();
            g.iter()
                .rev()
                .find(|f| {
                    f.key == key
                        && f.input.ptr_eq(&Arc::downgrade(&input.data))
                        && Arc::ptr_eq(&f.patches.data, &patches.data)
                        && f.others.len() == others.len()
                        && f.others.iter().zip(&others).all(|(a, b)| Arc::ptr_eq(&a.data, &b.data))
                })
                .map(|f| (f.model.clone(), f.resolved.clone()))
        };
        let mut refs: Vec<&[f32]> = vec![patches.data.as_slice()];
        refs.extend(others.iter().map(|p| p.data.as_slice()));
        let at = self.locate(input, v, cx.info, cx.stop)?;
        if let Some((model, resolved)) = cached {
            let k = kept(s.components, &model);
            let mut built = model.rebuild(k, &s.exclude, s.mask_centre, &ctl).map_err(fail)?;
            built.restore_uncovered(&refs);
            report(cx, &model, &resolved, &at, k, others.len() + 1, None);
            emit(built.images.swap_remove(0), Quality::Complete);
            return Ok(());
        }
        // A new fit's components are numbered afresh: what was left out of the last one stays out
        // only where a new component matches it (Nick, 28 Nov), so the run leaves out nothing
        // until the match is known.
        // The fit it renumbers from: the last one on this input, else the last one.
        let earlier = {
            let g = self.fit.lock().unwrap();
            g.iter().rev().find(|f| f.input.ptr_eq(&Arc::downgrade(&input.data))).or(g.last()).map(|f| f.model.clone()).filter(|_| !s.exclude.is_empty())
        };
        let mut s = s;
        let asked = std::mem::take(&mut s.exclude);
        if earlier.is_none() {
            s.exclude = asked.clone();
        }
        let scale = cx.info.nm_per_px().unwrap_or(0.0);
        let remap = earlier.is_some();
        let r = patch::run_with_peaks(&refs, &at.peaks, &input.data, (at.distance / 3).max(2), input.w, input.h, scale, &s, &ctl, &mut |mut c, last| {
            emit(c.swap_remove(0), if last && !remap { Quality::Complete } else { Quality::Interim })
        })
        .map_err(fail)?;
        let left = earlier.map(|old| matched_left_out(&old, &r.model, &asked));
        if let Some(out) = &left {
            let mut built = r.model.rebuild(r.used_k, out, s.mask_centre, &ctl).map_err(fail)?;
            built.restore_uncovered(&refs);
            emit(built.images.swap_remove(0), Quality::Complete);
        }
        report(cx, &r.model, &r.settings, &at, r.used_k, refs.len(), left);
        let fit = Fit { input: Arc::downgrade(&input.data), patches, others, key, model: Arc::new(r.model), resolved: r.settings };
        let mut g = self.fit.lock().unwrap();
        g.retain(|f| f.input.strong_count() > 0);
        let same = Arc::downgrade(&input.data);
        keep_latest(&mut g, fit, |f| f.key == key && f.input.ptr_eq(&same));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{NoChannels, Stop};
    use std::sync::atomic::AtomicU32;

    /// A square lattice of soft atoms with some noise.
    fn lattice(n: usize) -> Plane {
        let mut seed = 12345u32;
        let data = (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as f32, (i / n) as f32);
                let wave = (x * std::f32::consts::TAU / 12.0).cos() * (y * std::f32::consts::TAU / 12.0).cos();
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                100.0 + 60.0 * wave.max(0.0).powi(3) + 4.0 * ((seed >> 16) as f32 / 65536.0 - 0.5)
            })
            .collect();
        Plane::new(n, n, data)
    }

    fn fitted(f: &PatchPca, p: &Plane, v: &Params, info: &ImageInfo) {
        let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
        let cx = Cx { info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
        f.iterate_marked(p, v, &cx, &mut |_, _| {}).unwrap();
    }

    /// The slow report of one run.
    fn reported(f: &PatchPca, p: &Plane, v: &Params, info: &ImageInfo) -> SlowReport {
        let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
        let cx = Cx { info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
        f.iterate_marked(p, v, &cx, &mut |_, _| {}).unwrap();
        slow.lock().unwrap().clone()
    }

    #[test]
    fn a_left_out_component_stays_out_of_a_new_fit_only_if_one_matches_it() {
        let f = PatchPca::default();
        let p = lattice(160);
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        v[PATCH] = Value::Num(11.0);
        v[COMPONENTS] = Value::Num(4.0);
        v[LEAVE_OUT] = Value::Weights(vec![1.0]);
        // The first fit has nothing to match against: the list as given, nothing reported back.
        assert_eq!(reported(&f, &p, &v, &info).left_out, None);
        // Another peak threshold: a new fit of the same lattice. Its first component is the same
        // pattern, so it stays out.
        v[THRESHOLD] = Value::Num(0.3);
        assert_eq!(reported(&f, &p, &v, &info).left_out, Some(vec![1]));
        // The same settings again: the fit is reused, nothing renumbered.
        assert_eq!(reported(&f, &p, &v, &info).left_out, None);
        // Another patch size: no pattern can match, so the list is cleared.
        v[PATCH] = Value::Num(13.0);
        assert_eq!(reported(&f, &p, &v, &info).left_out, Some(vec![]));
    }

    #[test]
    fn window_shows_components_and_patches_of_the_last_fit() {
        let f = PatchPca::default();
        let p = lattice(160);
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        v[PATCH] = Value::Num(11.0);
        v[COMPONENTS] = Value::Num(3.0);

        // Nothing fitted yet: it says so, shows patches at the chosen size, and doesn't fit by
        // itself.
        let d = f.tool_data(&p, &v, &info, &Stop::never()).unwrap();
        assert!(d.marks.is_some());
        assert_eq!(d.tiles.len(), 1);
        assert!(d.tiles[0].tiles.iter().all(|t| (t.w, t.h, t.data.len(), t.keep) == (11, 11, 121, None)));
        assert!(f.fit.lock().unwrap().is_empty());

        fitted(&f, &p, &v, &info);
        let d = f.tool_data(&p, &v, &info, &Stop::never()).unwrap();
        assert!(d.note.is_none());
        let (comps, examples) = (&d.tiles[0], &d.tiles[1]);
        assert!(!comps.tiles.is_empty() && comps.tiles.len() <= SHOWN_COMPONENTS);
        for (i, t) in comps.tiles.iter().enumerate() {
            assert_eq!((t.w, t.h, t.data.len(), t.keep), (11, 11, 121, Some(i + 1)));
            assert!(t.range.is_none(), "a component has a sign");
        }
        // One row measured, one rebuilt, each pair on one grey scale.
        let n = examples.columns;
        assert_eq!(examples.tiles.len(), 2 * n);
        assert!(n > 0 && n <= SHOWN_PATCHES);
        for j in 0..n {
            assert_eq!(examples.tiles[j].range, examples.tiles[n + j].range);
            assert_ne!(examples.tiles[j].data, examples.tiles[n + j].data);
        }

        // Another number of components changes the rebuilt patches and not the components.
        let mut more = v.clone();
        more[COMPONENTS] = Value::Num(1.0);
        let e = f.tool_data(&p, &more, &info, &Stop::never()).unwrap();
        assert_eq!(e.tiles[0].tiles[0].data, comps.tiles[0].data);
        assert_ne!(e.tiles[1].tiles[n].data, examples.tiles[n].data);

        // The fit doesn't apply to another image or other fit settings: only the sample patches.
        let other = lattice(160);
        assert!(f.tool_data(&other, &v, &info, &Stop::never()).unwrap().maps.is_none());
        let mut changed = v.clone();
        changed[PATCH] = Value::Num(13.0);
        let d = f.tool_data(&p, &changed, &info, &Stop::never()).unwrap();
        assert!(d.maps.is_none() && d.tiles.len() == 1 && d.tiles[0].tiles[0].w == 13);
    }

    #[test]
    fn patches_come_from_the_chosen_level_and_peaks_from_the_input() {
        use crate::layers::video::process_plane;
        use crate::layers::{Layer, NoChannels, Registry};
        let p = lattice(160);
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let reg = Registry::builtin();
        let blur = Layer::new(reg.get("gaussian").unwrap(), &info);
        let mut pca = Layer::new(reg.get("patch_pca").unwrap(), &info);
        pca.params[PATCH] = Value::Num(11.0);
        pca.params[COMPONENTS] = Value::Num(3.0);
        let run = |pca: &Layer| process_plane(p.clone(), &info, &[blur.clone(), pca.clone()], &NoChannels, &Stop::never(), true, true).unwrap().0;
        // By default the patches come from the original: the blur only guides the peak search.
        assert_eq!(pca.params[SOURCE], Value::Choice(0));
        let from_original = run(&pca);
        // From the blur's result instead: the same as Patch-PCA on the blurred image alone.
        let mut from_blur = pca.clone();
        from_blur.params[SOURCE] = Value::Choice(1);
        let blurred = run(&from_blur);
        let only_blurred = process_plane(p.clone(), &info, &[blur.clone()], &NoChannels, &Stop::never(), true, true).unwrap().0;
        let alone = PatchPca::default();
        let mut direct = None;
        let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
        alone.iterate(&Plane::new(160, 160, only_blurred.to_vec()), &from_blur.params, &cx, &mut |d| direct = Some(d)).unwrap();
        assert_eq!(*blurred, direct.unwrap());
        // Cut from the original, the result keeps detail the blur took out.
        assert_ne!(from_original, blurred);
        let rough = |d: &[f32]| d.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f32>();
        assert!(rough(&from_original) > rough(&blurred));
    }

    #[test]
    fn leaving_a_component_out_and_the_centre_fix_change_the_result_without_a_new_fit() {
        let f = PatchPca::default();
        let p = lattice(160);
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        v[PATCH] = Value::Num(11.0);
        v[COMPONENTS] = Value::Num(4.0);
        let run = |v: &Params| {
            let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
            let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
            let mut out = None;
            f.iterate(&p, v, &cx, &mut |d| out = Some(d)).unwrap();
            out.unwrap()
        };
        let all = run(&v);
        let model = f.fit.lock().unwrap().last().unwrap().model.clone();
        let mut without = v.clone();
        without[LEAVE_OUT] = Value::Weights(vec![2.0]);
        let less = run(&without);
        assert_ne!(all, less);
        // The same fit was used: no new model.
        assert!(Arc::ptr_eq(&model, &f.fit.lock().unwrap().last().unwrap().model));
        let mut fixed = v.clone();
        fixed[CENTRE] = Value::Num(2.0);
        assert_ne!(all, run(&fixed));
        assert!(f.summary(&without, &info).contains("1 left out"));
        // A fix wider than the patch has no ring to take its level from, and changes nothing
        // rather than wiping the mean out.
        let mut small = v.clone();
        small[PATCH] = Value::Num(7.0);
        let base = run(&small);
        small[CENTRE] = Value::Num(12.0);
        let wide = run(&small);
        let mean = |d: &[f32]| d.iter().map(|x| *x as f64).sum::<f64>() / d.len() as f64;
        assert!((mean(&wide) - mean(&base)).abs() < 1.0, "{} against {}", mean(&wide), mean(&base));
    }

    #[test]
    fn the_patch_size_is_a_length_on_a_calibrated_image() {
        let info = ImageInfo { w: 512, h: 512, scale: Some(0.01), unit: "nm".into(), ..Default::default() };
        let mut v: Params = PatchPca::default().params(&info).into_iter().map(|d| d.default).collect();
        v[PATCH] = Value::Num(1.0);
        // 100 pixels across: the nearest odd width, halves rounding up, is 101.
        assert_eq!(side_px(&v, &info), 101);
        assert_eq!(settings(&v, &info).half, Setting::Value(50));
        assert_eq!(PatchPca::default().in_pixels(PATCH, 1.0, &info), Some(101));
        // Auto: 1 nm would be over 64 px, so 0.8 nm, 81 px.
        v[PATCH] = Value::Num(f64::NAN);
        assert_eq!(side_px(&v, &info), 81);
        // Without a calibration it is in pixels, as before.
        let plain = ImageInfo { w: 512, h: 512, ..Default::default() };
        v[PATCH] = Value::Num(11.0);
        assert_eq!(side_px(&v, &plain), 11);
    }

    #[test]
    fn settings_sit_at_their_numbers_and_the_fit_options_refit() {
        let f = PatchPca::default();
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let defs = f.params(&info);
        let at = |i: usize| defs[i].label;
        assert_eq!([at(PATCH), at(DISTANCE), at(THRESHOLD), at(COMPONENTS), at(CHANNELS), at(SOURCE)], ["Patch size", "Peak distance", "Peak threshold", "Components", "Channels", "Patches from"]);
        assert_eq!([at(LEAVE_OUT), at(CENTRE), at(SCALING), at(SUBPIXEL), at(SHAPE)], ["Left out", "Centre spike fix", "Noise scaling", "Sub-pixel alignment", "Patch shape"]);
        let p = lattice(160);
        let mut v: Params = defs.into_iter().map(|d| d.default).collect();
        v[PATCH] = Value::Num(11.0);
        v[COMPONENTS] = Value::Num(4.0);
        let run = |v: &Params| {
            let (stop, progress, note, slow) = (Stop::never(), AtomicU32::new(0), Mutex::new(None), Mutex::new(SlowReport::default()));
            let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: Some(&slow), second: None };
            let mut out = None;
            f.iterate(&p, v, &cx, &mut |d| out = Some(d)).unwrap();
            out.unwrap()
        };
        let plain = run(&v);
        for (i, c) in [(SCALING, 2), (SUBPIXEL, 1), (SHAPE, 1)] {
            let mut w = v.clone();
            w[i] = Value::Choice(c);
            assert_ne!(fit_key(&w), fit_key(&v), "a new fit");
            assert_ne!(run(&w), plain, "setting {i}");
        }
    }

    #[test]
    fn several_fits_are_kept_so_two_passes_don_t_throw_each_other_s_away() {
        let mut list = Vec::new();
        for i in 0..5 {
            keep_latest(&mut list, i, |x| *x == i);
        }
        assert_eq!(list, [2, 3, 4]);
        // The same one again replaces itself and becomes the latest.
        keep_latest(&mut list, 3, |x| *x == 3);
        assert_eq!(list, [2, 4, 3]);
    }

    #[test]
    fn a_patches_level_of_another_size_gives_way_to_the_layer_s_input() {
        let input = Plane::new(8, 8, vec![1.0; 64]);
        let same = Plane::new(8, 8, vec![2.0; 64]);
        let before_a_crop = Plane::new(16, 16, vec![3.0; 256]);
        assert_eq!(patches_from(Some(&same), &input).data[0], 2.0);
        assert_eq!(patches_from(Some(&before_a_crop), &input).data[0], 1.0);
        assert_eq!(patches_from(None, &input).data[0], 1.0);
    }

    #[test]
    fn a_lattice_spacing_is_a_new_fit_only_when_it_changes_the_auto_peak_distance() {
        let f = PatchPca::default();
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        let with = |v: &Params, d: f64| {
            let mut w = v.clone();
            w[LATTICE_HINT] = Value::Num(d);
            fit_key(&w)
        };
        // Auto peak distance: a spacing that changes the distance is a new fit, one that doesn't isn't.
        let (a, b) = (8.0, 30.0);
        assert_ne!(columns::auto_distance(a), columns::auto_distance(b));
        assert_ne!(with(&v, a), with(&v, b));
        assert_eq!(with(&v, a), with(&v, a + 1e-6));
        // Peak distance set by hand: the spacing plays no part.
        v[DISTANCE] = Value::Num(6.0);
        assert_eq!(with(&v, a), with(&v, b));
    }

    #[test]
    fn rebuilt_example_patches_follow_the_measured_ones() {
        let f = PatchPca::default();
        let p = lattice(160);
        let info = ImageInfo { w: 160, h: 160, ..Default::default() };
        let mut v: Params = f.params(&info).into_iter().map(|d| d.default).collect();
        v[PATCH] = Value::Num(11.0);
        v[COMPONENTS] = Value::Num(4.0);
        fitted(&f, &p, &v, &info);
        let model = f.fit.lock().unwrap().last().unwrap().model.clone();
        // A patch that runs off the edge is filled by reflection, and is left out.
        let inside = |c: [u32; 2]| (5..155).contains(&c[0]) && (5..155).contains(&c[1]);
        let examples: Vec<_> = model.example_patches(&[p.data.as_slice()], 4, 8).into_iter().filter(|e| inside(e.centre)).collect();
        assert!(examples.len() >= 4);
        for e in examples {
            let rms = (e.measured.iter().zip(&e.rebuilt).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / e.measured.len() as f32).sqrt();
            // The noise is uniform over 4 counts, so its standard deviation is about 1.15.
            assert!(rms < 3.0, "rebuilt patch is {rms} from the measured one");
        }
    }
}

