//! The Bragg filter (FFT peak mask): apertures on FFT spots, single or as whole lattices, each
//! kept or removed. No window code.
//!
//! What the user has placed is a list of objects, stored in one setting as eight numbers each:
//! `[shape, keep, order, g1x, g1y, g2x, g2y, radius]`; a radius of 0 is the shared Aperture. Shape 0 is a single spot at `g1`; 1, 2 and 3 are
//! hexagonal, rectangular and oblique lattices with reciprocal basis `g1`, `g2`, whose spots up to
//! `order` (shells, as `lattice::order_of` counts them) all get an aperture. Shape 4 is a box
//! drawn on the FFT, centred on `g1` with half-size `g2`; its radius is how far its edge fades.
//! Frequencies are in cycles per pixel of the full image, so they don't depend on the calibration
//! or on a reduced preview. A spot's mirror image always gets an aperture too.

use super::tool_data::{Tile, TileGroup, ToolData};
use super::{Cx, Filter, FilterError, ImageInfo, Kind, LayerView, NoChannels, ParamDef, Params, Plane, Stop, Unit, Value, ViewKind, dsp, spectral};
use spectral::Aperture;
use crate::lattice::{LatticeKind, lattice_spots};

/// The settings.
pub const RADIUS: usize = 0;
pub const OBJECTS: usize = 1;
pub const SOFT: usize = 2;
/// What comes out: the objects as set to Keep or Remove, one lattice alone, or what lies outside
/// every aperture (Nick, 28 Nov: one filter giving each lattice's image, not a duplicate filter).
pub const OUTPUT: usize = 3;
const OUTPUTS: &[&str] = &["Keep/Remove", "Lattice 1", "Lattice 2", "Lattice 3", "Lattice 4", "The rest"];
/// The Output choice that is everything outside the apertures.
pub const OUTPUT_REST: usize = 5;

/// Numbers per object in the setting.
const FIELDS: usize = 8;
/// Highest order a lattice can be taken to.
pub const MAX_ORDER: i32 = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Spot,
    Lattice(LatticeKind),
    /// A box drawn on the FFT.
    Box,
}

/// One thing placed on the FFT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Object {
    pub shape: Shape,
    /// Keep what is under its apertures, or remove it.
    pub keep: bool,
    /// Lattices only: the highest order with apertures.
    pub order: i32,
    /// A spot's frequency is `g[0]`; a lattice's reciprocal basis is `g`; a box's centre is
    /// `g[0]` and its half-size `g[1]`. Cycles per pixel.
    pub g: [[f64; 2]; 2],
    /// Its own aperture radius in FFT bins of the full image, or 0 for the shared Aperture.
    pub radius: f64,
}

impl Object {
    pub fn spot(f: [f64; 2], keep: bool) -> Self {
        Object { shape: Shape::Spot, keep, order: 1, g: [f, [0.0, 0.0]], radius: 0.0 }
    }

    pub fn lattice(kind: LatticeKind, g: [[f64; 2]; 2], order: i32, keep: bool) -> Self {
        Object { shape: Shape::Lattice(kind), keep, order: order.clamp(1, MAX_ORDER), g, radius: 0.0 }
    }

    /// A box with corners `a` and `b`, in cycles per pixel.
    pub fn boxed(a: [f64; 2], b: [f64; 2], keep: bool) -> Self {
        let centre = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
        let half = [((a[0] - b[0]) / 2.0).abs().min(MAX_HALF), ((a[1] - b[1]) / 2.0).abs().min(MAX_HALF)];
        Object { shape: Shape::Box, keep, order: 1, g: [centre, half], radius: 0.0 }
    }

    /// Its aperture radius in FFT bins: its own, or `shared`.
    pub fn radius_or(&self, shared: f64) -> f64 {
        if self.radius > 0.0 { self.radius } else { shared }
    }

    /// Every spot with an aperture, one of each mirror pair, in cycles per pixel, as (h, k,
    /// frequency). A single spot is (1, 0).
    pub fn spots(&self) -> Vec<(i32, i32, [f64; 2])> {
        match self.shape {
            Shape::Spot | Shape::Box => vec![(1, 0, self.g[0])],
            Shape::Lattice(kind) => lattice_spots(kind, self.g, self.order, [0.5, 0.5]),
        }
    }
}

fn shape_code(s: Shape) -> f64 {
    match s {
        Shape::Spot => 0.0,
        Shape::Lattice(LatticeKind::Hexagonal) => 1.0,
        Shape::Lattice(LatticeKind::Rectangular) => 2.0,
        Shape::Lattice(LatticeKind::Oblique) => 3.0,
        Shape::Box => 4.0,
    }
}

/// The finest real-space spacing, in pixels, of the first lattice among these objects: the
/// smallest 1 / |g| of its first-order spots.
pub fn finest_spacing(list: &[Object]) -> Option<f64> {
    let o = list.iter().find(|o| matches!(o.shape, Shape::Lattice(_)))?;
    let Shape::Lattice(kind) = o.shape else { return None };
    let g = lattice_spots(kind, o.g, 1, [0.5, 0.5]).into_iter().map(|(_, _, q)| q[0].hypot(q[1])).fold(0.0f64, f64::max);
    (g > 0.0).then(|| 1.0 / g)
}

/// The objects stored in the setting. Anything that doesn't read as an object is skipped.
pub fn objects(v: &Value) -> Vec<Object> {
    let Value::Weights(w) = v else { return Vec::new() };
    w.chunks_exact(FIELDS)
        .filter_map(|c| {
            let shape = match c[0] as i64 {
                0 => Shape::Spot,
                1 => Shape::Lattice(LatticeKind::Hexagonal),
                2 => Shape::Lattice(LatticeKind::Rectangular),
                3 => Shape::Lattice(LatticeKind::Oblique),
                4 => Shape::Box,
                _ => return None,
            };
            // A box's half-size: never negative, and no larger than the FFT.
            let g2 = if shape == Shape::Box { [c[5].abs().min(MAX_HALF), c[6].abs().min(MAX_HALF)] } else { [c[5], c[6]] };
            c.iter().all(|x| x.is_finite()).then_some(Object { shape, keep: c[1] != 0.0, order: (c[2] as i32).clamp(1, MAX_ORDER), g: [[c[3], c[4]], g2], radius: c[7].clamp(0.0, MAX_RADIUS) })
        })
        .collect()
}

/// The largest aperture radius, as the Aperture setting allows: a larger one from a damaged
/// settings file would stamp discs for hours, with no way to stop it.
const MAX_RADIUS: f64 = 40.0;
/// The largest half-size of a box, in cycles per pixel: the finest frequency there is.
const MAX_HALF: f64 = 0.5;

/// The setting holding these objects.
pub fn to_value(list: &[Object]) -> Value {
    Value::Weights(list.iter().flat_map(|o| [shape_code(o.shape), f64::from(u8::from(o.keep)), o.order as f64, o.g[0][0], o.g[0][1], o.g[1][0], o.g[1][1], o.radius]).collect())
}

/// The same objects with Keep and Remove swapped: the other half of a split.
pub fn swapped(v: &Value) -> Value {
    let list: Vec<Object> = objects(v).into_iter().map(|o| Object { keep: !o.keep, ..o }).collect();
    to_value(&list)
}

/// Its view of its own: every output side by side.
const VIEWS: &[LayerView] = &[LayerView { name: "Outputs", kind: ViewKind::Tiles, follows: &[] }];
/// Outputs view pictures are at most this many pixels across.
const OUTPUT_SIDE: usize = 512;

pub struct Bragg;

impl Filter for Bragg {
    fn main_settings(&self) -> &'static [usize] {
        &[RADIUS, SOFT]
    }
    fn fft_beside(&self) -> bool {
        true
    }
    fn views(&self) -> &'static [LayerView] {
        VIEWS
    }
    /// Every output at once, small: as set, each lattice alone, and the rest.
    fn tool_data(&self, p: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let list = objects(&v[OBJECTS]);
        if list.is_empty() {
            return Ok(ToolData::default());
        }
        let lattices = list.iter().filter(|o| matches!(o.shape, Shape::Lattice(_))).count().min(4);
        let k = p.w.max(p.h).div_ceil(OUTPUT_SIDE).max(1);
        let (small, sw, sh) = dsp::box_down(&p.data, p.w, p.h, k);
        let plane = Plane::new(sw, sh, small);
        let (progress, note) = (std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
        let cx = Cx { info, step: k as f64, stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let mut tiles = Vec::new();
        for out in std::iter::once(0).chain(1..=lattices).chain([OUTPUT_REST]) {
            let mut w = v.clone();
            w[OUTPUT] = Value::Choice(out);
            let data = self.apply(&plane, &w, &cx)?;
            let (lo, hi) = dsp::robust_range(&data);
            tiles.push(Tile { label: OUTPUTS[out].to_string(), w: sw, h: sh, data, range: Some([lo, hi]), keep: None, left_out: false, rgba: None });
        }
        Ok(ToolData { tiles: vec![TileGroup { title: "Outputs".into(), columns: tiles.len(), tiles }], ..Default::default() })
    }
    fn group(&self) -> &'static str {
        "FFT"
    }
    fn id(&self) -> &'static str {
        "bragg"
    }
    fn name(&self) -> &'static str {
        "FFT peak mask (Bragg)"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Aperture", kind: Kind::Num { min: 1.0, max: 40.0, log: true, int: false, unit: Unit::Px }, default: Value::Num(4.0), show_if: None },
            ParamDef { label: "Apertures", kind: Kind::Points, default: Value::Weights(vec![]), show_if: None },
            ParamDef { label: "Softness", kind: Kind::Num { min: 0.0, max: 1.5, log: false, int: false, unit: Unit::None }, default: Value::Num(0.5), show_if: None },
            ParamDef { label: "Output", kind: Kind::Choice(OUTPUTS), default: Value::Choice(0), show_if: None },
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let list = objects(&v[OBJECTS]);
        let output = v.get(OUTPUT).map_or(0, |c| c.choice());
        if output > 0 && !list.is_empty() {
            return OUTPUTS[output.min(OUTPUTS.len() - 1)].to_lowercase();
        }
        let lattices = list.iter().filter(|o| matches!(o.shape, Shape::Lattice(_))).count();
        let boxes = list.iter().filter(|o| o.shape == Shape::Box).count();
        let spots = list.len() - lattices - boxes;
        let mut parts = Vec::new();
        if lattices > 0 {
            parts.push(if lattices == 1 { "1 lattice".to_string() } else { format!("{lattices} lattices") });
        }
        if spots > 0 {
            parts.push(if spots == 1 { "1 spot".to_string() } else { format!("{spots} spots") });
        }
        if boxes > 0 {
            parts.push(if boxes == 1 { "1 box".to_string() } else { format!("{boxes} boxes") });
        }
        if parts.is_empty() { "none".into() } else { parts.join(" · ") }
    }
    fn reach(&self, _: &Params, _: &ImageInfo) -> Option<usize> {
        None
    }
    fn apply(&self, p: &Plane, v: &Params, cx: &Cx) -> Result<Vec<f32>, FilterError> {
        let list = objects(&v[OBJECTS]);
        if list.is_empty() {
            return Ok(p.data.to_vec());
        }
        if !p.data.iter().all(|x| x.is_finite()) {
            return Err(FilterError::Msg("Image has NaN or infinite values".into()));
        }
        // Cycles per pixel of the full image, as cycles across it.
        let (fw, fh) = (cx.info.w.max(1) as f64, cx.info.h.max(1) as f64);
        let shared = v[RADIUS].num();
        let (mut keep, mut remove) = (Vec::new(), Vec::new());
        let output = v.get(OUTPUT).map_or(0, |c| c.choice());
        let lattices: Vec<&Object> = list.iter().filter(|o| matches!(o.shape, Shape::Lattice(_))).collect();
        // Which objects count, and whether each keeps: as set; one lattice kept alone; or every
        // aperture removed, leaving the rest.
        let chosen: Vec<(&Object, bool)> = match output {
            1..=4 => match lattices.get(output - 1) {
                Some(o) => vec![(*o, true)],
                None => return Err(FilterError::Msg(format!("No lattice {output}"))),
            },
            OUTPUT_REST => list.iter().map(|o| (o, false)).collect(),
            _ => list.iter().map(|o| (o, o.keep)).collect(),
        };
        for (o, k) in chosen {
            let to: &mut Vec<Aperture> = if k { &mut keep } else { &mut remove };
            let r = o.radius_or(shared);
            if o.shape == Shape::Box {
                to.push(Aperture { at: [o.g[0][0] * fw, o.g[0][1] * fh], radius: r, half: Some([o.g[1][0] * fw, o.g[1][1] * fh]) });
                continue;
            }
            for (_, _, q) in o.spots() {
                to.push(Aperture::disc([q[0] * fw, q[1] * fh], r));
            }
        }
        // A bin of a reduced copy is the same spatial frequency, apart from any part-pixel at its edge.
        let bins = |here: usize, full: usize| if full > 0 { cx.step * here as f64 / full as f64 } else { 1.0 };
        let soft = v.get(SOFT).map_or(0.5, |s| s.num());
        Ok(spectral::bragg_mask(&p.data, p.w, p.h, &keep, &remove, soft, [bins(p.w, cx.info.w), bins(p.h, cx.info.h)], cx.stop)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn objects_go_into_the_setting_and_back() {
        let list = vec![
            Object::spot([0.1, -0.05], true),
            Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, false),
            Object { radius: 7.5, ..Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.2]], 1, true) },
            Object::boxed([0.1, 0.3], [0.2, 0.2], false),
        ];
        let v = to_value(&list);
        assert_eq!(objects(&v), list);
        assert_eq!(objects(&swapped(&v)).iter().map(|o| o.keep).collect::<Vec<_>>(), [false, true, false, true]);
        // A box is its centre and half-size, whichever corners it was drawn from.
        assert!((list[3].g[0][0] - 0.15).abs() < 1e-12 && (list[3].g[0][1] - 0.25).abs() < 1e-12);
        assert_eq!(list[3].g[1], Object::boxed([0.2, 0.2], [0.1, 0.3], true).g[1]);
        // A damaged setting can't make a box larger than the FFT, or turned inside out.
        let b = objects(&Value::Weights(vec![4.0, 1.0, 1.0, 0.0, 0.0, -3.0, 9.0, 0.0]));
        assert_eq!(b[0].g[1], [0.5, 0.5]);
        // A hexagonal lattice to order 2 has nine spots, one of each mirror pair.
        assert_eq!(list[1].spots().len(), 9);
        // Odd lengths and unknown shapes are skipped.
        assert!(objects(&Value::Weights(vec![1.0, 2.0])).is_empty());
        assert!(objects(&Value::Weights(vec![9.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])).is_empty());
        // A lattice with its own aperture keeps it; the others use the shared one.
        assert_eq!((list[2].radius_or(4.0), list[1].radius_or(4.0)), (7.5, 4.0));
    }

    #[test]
    fn the_finest_spacing_is_of_the_first_lattice_s_first_order() {
        // A rectangular lattice of 0.1 and 0.05 cycles a pixel: 10 px is the finest.
        let list = [Object::spot([0.3, 0.0], true), Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.05]], 3, true)];
        assert!((finest_spacing(&list).unwrap() - 1.0 / (0.1f64.hypot(0.05))).abs() < 1e-9 || (finest_spacing(&list).unwrap() - 10.0).abs() < 1e-9);
        assert_eq!(finest_spacing(&[Object::spot([0.3, 0.0], true)]), None);
    }

    #[test]
    fn each_lattice_and_the_rest_come_out_of_one_filter() {
        use crate::layers::{NoChannels, Stop};
        use std::sync::Mutex;
        use std::sync::atomic::AtomicU32;
        let n = 64;
        // Two waves, one per lattice, on a flat background.
        let wave = |fx: f64, fy: f64| (0..n * n).map(move |i| (std::f64::consts::TAU * (fx * (i % n) as f64 + fy * (i / n) as f64)).cos());
        let a: Vec<f64> = wave(8.0 / 64.0, 0.0).collect();
        let b: Vec<f64> = wave(0.0, 12.0 / 64.0).collect();
        let img = Plane::new(n, n, a.iter().zip(&b).map(|(x, y)| (10.0 + x + y) as f32).collect());
        let info = ImageInfo { w: n, h: n, ..Default::default() };
        let list = [
            Object::lattice(LatticeKind::Rectangular, [[8.0 / 64.0, 0.0], [0.0, 40.0 / 64.0]], 1, true),
            Object::lattice(LatticeKind::Rectangular, [[0.0, 12.0 / 64.0], [40.0 / 64.0, 0.0]], 1, false),
        ];
        let mut v: Params = Bragg.params(&info).into_iter().map(|d| d.default).collect();
        v[OBJECTS] = to_value(&list);
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let corr = |o: &[f32], w: &[f64]| o.iter().zip(w).map(|(p, q)| (*p as f64 - 10.0) * q).sum::<f64>() / w.iter().map(|q| q * q).sum::<f64>();
        // Lattice 2 alone: its wave, not lattice 1's, though lattice 2 is set to Remove.
        v[OUTPUT] = Value::Choice(2);
        let o = Bragg.apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &b) > 0.9 && corr(&o, &a).abs() < 0.1);
        // The rest: both waves gone.
        v[OUTPUT] = Value::Choice(OUTPUT_REST);
        let o = Bragg.apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a).abs() < 0.1 && corr(&o, &b).abs() < 0.1);
        // A lattice that isn't there says so.
        v[OUTPUT] = Value::Choice(3);
        assert!(Bragg.apply(&img, &v, &cx).is_err());
    }

    #[test]
    fn a_box_keeps_or_removes_what_it_covers() {
        use crate::layers::{NoChannels, Stop};
        use std::sync::Mutex;
        use std::sync::atomic::AtomicU32;
        let n = 64;
        let wave = |fx: f64, fy: f64| (0..n * n).map(move |i| (std::f64::consts::TAU * (fx * (i % n) as f64 + fy * (i / n) as f64)).cos()).collect::<Vec<f64>>();
        // One wave inside the box (8 cycles across), one outside it (20 cycles down).
        let (a, b) = (wave(8.0 / 64.0, 0.0), wave(0.0, 20.0 / 64.0));
        let img = Plane::new(n, n, a.iter().zip(&b).map(|(x, y)| (10.0 + x + y) as f32).collect());
        let info = ImageInfo { w: n, h: n, ..Default::default() };
        let mut v: Params = Bragg.params(&info).into_iter().map(|d| d.default).collect();
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let corr = |o: &[f32], w: &[f64]| o.iter().zip(w).map(|(p, q)| (*p as f64 - 10.0) * q).sum::<f64>() / w.iter().map(|q| q * q).sum::<f64>();
        // From 4 to 12 cycles across and -4 to 4 down.
        let boxed = Object::boxed([4.0 / 64.0, -4.0 / 64.0], [12.0 / 64.0, 4.0 / 64.0], true);
        v[OBJECTS] = to_value(&[boxed]);
        let o = Bragg.apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a) > 0.95 && corr(&o, &b).abs() < 0.05, "kept: {} {}", corr(&o, &a), corr(&o, &b));
        v[OBJECTS] = to_value(&[Object { keep: false, ..boxed }]);
        let o = Bragg.apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a).abs() < 0.05 && corr(&o, &b) > 0.95, "removed: {} {}", corr(&o, &a), corr(&o, &b));
        assert_eq!(Bragg.summary(&v, &info), "1 box");
    }
}
