//! The Bragg filter (FFT peak mask): apertures on FFT spots, single or as whole lattices, each
//! kept or removed. No window code.
//!
//! What the user has placed is a list of objects, stored in one setting as eight numbers each:
//! `[shape, keep, order, g1x, g1y, g2x, g2y, radius]`; a radius of 0 is the shared Aperture. Shape 0 is a single spot at `g1`; 1, 2 and 3 are
//! hexagonal, rectangular and oblique lattices with reciprocal basis `g1`, `g2`, whose spots up to
//! `order` (shells, as `lattice::order_of` counts them) all get an aperture. Shape 4 is a box
//! drawn on the FFT, centred on `g1` with half-size `g2`; its radius is how far its edge fades.
//! Shape 5 is a polygon of `order` points, the first two in `g1`, `g2`, the rest in the groups of
//! eight after it, three points each, each group starting with 6.
//! Frequencies are in cycles per pixel of the full image, so they don't depend on the calibration
//! or on a reduced preview. A spot's mirror image always gets an aperture too.

use super::tool_data::{Tile, TileGroup, ToolData};
use super::{Cx, Filter, FilterError, ImageInfo, Kind, LayerView, NoChannels, Outputs, ParamDef, Params, Plane, Stop, Unit, Value, ViewKind, dsp, spectral};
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
    /// A polygon drawn on the FFT.
    Polygon,
}

/// One thing placed on the FFT.
#[derive(Clone, Debug, PartialEq)]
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
    /// A polygon's points, cycles per pixel; its centre, `g[0]`, is their mean. Empty otherwise.
    pub pts: Vec<[f64; 2]>,
}

impl Object {
    pub fn spot(f: [f64; 2], keep: bool) -> Self {
        Object { shape: Shape::Spot, keep, order: 1, g: [f, [0.0, 0.0]], radius: 0.0, pts: Vec::new() }
    }

    pub fn lattice(kind: LatticeKind, g: [[f64; 2]; 2], order: i32, keep: bool) -> Self {
        Object { shape: Shape::Lattice(kind), keep, order: order.clamp(1, MAX_ORDER), g, radius: 0.0, pts: Vec::new() }
    }

    /// A box with corners `a` and `b`, in cycles per pixel.
    pub fn boxed(a: [f64; 2], b: [f64; 2], keep: bool) -> Self {
        let centre = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
        let half = [((a[0] - b[0]) / 2.0).abs().min(MAX_HALF), ((a[1] - b[1]) / 2.0).abs().min(MAX_HALF)];
        Object { shape: Shape::Box, keep, order: 1, g: [centre, half], radius: 0.0, pts: Vec::new() }
    }

    /// A polygon through these points, in cycles per pixel: at least 3, at most [`MAX_POINTS`].
    pub fn polygon(pts: Vec<[f64; 2]>, keep: bool) -> Option<Self> {
        if !(3..=MAX_POINTS).contains(&pts.len()) || !pts.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        let pts: Vec<[f64; 2]> = pts.into_iter().map(|q| [q[0].clamp(-MAX_HALF, MAX_HALF), q[1].clamp(-MAX_HALF, MAX_HALF)]).collect();
        let n = pts.len() as f64;
        let centre = [pts.iter().map(|q| q[0]).sum::<f64>() / n, pts.iter().map(|q| q[1]).sum::<f64>() / n];
        Some(Object { shape: Shape::Polygon, keep, order: 1, g: [centre, [0.0, 0.0]], radius: 0.0, pts })
    }

    /// The same object moved by `d` cycles per pixel: a polygon's points with its centre.
    pub fn moved_by(&self, d: [f64; 2]) -> Self {
        let mut o = self.clone();
        o.g[0] = [o.g[0][0] + d[0], o.g[0][1] + d[1]];
        for q in &mut o.pts {
            *q = [q[0] + d[0], q[1] + d[1]];
        }
        o
    }

    /// Its aperture radius in FFT bins: its own, or `shared`.
    pub fn radius_or(&self, shared: f64) -> f64 {
        if self.radius > 0.0 { self.radius } else { shared }
    }

    /// Every spot with an aperture, one of each mirror pair, in cycles per pixel, as (h, k,
    /// frequency). A single spot is (1, 0).
    pub fn spots(&self) -> Vec<(i32, i32, [f64; 2])> {
        match self.shape {
            Shape::Spot | Shape::Box | Shape::Polygon => vec![(1, 0, self.g[0])],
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
        Shape::Polygon => 5.0,
    }
}

/// The finest real-space spacing, in pixels, of the first lattice among these objects: the
/// smaller 1 / |g| of its two basis spots. Not of every first-order spot: for a rectangular or
/// oblique lattice those include the diagonal (1, 1), finer than either spacing (8.9 px, not
/// 10, for 0.1 and 0.05 cycles a pixel).
pub fn finest_spacing(list: &[Object]) -> Option<f64> {
    let o = list.iter().find(|o| matches!(o.shape, Shape::Lattice(_)))?;
    super::spacing_of(&o.g)
}

/// The lattices among the objects in a Bragg layer's settings.
fn lattices_of(v: &Params) -> Vec<Object> {
    v.get(OBJECTS).map_or(Vec::new(), |o| objects(o).into_iter().filter(|o| matches!(o.shape, Shape::Lattice(_))).collect())
}

/// The objects stored in the setting. Anything that doesn't read as an object is skipped.
pub fn objects(v: &Value) -> Vec<Object> {
    let Value::Weights(w) = v else { return Vec::new() };
    let groups: Vec<&[f64]> = w.chunks_exact(FIELDS).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < groups.len() {
        let c = groups[i];
        i += 1;
        let shape = match c[0] as i64 {
            0 => Shape::Spot,
            1 => Shape::Lattice(LatticeKind::Hexagonal),
            2 => Shape::Lattice(LatticeKind::Rectangular),
            3 => Shape::Lattice(LatticeKind::Oblique),
            4 => Shape::Box,
            5 => Shape::Polygon,
            // A polygon's further points on their own, or anything else.
            _ => continue,
        };
        let radius = c[7].clamp(0.0, MAX_RADIUS);
        if shape == Shape::Polygon {
            let n = if c[2].is_finite() && c[2] >= 0.0 { c[2] as usize } else { 0 };
            let mut pts = vec![[c[3], c[4]], [c[5], c[6]]];
            while pts.len() < n && i < groups.len() && groups[i][0] as i64 == 6 {
                let d = groups[i];
                i += 1;
                for k in 0..3 {
                    if pts.len() < n {
                        pts.push([d[1 + 2 * k], d[2 + 2 * k]]);
                    }
                }
            }
            if pts.len() == n && c[1].is_finite() && c[7].is_finite() {
                if let Some(o) = Object::polygon(pts, c[1] != 0.0) {
                    out.push(Object { radius, ..o });
                }
            }
            continue;
        }
        // A box's half-size: never negative, and no larger than the FFT.
        let g2 = if shape == Shape::Box { [c[5].abs().min(MAX_HALF), c[6].abs().min(MAX_HALF)] } else { [c[5], c[6]] };
        if c.iter().all(|x| x.is_finite()) {
            out.push(Object { shape, keep: c[1] != 0.0, order: (c[2] as i32).clamp(1, MAX_ORDER), g: [[c[3], c[4]], g2], radius, pts: Vec::new() });
        }
    }
    out
}

/// The largest aperture radius, as the Aperture setting allows: a larger one from a damaged
/// settings file would stamp discs for hours, with no way to stop it.
const MAX_RADIUS: f64 = 40.0;
/// The largest half-size of a box, in cycles per pixel: the finest frequency there is.
const MAX_HALF: f64 = 0.5;
/// The most points a polygon can have.
pub const MAX_POINTS: usize = 64;

/// The setting holding these objects.
pub fn to_value(list: &[Object]) -> Value {
    let mut out = Vec::with_capacity(list.len() * FIELDS);
    for o in list {
        let keep = f64::from(u8::from(o.keep));
        if o.shape == Shape::Polygon && o.pts.len() >= 3 {
            let p = &o.pts;
            out.extend([shape_code(o.shape), keep, p.len() as f64, p[0][0], p[0][1], p[1][0], p[1][1], o.radius]);
            for more in p[2..].chunks(3) {
                let mut g = [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                for (k, q) in more.iter().enumerate() {
                    g[1 + 2 * k] = q[0];
                    g[2 + 2 * k] = q[1];
                }
                out.extend(g);
            }
        } else {
            out.extend([shape_code(o.shape), keep, o.order as f64, o.g[0][0], o.g[0][1], o.g[1][0], o.g[1][1], o.radius]);
        }
    }
    Value::Weights(out)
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

/// The highest frequency an object's apertures reach, in cycles per pixel; `shared` is the
/// Aperture setting, in bins of an FFT `across` bins wide.
fn reach(o: &Object, shared: f64, across: f64) -> f64 {
    let r = o.radius_or(shared).max(0.0) / across;
    let far = match o.shape {
        Shape::Box => (o.g[0][0].abs() + o.g[1][0].abs()).hypot(o.g[0][1].abs() + o.g[1][1].abs()),
        Shape::Polygon => o.pts.iter().map(|q| q[0].hypot(q[1])).fold(0.0, f64::max),
        _ => o.spots().iter().map(|(_, _, q)| q[0].hypot(q[1])).fold(0.0, f64::max),
    };
    far + r
}

#[derive(Default)]
pub struct Bragg {
    /// The part that doesn't depend on the spots, kept between changes of Aperture or Softness.
    kept: super::filters::Kept<spectral::FourierPrep>,
}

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
        let shared = v[RADIUS].num();
        let across = info.w.max(info.h).max(1) as f64;
        let finest = list.iter().map(|o| reach(o, shared, across)).fold(0.0, f64::max);
        let view = dsp::small_view(&p.data, p.w, p.h, OUTPUT_SIDE, finest);
        let (sw, sh, k) = (view.w, view.h, view.k);
        let plane = Plane::new(sw, sh, view.data);
        // A central piece is an image of its own size: the apertures' radii, in bins of the whole
        // image's FFT, are the same frequencies in fewer bins of the piece's.
        let (info, v) = match view.piece {
            Some([pw, ph]) => {
                let ratio = pw as f64 / info.w.max(1) as f64;
                let mut v = v.clone();
                v[RADIUS] = Value::Num(shared * ratio);
                v[OBJECTS] = to_value(&list.iter().map(|o| Object { radius: o.radius * ratio, ..o.clone() }).collect::<Vec<_>>());
                (ImageInfo { w: pw, h: ph, ..info.clone() }, v)
            }
            None => (info.clone(), v.clone()),
        };
        let (progress, note) = (std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
        let cx = Cx { info: &info, step: k as f64, stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let mut tiles = Vec::new();
        for out in std::iter::once(0).chain(1..=lattices).chain([OUTPUT_REST]) {
            let mut w = v.clone();
            w[OUTPUT] = Value::Choice(out);
            let data = self.apply(&plane, &w, &cx)?;
            let (lo, hi) = dsp::robust_range(&data);
            tiles.push(Tile { label: OUTPUTS[out].to_string(), w: sw, h: sh, data, range: Some([lo, hi]), keep: None, left_out: false, rgba: None });
        }
        let title = if view.piece.is_some() { "Outputs, centre" } else { "Outputs" };
        Ok(ToolData { tiles: vec![TileGroup { title: title.into(), columns: tiles.len(), tiles }], ..Default::default() })
    }
    fn group(&self) -> &'static str {
        "FFT"
    }
    fn id(&self) -> &'static str {
        "bragg"
    }
    fn lattices(&self, v: &Params) -> Vec<[[f64; 2]; 2]> {
        lattices_of(v).iter().map(|o| o.g).collect()
    }
    /// Spots picked one by one stay with their image; its lattices come along, switched off until
    /// Fit snaps them onto the new image's spots (Nick, 28 Nov).
    fn carry(&self, from: &Params, to: &mut Params, _info: &ImageInfo) -> bool {
        if from.len() <= OBJECTS || to.len() <= OBJECTS {
            return false;
        }
        let lattices = lattices_of(from);
        to[OBJECTS] = to_value(&lattices);
        !lattices.is_empty()
    }
    /// With a lattice: what it keeps or removes, each lattice alone (up to four), and the rest.
    fn outputs(&self, v: &Params) -> Option<Outputs> {
        let n = lattices_of(v).len().min(4);
        if n == 0 || v.len() <= OUTPUT {
            return None;
        }
        let each = std::iter::once((0, String::new())).chain((1..=n).map(|k| (k, format!("_lattice{k}")))).chain([(OUTPUT_REST, "_rest".to_string())]).collect();
        Some(Outputs { setting: OUTPUT, each })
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
        let polygons = list.iter().filter(|o| o.shape == Shape::Polygon).count();
        let spots = list.len() - lattices - boxes - polygons;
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
        if polygons > 0 {
            parts.push(if polygons == 1 { "1 polygon".to_string() } else { format!("{polygons} polygons") });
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
                to.push(Aperture { at: [o.g[0][0] * fw, o.g[0][1] * fh], radius: r, half: Some([o.g[1][0] * fw, o.g[1][1] * fh]), poly: None });
                continue;
            }
            if o.shape == Shape::Polygon {
                let poly = o.pts.iter().map(|q| [q[0] * fw, q[1] * fh]).collect();
                to.push(Aperture { at: [o.g[0][0] * fw, o.g[0][1] * fh], radius: r, half: None, poly: Some(poly) });
                continue;
            }
            for (_, _, q) in o.spots() {
                to.push(Aperture::disc([q[0] * fw, q[1] * fh], r));
            }
        }
        // A bin of a reduced copy is the same spatial frequency, apart from any part-pixel at its edge.
        let bins = |here: usize, full: usize| if full > 0 { cx.step * here as f64 / full as f64 } else { 1.0 };
        let soft = v.get(SOFT).map_or(0.5, |s| s.num());
        let bins = [bins(p.w, cx.info.w), bins(p.h, cx.info.h)];
        if keep.is_empty() && remove.is_empty() {
            return Ok(p.data.to_vec());
        }
        let prep = if p.w * p.h > super::filters::FOURIER_KEEP_PIXELS { None } else { self.kept.get(p, spectral::FourierPrep::bytes_for(p.w, p.h) as u64, || Ok(spectral::fourier_prepare(&p.data, p.w, p.h, cx.stop)?))? };
        Ok(match prep {
            Some(prep) => spectral::bragg_mask_with(&prep, &p.data, &keep, &remove, soft, bins, cx.stop)?,
            None => spectral::bragg_mask(&p.data, p.w, p.h, &keep, &remove, soft, bins, cx.stop)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fine_lattice_on_a_large_image_still_shows_in_its_outputs() {
        // 1024 px, spots at 0.3 cycles a pixel: shrunk to 512 px they were past its finest
        // frequency, and Lattice 1 came out flat.
        let n = 1024;
        let t = std::f64::consts::TAU;
        let data: Vec<f32> = (0..n * n).map(|i| (2.0 + (t * 0.3 * (i % n) as f64).cos() + (t * 0.3 * (i / n) as f64).cos()) as f32).collect();
        let p = Plane::new(n, n, data);
        let info = ImageInfo { w: n, h: n, ..Default::default() };
        let mut v: Params = Bragg::default().params(&info).into_iter().map(|d| d.default).collect();
        v[OBJECTS] = to_value(&[Object::lattice(LatticeKind::Rectangular, [[0.3, 0.0], [0.0, 0.3]], 1, true)]);
        let d = Bragg::default().tool_data(&p, &v, &info, &Stop::never()).unwrap();
        assert_eq!(d.tiles[0].title, "Outputs, centre");
        let one = &d.tiles[0].tiles[1].data;
        let mean = one.iter().map(|x| *x as f64).sum::<f64>() / one.len() as f64;
        let sd = (one.iter().map(|x| (*x as f64 - mean).powi(2)).sum::<f64>() / one.len() as f64).sqrt();
        assert!(sd > 0.5, "Lattice 1 is flat: sd {sd}");
    }

    #[test]
    fn objects_go_into_the_setting_and_back() {
        let list = vec![
            Object::spot([0.1, -0.05], true),
            Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, false),
            Object { radius: 7.5, ..Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.2]], 1, true) },
            Object::boxed([0.1, 0.3], [0.2, 0.2], false),
            // Five points: a group of eight for the first two and one more for the other three;
            // three points: the same two groups.
            Object::polygon(vec![[0.1, 0.1], [0.2, 0.1], [0.25, 0.2], [0.15, 0.3], [0.05, 0.2]], true).unwrap(),
            Object { radius: 3.0, ..Object::polygon(vec![[-0.1, 0.0], [-0.2, 0.0], [-0.15, 0.1]], false).unwrap() },
            Object::spot([0.05, 0.05], true),
        ];
        let v = to_value(&list);
        let Value::Weights(w) = &v else { unreachable!() };
        assert_eq!(w.len(), (4 + 2 + 2 + 1) * FIELDS);
        assert_eq!(objects(&v), list);
        assert_eq!(objects(&swapped(&v)).iter().map(|o| o.keep).collect::<Vec<_>>(), [false, true, false, true, false, true, false]);
        // A polygon short of its points is skipped; what follows it is still read.
        let mut short = to_value(&[Object::polygon(vec![[0.1, 0.1], [0.2, 0.1], [0.25, 0.2], [0.15, 0.3]], true).unwrap()]);
        if let Value::Weights(w) = &mut short {
            w.truncate(FIELDS);
            w.extend([0.0, 1.0, 1.0, 0.3, 0.3, 0.0, 0.0, 0.0]);
        }
        assert_eq!(objects(&short), vec![Object::spot([0.3, 0.3], true)]);
        // Moving a polygon moves its points.
        let m = list[4].moved_by([0.01, -0.02]);
        assert!((m.pts[0][0] - 0.11).abs() < 1e-12 && (m.pts[0][1] - 0.08).abs() < 1e-12 && (m.g[0][1] - (list[4].g[0][1] - 0.02)).abs() < 1e-12);
        assert!(Object::polygon(vec![[0.0, 0.0], [0.1, 0.0]], true).is_none());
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
        assert!((finest_spacing(&list).unwrap() - 10.0).abs() < 1e-9);
        // Hexagonal, 0.1 cycles a pixel at 0 and 120 degrees: 10 px.
        let (s, c) = 120f64.to_radians().sin_cos();
        let hex = Object::lattice(LatticeKind::Hexagonal, [[0.1, 0.0], [0.1 * c, 0.1 * s]], 2, true);
        assert!((finest_spacing(&[hex]).unwrap() - 10.0).abs() < 1e-9);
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
        let mut v: Params = Bragg::default().params(&info).into_iter().map(|d| d.default).collect();
        v[OBJECTS] = to_value(&list);
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let corr = |o: &[f32], w: &[f64]| o.iter().zip(w).map(|(p, q)| (*p as f64 - 10.0) * q).sum::<f64>() / w.iter().map(|q| q * q).sum::<f64>();
        // Lattice 2 alone: its wave, not lattice 1's, though lattice 2 is set to Remove.
        v[OUTPUT] = Value::Choice(2);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &b) > 0.9 && corr(&o, &a).abs() < 0.1);
        // The rest: both waves gone.
        v[OUTPUT] = Value::Choice(OUTPUT_REST);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a).abs() < 0.1 && corr(&o, &b).abs() < 0.1);
        // A lattice that isn't there says so.
        v[OUTPUT] = Value::Choice(3);
        assert!(Bragg::default().apply(&img, &v, &cx).is_err());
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
        let mut v: Params = Bragg::default().params(&info).into_iter().map(|d| d.default).collect();
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let corr = |o: &[f32], w: &[f64]| o.iter().zip(w).map(|(p, q)| (*p as f64 - 10.0) * q).sum::<f64>() / w.iter().map(|q| q * q).sum::<f64>();
        // From 4 to 12 cycles across and -4 to 4 down.
        let boxed = Object::boxed([4.0 / 64.0, -4.0 / 64.0], [12.0 / 64.0, 4.0 / 64.0], true);
        v[OBJECTS] = to_value(&[boxed.clone()]);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a) > 0.95 && corr(&o, &b).abs() < 0.05, "kept: {} {}", corr(&o, &a), corr(&o, &b));
        v[OBJECTS] = to_value(&[Object { keep: false, ..boxed }]);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a).abs() < 0.05 && corr(&o, &b) > 0.95, "removed: {} {}", corr(&o, &a), corr(&o, &b));
        assert_eq!(Bragg::default().summary(&v, &info), "1 box");
        // A triangle round the first wave's spot does the same as the box.
        let tri = Object::polygon(vec![[4.0 / 64.0, -5.0 / 64.0], [14.0 / 64.0, 0.0], [4.0 / 64.0, 5.0 / 64.0]], true).unwrap();
        v[OBJECTS] = to_value(&[tri.clone()]);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a) > 0.95 && corr(&o, &b).abs() < 0.05, "triangle kept: {} {}", corr(&o, &a), corr(&o, &b));
        v[OBJECTS] = to_value(&[Object { keep: false, ..tri }]);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a).abs() < 0.05 && corr(&o, &b) > 0.95, "triangle removed: {} {}", corr(&o, &a), corr(&o, &b));
        assert_eq!(Bragg::default().summary(&v, &info), "1 polygon");
    }
}
