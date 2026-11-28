//! The Bragg filter (FFT peak mask): apertures on FFT spots, single or as whole lattices, each
//! kept or removed. No window code.
//!
//! What the user has placed is a list of objects, stored in one setting as eight numbers each:
//! `[shape, keep, order, g1x, g1y, g2x, g2y, radius]`; a radius of 0 is the shared Aperture. Shape 0 is a single spot at `g1`; 1, 2 and 3 are
//! hexagonal, rectangular and oblique lattices with reciprocal basis `g1`, `g2`, whose spots up to
//! `order` (shells, as `lattice::order_of` counts them) all get an aperture. Frequencies are in
//! cycles per pixel of the full image, so they don't depend on the calibration or on a reduced
//! preview. A spot's mirror image always gets an aperture too.

use super::{Cx, Filter, FilterError, ImageInfo, Kind, ParamDef, Params, Plane, Unit, Value, spectral};
use crate::lattice::{LatticeKind, lattice_spots};

/// The settings.
pub const RADIUS: usize = 0;
pub const OBJECTS: usize = 1;
pub const SOFT: usize = 2;

/// Numbers per object in the setting.
const FIELDS: usize = 8;
/// Highest order a lattice can be taken to.
pub const MAX_ORDER: i32 = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Spot,
    Lattice(LatticeKind),
}

/// One thing placed on the FFT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Object {
    pub shape: Shape,
    /// Keep what is under its apertures, or remove it.
    pub keep: bool,
    /// Lattices only: the highest order with apertures.
    pub order: i32,
    /// A spot's frequency is `g[0]`; a lattice's reciprocal basis is `g`. Cycles per pixel.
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

    /// Its aperture radius in FFT bins: its own, or `shared`.
    pub fn radius_or(&self, shared: f64) -> f64 {
        if self.radius > 0.0 { self.radius } else { shared }
    }

    /// Every spot with an aperture, one of each mirror pair, in cycles per pixel, as (h, k,
    /// frequency). A single spot is (1, 0).
    pub fn spots(&self) -> Vec<(i32, i32, [f64; 2])> {
        match self.shape {
            Shape::Spot => vec![(1, 0, self.g[0])],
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
    }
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
                _ => return None,
            };
            c.iter().all(|x| x.is_finite()).then_some(Object { shape, keep: c[1] != 0.0, order: (c[2] as i32).clamp(1, MAX_ORDER), g: [[c[3], c[4]], [c[5], c[6]]], radius: c[7].clamp(0.0, MAX_RADIUS) })
        })
        .collect()
}

/// The largest aperture radius, as the Aperture setting allows: a larger one from a damaged
/// settings file would stamp discs for hours, with no way to stop it.
const MAX_RADIUS: f64 = 40.0;

/// The setting holding these objects.
pub fn to_value(list: &[Object]) -> Value {
    Value::Weights(list.iter().flat_map(|o| [shape_code(o.shape), f64::from(u8::from(o.keep)), o.order as f64, o.g[0][0], o.g[0][1], o.g[1][0], o.g[1][1], o.radius]).collect())
}

/// The same objects with Keep and Remove swapped: the other half of a split.
pub fn swapped(v: &Value) -> Value {
    let list: Vec<Object> = objects(v).into_iter().map(|o| Object { keep: !o.keep, ..o }).collect();
    to_value(&list)
}

pub struct Bragg;

impl Filter for Bragg {
    fn main_settings(&self) -> &'static [usize] {
        &[RADIUS, SOFT]
    }
    fn fft_beside(&self) -> bool {
        true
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
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let list = objects(&v[OBJECTS]);
        let lattices = list.iter().filter(|o| matches!(o.shape, Shape::Lattice(_))).count();
        let spots = list.len() - lattices;
        let mut parts = Vec::new();
        if lattices > 0 {
            parts.push(if lattices == 1 { "1 lattice".to_string() } else { format!("{lattices} lattices") });
        }
        if spots > 0 {
            parts.push(if spots == 1 { "1 spot".to_string() } else { format!("{spots} spots") });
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
        for o in &list {
            let to = if o.keep { &mut keep } else { &mut remove };
            let r = o.radius_or(shared);
            for (_, _, q) in o.spots() {
                to.extend([q[0] * fw, q[1] * fh, r]);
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
        ];
        let v = to_value(&list);
        assert_eq!(objects(&v), list);
        assert_eq!(objects(&swapped(&v)).iter().map(|o| o.keep).collect::<Vec<_>>(), [false, true, false]);
        // A hexagonal lattice to order 2 has nine spots, one of each mirror pair.
        assert_eq!(list[1].spots().len(), 9);
        // Odd lengths and unknown shapes are skipped.
        assert!(objects(&Value::Weights(vec![1.0, 2.0])).is_empty());
        assert!(objects(&Value::Weights(vec![9.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])).is_empty());
        // A lattice with its own aperture keeps it; the others use the shared one.
        assert_eq!((list[2].radius_or(4.0), list[1].radius_or(4.0)), (7.5, 4.0));
    }
}
