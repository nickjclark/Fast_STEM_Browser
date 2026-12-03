//! The Bragg filter (FFT peak mask): apertures on FFT spots, single or as whole lattices, each
//! switched on or off, and the rest (everything outside every aperture) switched on or off. No
//! window code.
//!
//! What the user has placed is a list of objects, stored in one setting as eight numbers each:
//! `[shape, on, order, g1x, g1y, g2x, g2y, radius]`; a radius of 0 is the shared Aperture. Shape 0 is a single spot at `g1`; 1, 2 and 3 are
//! hexagonal, rectangular and oblique lattices with reciprocal basis `g1`, `g2`, whose spots up to
//! `order` (shells, as `lattice::order_of` counts them) all get an aperture, apart from those left
//! out. Shape 4 is a box
//! drawn on the FFT, centred on `g1` with half-size `g2`; its radius is how far its edge fades.
//! Shape 5 is a polygon of `order` points, the first two in `g1`, `g2`, the rest in the groups of
//! eight after it, three points each, each group starting with 6. A lattice's spots left out
//! follow it in groups of eight starting with 7: three (h, k) pairs each, (0, 0) for none. The
//! rest's switch is a group of its own, `[8, on, 0, 0, 0, 0, 0, 0]`.
//! Frequencies are in cycles per pixel of the full image, so they don't depend on the calibration
//! or on a reduced preview. A spot's mirror image always gets an aperture too.
//!
//! Settings stored before the switches had Keep or Remove in place of on and off, no group for
//! the rest, and an Output chosen in the settings bar: [`upgrade`] turns them into switches that
//! give the same image.

use super::tool_data::{Tile, TileGroup, ToolData};
use super::{Cx, Filter, FilterError, ImageInfo, Kind, LayerView, NoChannels, Outputs, ParamDef, Params, Plane, Stop, Unit, Value, ViewKind, dsp, spectral};
use spectral::Aperture;
use crate::lattice::{LatticeKind, lattice_spots};

/// The settings.
pub const RADIUS: usize = 0;
pub const OBJECTS: usize = 1;
pub const SOFT: usize = 2;
/// Which output the filter gives: 0 the result of the switches, [`OUTPUT_REST`] the rest alone,
/// [`lattice_output`] one lattice alone. Never in the settings bar: Save's Each output and the
/// Outputs view choose it. Before the switches it was chosen there, as Keep/Remove, Lattice 1 to
/// 4 or The rest (0 to 4 and [`OLD_OUTPUT_REST`]).
pub const OUTPUT: usize = 3;
/// The Output that is everything outside every aperture.
pub const OUTPUT_REST: usize = 1;
/// The Output that is lattice `k` alone, counting from 1.
pub fn lattice_output(k: usize) -> usize {
    k + 1
}
/// The Output that was The rest before the switches.
const OLD_OUTPUT_REST: usize = 5;

/// Numbers per object in the setting.
const FIELDS: usize = 9;
/// Numbers per object in settings stored without a lattice's number.
const OLD_FIELDS: usize = 8;
/// Highest order a lattice can be taken to.
pub const MAX_ORDER: i32 = 8;
/// The first number of a group holding a lattice's spots left out.
const LEFT_OUT: i64 = 7;
/// The first number of the group holding the rest's switch.
const REST: i64 = 8;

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
    /// Switched on: what is under its apertures is in the result.
    pub on: bool,
    /// Lattices only: the highest order with apertures.
    pub order: i32,
    /// A spot's frequency is `g[0]`; a lattice's reciprocal basis is `g`; a box's centre is
    /// `g[0]` and its half-size `g[1]`. Cycles per pixel.
    pub g: [[f64; 2]; 2],
    /// Its own aperture radius in FFT bins of the full image, or 0 for the shared Aperture.
    pub radius: f64,
    /// A polygon's points, cycles per pixel; its centre, `g[0]`, is their mean. Empty otherwise.
    pub pts: Vec<[f64; 2]>,
    /// A lattice's spots left out, one (h, k) of each mirror pair as [`lattice_spots`] gives it.
    /// Kept whatever the order, so a spot left out stays out when the order goes down and up.
    pub left_out: Vec<(i32, i32)>,
    /// A lattice's number, kept when others are deleted: given when it is placed ([`next_id`]).
    /// 0 for anything else, and for a lattice not yet placed in a list; reading a list numbers
    /// those by place.
    pub id: u32,
}

/// The (h, k) of a mirror pair as [`lattice_spots`] lists it: h above 0, or h 0 and k above 0.
fn of_pair(h: i32, k: i32) -> (i32, i32) {
    if h < 0 || (h == 0 && k < 0) { (-h, -k) } else { (h, k) }
}

impl Object {
    pub fn spot(f: [f64; 2], on: bool) -> Self {
        Object { shape: Shape::Spot, on, order: 1, g: [f, [0.0, 0.0]], radius: 0.0, pts: Vec::new(), left_out: Vec::new(), id: 0 }
    }

    pub fn lattice(kind: LatticeKind, g: [[f64; 2]; 2], order: i32, on: bool) -> Self {
        Object { shape: Shape::Lattice(kind), on, order: order.clamp(1, MAX_ORDER), g, radius: 0.0, pts: Vec::new(), left_out: Vec::new(), id: 0 }
    }

    /// A box with corners `a` and `b`, in cycles per pixel.
    pub fn boxed(a: [f64; 2], b: [f64; 2], on: bool) -> Self {
        let centre = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
        let half = [((a[0] - b[0]) / 2.0).abs().min(MAX_HALF), ((a[1] - b[1]) / 2.0).abs().min(MAX_HALF)];
        Object { shape: Shape::Box, on, order: 1, g: [centre, half], radius: 0.0, pts: Vec::new(), left_out: Vec::new(), id: 0 }
    }

    /// A polygon through these points, in cycles per pixel: at least 3, at most [`MAX_POINTS`].
    pub fn polygon(pts: Vec<[f64; 2]>, on: bool) -> Option<Self> {
        if !(3..=MAX_POINTS).contains(&pts.len()) || !pts.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        let pts: Vec<[f64; 2]> = pts.into_iter().map(|q| [q[0].clamp(-MAX_HALF, MAX_HALF), q[1].clamp(-MAX_HALF, MAX_HALF)]).collect();
        let n = pts.len() as f64;
        let centre = [pts.iter().map(|q| q[0]).sum::<f64>() / n, pts.iter().map(|q| q[1]).sum::<f64>() / n];
        Some(Object { shape: Shape::Polygon, on, order: 1, g: [centre, [0.0, 0.0]], radius: 0.0, pts, left_out: Vec::new(), id: 0 })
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
    /// frequency): a lattice's spots left out are not among them. A single spot is (1, 0).
    pub fn spots(&self) -> Vec<(i32, i32, [f64; 2])> {
        let mut all = self.all_spots();
        all.retain(|(h, k, _)| !self.left_out.contains(&of_pair(*h, *k)));
        all
    }

    /// Every spot up to its order, those left out included.
    pub fn all_spots(&self) -> Vec<(i32, i32, [f64; 2])> {
        match self.shape {
            Shape::Spot | Shape::Box | Shape::Polygon => vec![(1, 0, self.g[0])],
            Shape::Lattice(kind) => lattice_spots(kind, self.g, self.order, [0.5, 0.5]),
        }
    }

    /// Leave a lattice's spot (h, k) out, with its mirror.
    pub fn leave_out(&mut self, h: i32, k: i32) {
        let pair = of_pair(h, k);
        if matches!(self.shape, Shape::Lattice(_)) && pair != (0, 0) && !self.left_out.contains(&pair) {
            self.left_out.push(pair);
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
    let stride = stride_of(w);
    let groups: Vec<&[f64]> = w.chunks_exact(stride).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < groups.len() {
        let c = groups[i];
        let id = if stride == FIELDS && c[8].is_finite() && c[8] >= 0.0 && c[8].fract() == 0.0 && c[8] <= f64::from(u32::MAX) { c[8] as u32 } else { 0 };
        i += 1;
        let shape = match c[0] as i64 {
            0 => Shape::Spot,
            1 => Shape::Lattice(LatticeKind::Hexagonal),
            2 => Shape::Lattice(LatticeKind::Rectangular),
            3 => Shape::Lattice(LatticeKind::Oblique),
            4 => Shape::Box,
            5 => Shape::Polygon,
            // A polygon's further points or a lattice's spots left out on their own, the rest's
            // switch, or anything else.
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
        // A lattice's spots left out.
        let mut left_out = Vec::new();
        while matches!(shape, Shape::Lattice(_)) && i < groups.len() && groups[i][0] as i64 == LEFT_OUT {
            let d = groups[i];
            i += 1;
            for k in 0..3 {
                let (h, kk) = (d[1 + 2 * k], d[2 + 2 * k]);
                let whole = |x: f64| x.is_finite() && x.abs() <= 64.0 && x.fract() == 0.0;
                if whole(h) && whole(kk) && (h, kk) != (0.0, 0.0) {
                    let pair = of_pair(h as i32, kk as i32);
                    if !left_out.contains(&pair) {
                        left_out.push(pair);
                    }
                }
            }
        }
        // A box's half-size: never negative, and no larger than the FFT.
        let g2 = if shape == Shape::Box { [c[5].abs().min(MAX_HALF), c[6].abs().min(MAX_HALF)] } else { [c[5], c[6]] };
        if c.iter().all(|x| x.is_finite()) {
            let id = if matches!(shape, Shape::Lattice(_)) { id } else { 0 };
            out.push(Object { shape, on: c[1] != 0.0, order: (c[2] as i32).clamp(1, MAX_ORDER), g: [[c[3], c[4]], g2], radius, pts: Vec::new(), left_out, id });
        }
    }
    // Lattices stored without a number are numbered by place, 1, 2, ..., skipping any number taken.
    let mut taken: Vec<u32> = out.iter().map(|o| o.id).filter(|&k| k > 0).collect();
    let mut place = 0;
    for o in out.iter_mut().filter(|o| matches!(o.shape, Shape::Lattice(_))) {
        place += 1;
        if o.id == 0 {
            o.id = if taken.contains(&place) { taken.iter().max().map_or(1, |m| m + 1) } else { place };
            taken.push(o.id);
        }
    }
    out
}

/// The number to give a lattice placed in this list: one more than the largest.
pub fn next_id(list: &[Object]) -> u32 {
    list.iter().map(|o| o.id).max().unwrap_or(0) + 1
}

/// Numbers per object of a stored value: [`FIELDS`], or [`OLD_FIELDS`] when it was stored
/// before a lattice had a number. A length that fits only one tells; one that fits both is read
/// as the new form when every group in it is a whole code with a whole number after it.
fn stride_of(w: &[f64]) -> usize {
    match (w.len() % FIELDS == 0, w.len() % OLD_FIELDS == 0) {
        (true, true) => {
            let whole = |x: f64| x.is_finite() && x >= 0.0 && x.fract() == 0.0;
            if w.chunks_exact(FIELDS).all(|c| whole(c[0]) && c[0] <= REST as f64 && whole(c[8])) { FIELDS } else { OLD_FIELDS }
        }
        (false, true) => OLD_FIELDS,
        _ => FIELDS,
    }
}

/// The rest's switch as stored, if it is.
fn stored_rest(v: &Value) -> Option<bool> {
    let Value::Weights(w) = v else { return None };
    w.chunks_exact(stride_of(w)).find(|c| c[0] as i64 == REST && c[0].fract() == 0.0).map(|c| c[1] != 0.0)
}

/// Whether the rest (everything outside every aperture) is switched on. Settings stored before
/// it had a switch: on when nothing was on Keep, as everything on Remove let the rest through.
pub fn rest_on(v: &Value) -> bool {
    stored_rest(v).unwrap_or_else(|| !objects(v).iter().any(|o| o.on))
}

/// The largest aperture radius, as the Aperture setting allows: a larger one from a damaged
/// settings file would stamp discs for hours, with no way to stop it.
const MAX_RADIUS: f64 = 40.0;
/// The largest half-size of a box, in cycles per pixel: the finest frequency there is.
const MAX_HALF: f64 = 0.5;
/// The most points a polygon can have.
pub const MAX_POINTS: usize = 64;

/// The setting holding these objects, with no switch for the rest: it is on when nothing else is
/// ([`rest_on`]). [`with_rest`] stores the switch.
pub fn to_value(list: &[Object]) -> Value {
    let mut out = Vec::with_capacity(list.len() * FIELDS);
    for o in list {
        let on = f64::from(u8::from(o.on));
        if o.shape == Shape::Polygon && o.pts.len() >= 3 {
            let p = &o.pts;
            out.extend([shape_code(o.shape), on, p.len() as f64, p[0][0], p[0][1], p[1][0], p[1][1], o.radius, 0.0]);
            for more in p[2..].chunks(3) {
                let mut g = [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                for (k, q) in more.iter().enumerate() {
                    g[1 + 2 * k] = q[0];
                    g[2 + 2 * k] = q[1];
                }
                out.extend(g);
            }
        } else {
            out.extend([shape_code(o.shape), on, o.order as f64, o.g[0][0], o.g[0][1], o.g[1][0], o.g[1][1], o.radius, f64::from(o.id)]);
            if matches!(o.shape, Shape::Lattice(_)) {
                for some in o.left_out.chunks(3) {
                    let mut g = [LEFT_OUT as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                    for (k, (h, kk)) in some.iter().enumerate() {
                        g[1 + 2 * k] = *h as f64;
                        g[2 + 2 * k] = *kk as f64;
                    }
                    out.extend(g);
                }
            }
        }
    }
    Value::Weights(out)
}

/// The setting holding these objects and the rest's switch.
pub fn with_rest(list: &[Object], rest: bool) -> Value {
    let Value::Weights(mut w) = to_value(list) else { unreachable!() };
    w.extend([REST as f64, f64::from(u8::from(rest)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    Value::Weights(w)
}

/// The same objects with every switch flipped, the rest's too: the other half of a split.
pub fn flipped(v: &Value) -> Value {
    let list: Vec<Object> = objects(v).into_iter().map(|o| Object { on: !o.on, ..o }).collect();
    with_rest(&list, !rest_on(v))
}

/// Settings stored before each row had its switch, made into switches that give the same image;
/// those stored since are left as they are. Keep/Remove: what was on Keep is on, the rest off,
/// or, with everything on Remove, only the rest on. Lattice k: only that lattice on. The rest:
/// only the rest on. Output then goes back to the result of the switches.
pub fn upgrade(v: &mut Params) {
    if v.len() <= OUTPUT || stored_rest(&v[OBJECTS]).is_some() {
        return;
    }
    let output = v[OUTPUT].choice();
    v[OUTPUT] = Value::Choice(0);
    let mut list = objects(&v[OBJECTS]);
    if list.is_empty() {
        return;
    }
    let lattices: Vec<usize> = (0..list.len()).filter(|&i| matches!(list[i].shape, Shape::Lattice(_))).collect();
    let rest = match output {
        k @ 1..=4 if k <= lattices.len() => {
            for (i, o) in list.iter_mut().enumerate() {
                o.on = i == lattices[k - 1];
            }
            false
        }
        OLD_OUTPUT_REST => {
            for o in &mut list {
                o.on = false;
            }
            true
        }
        _ => !list.iter().any(|o| o.on),
    };
    v[OBJECTS] = with_rest(&list, rest);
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

/// Each output: its Output, what a saved file's name gains for it, its name, and its key. The
/// result of the switches, each lattice alone, and the rest; just the result without a lattice.
/// A lattice's ending and name go by its place, its key by its number.
fn each_output(v: &Params) -> Vec<(usize, String, String, String)> {
    let lattices = lattices_of(v);
    let mut out = vec![(0, String::new(), "Result".to_string(), String::new())];
    if !lattices.is_empty() {
        out.extend(lattices.iter().enumerate().map(|(i, o)| (lattice_output(i + 1), format!("_lattice{}", i + 1), format!("Lattice {}", i + 1), format!("lattice{}", o.id))));
        out.push((OUTPUT_REST, "_rest".to_string(), "The rest".to_string(), String::new()));
    }
    out
}

/// The apertures of these objects, in bins of an FFT `fw` x `fh`; `shared` is the Aperture.
fn apertures_of<'a>(list: impl IntoIterator<Item = &'a Object>, shared: f64, fw: f64, fh: f64) -> Vec<Aperture> {
    let mut out = Vec::new();
    for o in list {
        let r = o.radius_or(shared);
        match o.shape {
            Shape::Box => out.push(Aperture { at: [o.g[0][0] * fw, o.g[0][1] * fh], radius: r, half: Some([o.g[1][0] * fw, o.g[1][1] * fh]), poly: None }),
            Shape::Polygon => {
                let poly = o.pts.iter().map(|q| [q[0] * fw, q[1] * fh]).collect();
                out.push(Aperture { at: [o.g[0][0] * fw, o.g[0][1] * fh], radius: r, half: None, poly: Some(poly) });
            }
            _ => out.extend(o.spots().into_iter().map(|(_, _, q)| Aperture::disc([q[0] * fw, q[1] * fh], r))),
        }
    }
    out
}

/// What the filter does with the apertures: keep only those in the first list (and the mean),
/// or take away those in the first list apart from where the second covers.
enum Mask {
    Keep(Vec<Aperture>),
    TakeOut(Vec<Aperture>, Vec<Aperture>),
    /// Nothing on: the image's mean alone.
    Mean,
    /// Everything on: the image as it is.
    Whole,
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
    /// Every output at once, small: the result, each lattice alone, and the rest.
    fn tool_data(&self, p: &Plane, v: &Params, info: &ImageInfo, stop: &Stop) -> Result<ToolData, FilterError> {
        let list = objects(&v[OBJECTS]);
        if list.is_empty() {
            return Ok(ToolData::default());
        }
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
                v[OBJECTS] = with_rest(&list.iter().map(|o| Object { radius: o.radius * ratio, ..o.clone() }).collect::<Vec<_>>(), rest_on(&v[OBJECTS]));
                (ImageInfo { w: pw, h: ph, ..info.clone() }, v)
            }
            None => (info.clone(), v.clone()),
        };
        let (progress, note) = (std::sync::atomic::AtomicU32::new(0), std::sync::Mutex::new(None));
        let cx = Cx { info: &info, step: k as f64, stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        let mut tiles = Vec::new();
        let mut each = each_output(&v);
        if each.len() == 1 {
            // No lattice: the result and the rest.
            each.push((OUTPUT_REST, String::new(), "The rest".to_string(), String::new()));
        }
        for (out, _, label, _) in each {
            let mut w = v.clone();
            w[OUTPUT] = Value::Choice(out);
            let data = self.apply(&plane, &w, &cx)?;
            let (lo, hi) = dsp::robust_range(&data);
            tiles.push(Tile { label, w: sw, h: sh, data, range: Some([lo, hi]), keep: None, left_out: false, rgba: None });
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
    /// Frequencies and radii for the other image: the same 1/nm and the same physical aperture
    /// if both are calibrated in a unit of length, the same cycles per pixel if not. Radii are in
    /// bins of the longer side's FFT, so they follow its length too.
    fn recalibrated(&self, v: &Params, from: &ImageInfo, to: &ImageInfo) -> Params {
        let mut out = v.clone();
        let s = from.freq_ratio_to(to);
        let bins = s * to.w.max(to.h).max(1) as f64 / from.w.max(from.h).max(1) as f64;
        if out.len() <= OBJECTS || (s == 1.0 && bins == 1.0) {
            return out;
        }
        if out[RADIUS].num() != self.params(from)[RADIUS].default.num() {
            out[RADIUS] = Value::Num((out[RADIUS].num() * bins).clamp(1.0, MAX_RADIUS));
        }
        let list: Vec<Object> = objects(&v[OBJECTS])
            .into_iter()
            .map(|mut o| {
                let at = |q: [f64; 2]| [q[0] * s, q[1] * s];
                o.g = [at(o.g[0]), at(o.g[1])];
                o.pts = o.pts.iter().map(|q| at(*q)).collect();
                o.radius = (o.radius * bins).min(MAX_RADIUS);
                o
            })
            .collect();
        if !list.is_empty() {
            out[OBJECTS] = with_rest(&list, rest_on(&v[OBJECTS]));
        }
        out
    }
    /// Spots picked one by one stay with their image; its lattices come along, with their spots
    /// left out, switched off until Fit snaps them onto the new image's spots (Nick, 28 Nov). The
    /// rest's switch comes too.
    fn carry(&self, from: &Params, to: &mut Params, _info: &ImageInfo) -> bool {
        if from.len() <= OBJECTS || to.len() <= OBJECTS {
            return false;
        }
        let lattices = lattices_of(from);
        to[OBJECTS] = if lattices.is_empty() { to_value(&[]) } else { with_rest(&lattices, rest_on(&from[OBJECTS])) };
        !lattices.is_empty()
    }
    fn upgrade(&self, v: &mut Params) {
        upgrade(v);
    }
    /// With a lattice: the result of the switches, each lattice alone, and the rest.
    fn outputs(&self, v: &Params) -> Option<Outputs> {
        let each = each_output(v);
        if each.len() == 1 || v.len() <= OUTPUT {
            return None;
        }
        Some(Outputs { setting: OUTPUT, each, save_each: true })
    }
    fn name(&self) -> &'static str {
        "FFT peak mask (Bragg)"
    }
    fn params(&self, _: &ImageInfo) -> Vec<ParamDef> {
        vec![
            ParamDef { label: "Aperture", kind: Kind::Num { min: 1.0, max: 40.0, log: true, int: false, unit: Unit::Px }, default: Value::Num(4.0), show_if: None },
            ParamDef { label: "Apertures", kind: Kind::Points, default: Value::Weights(vec![]), show_if: None },
            ParamDef { label: "Softness", kind: Kind::Num { min: 0.0, max: 1.5, log: false, int: false, unit: Unit::None }, default: Value::Num(0.5), show_if: None },
            // Never shown: set by Save's Each output and the Outputs view.
            ParamDef { label: "Output", kind: Kind::Choice(&["Result", "The rest"]), default: Value::Choice(0), show_if: Some((OUTPUT, &[])) },
        ]
    }
    fn summary(&self, v: &Params, _: &ImageInfo) -> String {
        let list = objects(&v[OBJECTS]);
        let output = v.get(OUTPUT).map_or(0, |c| c.choice());
        if output > 0 && !list.is_empty() {
            if let Some((_, _, name, _)) = each_output(v).into_iter().find(|e| e.0 == output) {
                return name.to_lowercase();
            }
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
        let aps = |l: Vec<&Object>| apertures_of(l, shared, fw, fh);
        let output = v.get(OUTPUT).map_or(0, |c| c.choice());
        let (on, off): (Vec<&Object>, Vec<&Object>) = list.iter().partition(|o| o.on);
        let mask = match output {
            0 => match (rest_on(&v[OBJECTS]), on.is_empty(), off.is_empty()) {
                // The rest off: what is on, and the mean. Where an aperture switched off overlaps
                // one switched on, the one on wins.
                (false, true, _) => Mask::Mean,
                (false, false, _) => Mask::Keep(aps(on)),
                // The rest on: the image less what is off, apart from where something on covers.
                (true, _, true) => Mask::Whole,
                (true, _, false) => Mask::TakeOut(aps(off), aps(on)),
            },
            // The rest: every aperture taken away.
            OUTPUT_REST => Mask::TakeOut(aps(list.iter().collect()), Vec::new()),
            // One lattice alone, whatever its switch.
            o => {
                let k = o - 1;
                match list.iter().filter(|x| matches!(x.shape, Shape::Lattice(_))).nth(k - 1) {
                    Some(l) => Mask::Keep(aps(vec![l])),
                    None => return Err(FilterError::Msg(format!("No lattice {k}"))),
                }
            }
        };
        // A bin of a reduced copy is the same spatial frequency, apart from any part-pixel at its edge.
        let bins = |here: usize, full: usize| if full > 0 { cx.step * here as f64 / full as f64 } else { 1.0 };
        let soft = v.get(SOFT).map_or(0.5, |s| s.num());
        let bins = [bins(p.w, cx.info.w), bins(p.h, cx.info.h)];
        // A lattice with every spot left out has no apertures.
        let mask = match mask {
            Mask::Keep(a) if a.is_empty() => Mask::Mean,
            m => m,
        };
        match &mask {
            Mask::Whole => return Ok(p.data.to_vec()),
            Mask::Mean => {
                let mean = (p.data.iter().map(|v| *v as f64).sum::<f64>() / p.data.len().max(1) as f64) as f32;
                return Ok(vec![mean; p.data.len()]);
            }
            Mask::TakeOut(a, _) if a.is_empty() => return Ok(p.data.to_vec()),
            _ => {}
        }
        let kept = if p.w * p.h > super::filters::FOURIER_KEEP_PIXELS { None } else { self.kept.get(p, spectral::FourierPrep::bytes_for(p.w, p.h) as u64, || Ok(spectral::fourier_prepare(&p.data, p.w, p.h, cx.stop)?))? };
        let fresh;
        let prep: &spectral::FourierPrep = match &kept {
            Some(k) => k,
            None => {
                fresh = spectral::fourier_prepare(&p.data, p.w, p.h, cx.stop)?;
                &fresh
            }
        };
        Ok(match &mask {
            Mask::Keep(keep) => spectral::bragg_mask_with(prep, &p.data, keep, &[], soft, bins, cx.stop)?,
            Mask::TakeOut(out, except) => spectral::bragg_take_out_with(prep, &p.data, out, except, soft, bins, cx.stop)?,
            Mask::Mean | Mask::Whole => unreachable!(),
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
            Object { id: 3, ..Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, false) },
            Object { radius: 7.5, id: 7, ..Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.2]], 1, true) },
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
        let flipped_v = flipped(&v);
        assert_eq!(objects(&flipped_v).iter().map(|o| o.on).collect::<Vec<_>>(), [false, true, false, true, false, true, false]);
        // Some were on, so the rest was off; flipped, it is on.
        assert!(!rest_on(&v) && rest_on(&flipped_v) && !rest_on(&flipped(&flipped_v)));
        // A polygon short of its points is skipped; what follows it is still read.
        let mut short = to_value(&[Object::polygon(vec![[0.1, 0.1], [0.2, 0.1], [0.25, 0.2], [0.15, 0.3]], true).unwrap()]);
        if let Value::Weights(w) = &mut short {
            w.truncate(FIELDS);
            w.extend([0.0, 1.0, 1.0, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0]);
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
        // Lattices keep their numbers: those stored in the form of eight numbers are numbered by place.
        let ids = |v: &Value| objects(v).iter().filter(|o| matches!(o.shape, Shape::Lattice(_))).map(|o| o.id).collect::<Vec<_>>();
        assert_eq!(ids(&v), [3, 7]);
        let old: Vec<f64> = [vec![0.0, 1.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0], vec![1.0, 1.0, 1.0, 0.2, 0.0, 0.1, 0.17, 0.0], vec![8.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![2.0, 1.0, 1.0, 0.1, 0.0, 0.0, 0.2, 0.0]].concat();
        assert_eq!(ids(&Value::Weights(old.clone())), [1, 2]);
        assert_eq!(objects(&Value::Weights(old.clone())).len(), 3);
        // Eight groups of nine and nine groups of eight are the same length.
        let mut eights = old.clone();
        for _ in 0..5 {
            eights.extend([0.0, 1.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0]);
        }
        assert_eq!(eights.len(), 72);
        assert_eq!(objects(&Value::Weights(eights)).len(), 8);
        let nines = to_value(&(0..8).map(|k| Object { id: k + 1, ..Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.2]], 1, true) }).collect::<Vec<_>>());
        assert_eq!(ids(&nines), (1..=8).collect::<Vec<_>>());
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
        // Lattice 2 alone: its wave, not lattice 1's, though lattice 2 is switched off.
        v[OUTPUT] = Value::Choice(lattice_output(2));
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &b) > 0.9 && corr(&o, &a).abs() < 0.1);
        // The rest: both waves gone.
        v[OUTPUT] = Value::Choice(OUTPUT_REST);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a).abs() < 0.1 && corr(&o, &b).abs() < 0.1);
        // A lattice that isn't there says so.
        v[OUTPUT] = Value::Choice(lattice_output(3));
        assert!(Bragg::default().apply(&img, &v, &cx).is_err());
    }

    #[test]
    fn a_box_switched_on_or_off_keeps_or_removes_what_it_covers() {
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
        v[OBJECTS] = to_value(&[Object { on: false, ..boxed }]);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a).abs() < 0.05 && corr(&o, &b) > 0.95, "removed: {} {}", corr(&o, &a), corr(&o, &b));
        assert_eq!(Bragg::default().summary(&v, &info), "1 box");
        // A triangle round the first wave's spot does the same as the box.
        let tri = Object::polygon(vec![[4.0 / 64.0, -5.0 / 64.0], [14.0 / 64.0, 0.0], [4.0 / 64.0, 5.0 / 64.0]], true).unwrap();
        v[OBJECTS] = to_value(&[tri.clone()]);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a) > 0.95 && corr(&o, &b).abs() < 0.05, "triangle kept: {} {}", corr(&o, &a), corr(&o, &b));
        v[OBJECTS] = to_value(&[Object { on: false, ..tri }]);
        let o = Bragg::default().apply(&img, &v, &cx).unwrap();
        assert!(corr(&o, &a).abs() < 0.05 && corr(&o, &b) > 0.95, "triangle removed: {} {}", corr(&o, &a), corr(&o, &b));
        assert_eq!(Bragg::default().summary(&v, &info), "1 polygon");
    }

    /// A small made-up image: a wave for each of two lattices, one under a single spot, one
    /// under a box, and a bumpy background, on a mean of 10.
    fn made_up(n: usize) -> Plane {
        let t = std::f64::consts::TAU;
        let wave = |fx: f64, fy: f64, i: usize| (t * (fx * (i % n) as f64 + fy * (i / n) as f64)).cos();
        let data = (0..n * n).map(|i| {
            let bumpy = ((i * 7919) % 101) as f64 / 101.0 - 0.5;
            10.0 + wave(8.0 / 64.0, 0.0, i) + 0.8 * wave(0.0, 12.0 / 64.0, i) + 0.6 * wave(20.0 / 64.0, 20.0 / 64.0, i) + 0.5 * wave(-20.0 / 64.0, 6.0 / 64.0, i) + 0.3 * bumpy
        });
        Plane::new(n, n, data.map(|x| x as f32).collect())
    }

    /// Lattice 1, a spot, lattice 2 and a box, none overlapping, with Keep (true) or Remove.
    fn four(keep: [bool; 4]) -> Vec<Object> {
        vec![
            Object::lattice(LatticeKind::Rectangular, [[8.0 / 64.0, 0.0], [0.0, 40.0 / 64.0]], 1, keep[0]),
            Object::spot([20.0 / 64.0, 20.0 / 64.0], keep[1]),
            Object::lattice(LatticeKind::Rectangular, [[0.0, 12.0 / 64.0], [40.0 / 64.0, 0.0]], 1, keep[2]),
            Object::boxed([-23.0 / 64.0, 3.0 / 64.0], [-17.0 / 64.0, 9.0 / 64.0], keep[3]),
        ]
    }

    /// What the filter gave before the switches: Output 0 Keep/Remove, 1 to 4 that lattice alone,
    /// 5 the rest. Its own working, word for word.
    fn old_apply(p: &Plane, list: &[Object], output: usize, shared: f64, soft: f64) -> Vec<f32> {
        let (fw, fh) = (p.w as f64, p.h as f64);
        let lattices: Vec<&Object> = list.iter().filter(|o| matches!(o.shape, Shape::Lattice(_))).collect();
        let chosen: Vec<(&Object, bool)> = match output {
            1..=4 => vec![(lattices[output - 1], true)],
            5 => list.iter().map(|o| (o, false)).collect(),
            _ => list.iter().map(|o| (o, o.on)).collect(),
        };
        let (mut keep, mut remove) = (Vec::new(), Vec::new());
        for (o, k) in chosen {
            let to: &mut Vec<Aperture> = if k { &mut keep } else { &mut remove };
            let r = o.radius_or(shared);
            if o.shape == Shape::Box {
                to.push(Aperture { at: [o.g[0][0] * fw, o.g[0][1] * fh], radius: r, half: Some([o.g[1][0] * fw, o.g[1][1] * fh]), poly: None });
                continue;
            }
            for (_, _, q) in o.spots() {
                to.push(Aperture::disc([q[0] * fw, q[1] * fh], r));
            }
        }
        spectral::bragg_mask(&p.data, p.w, p.h, &keep, &remove, soft, [1.0, 1.0], &Stop::never()).unwrap()
    }

    fn run(p: &Plane, v: &Params) -> Vec<f32> {
        use std::sync::Mutex;
        use std::sync::atomic::AtomicU32;
        let info = ImageInfo { w: p.w, h: p.h, ..Default::default() };
        let (stop, progress, note) = (Stop::never(), AtomicU32::new(0), Mutex::new(None));
        let cx = Cx { info: &info, step: 1.0, stop: &stop, channels: &NoChannels, progress: &progress, note: &note, slow: None, second: None };
        Bragg::default().apply(p, v, &cx).unwrap()
    }

    fn defaults() -> Params {
        Bragg::default().params(&ImageInfo::default()).into_iter().map(|d| d.default).collect()
    }

    #[test]
    fn old_keep_remove_and_output_settings_become_switches_that_give_the_same_image() {
        let img = made_up(64);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // (Keep or Remove for each, old Output, then each one's switch and the rest's.)
        let cases: [([bool; 4], usize, [bool; 4], bool); 7] = [
            // Keep on some: those on, the rest off.
            ([true, false, true, false], 0, [true, false, true, false], false),
            ([true, true, true, true], 0, [true, true, true, true], false),
            ([false, true, false, false], 0, [false, true, false, false], false),
            // Everything on Remove: only the rest on.
            ([false, false, false, false], 0, [false, false, false, false], true),
            // Lattice k: only lattice k on, whatever its Keep or Remove.
            ([true, true, false, true], 2, [false, false, true, false], false),
            ([false, true, true, false], 1, [true, false, false, false], false),
            // The rest: only the rest on.
            ([true, false, true, true], 5, [false, false, false, false], true),
        ];
        for (n, (keep, output, on, rest)) in cases.into_iter().enumerate() {
            let list = four(keep);
            let old = old_apply(&img, &list, output, 4.0, 0.5);
            let mut v = defaults();
            v[OBJECTS] = to_value(&list);
            v[OUTPUT] = Value::Choice(output);
            upgrade(&mut v);
            assert_eq!(v[OUTPUT], Value::Choice(0), "case {n}");
            assert_eq!(objects(&v[OBJECTS]).iter().map(|o| o.on).collect::<Vec<_>>(), on, "case {n}");
            assert_eq!(rest_on(&v[OBJECTS]), rest, "case {n}");
            assert_eq!(bits(&run(&img, &v)), bits(&old), "case {n}: not the image it was");
            // Upgraded once is upgraded: a second time changes nothing.
            let again = v.clone();
            upgrade(&mut v);
            assert_eq!(v, again, "case {n}");
        }
        // The outputs Save's Each output and the Outputs view make are each lattice and the rest
        // as they were.
        let list = four([true, false, true, false]);
        let mut v = defaults();
        v[OBJECTS] = with_rest(&list, false);
        for (output, old) in [(lattice_output(1), 1), (lattice_output(2), 2), (OUTPUT_REST, 5)] {
            v[OUTPUT] = Value::Choice(output);
            assert_eq!(bits(&run(&img, &v)), bits(&old_apply(&img, &list, old, 4.0, 0.5)), "output {output}");
        }
    }

    #[test]
    fn the_switches_add_up_to_the_image() {
        let img = made_up(64);
        let list = four([true; 4]);
        let with = |on: [bool; 4], rest: bool| {
            let mut v = defaults();
            let l: Vec<Object> = list.iter().zip(on).map(|(o, on)| Object { on, ..o.clone() }).collect();
            v[OBJECTS] = with_rest(&l, rest);
            run(&img, &v)
        };
        let mean = (img.data.iter().map(|x| *x as f64).sum::<f64>() / img.data.len() as f64) as f32;
        // Everything on: the image. Nothing on: its mean.
        assert_eq!(with([true; 4], true), img.data.to_vec());
        assert!(with([false; 4], false).iter().all(|x| *x == mean));
        // The rest alone and the apertures alone add up to the image and its mean. (Each aperture
        // on its own doesn't quite add up to them all at once: the border the image is extended
        // by is made from the filter's own result.)
        let worst = with([false; 4], true).iter().zip(with([true; 4], false)).zip(img.data.iter()).map(|((a, b), x)| ((a - mean) + (b - mean) - (x - mean)).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "{worst}");
        // The rest with one lattice on: the image less the other three.
        let a = with([true, false, false, false], true);
        let b = with([false, true, true, true], false);
        let worst = a.iter().zip(&b).zip(img.data.iter()).map(|((a, b), x)| ((a - mean) + (b - mean) - (x - mean)).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "{worst}");
    }

    #[test]
    fn where_an_aperture_on_overlaps_one_off_the_one_on_wins() {
        let img = made_up(64);
        let lattice = Object::lattice(LatticeKind::Rectangular, [[8.0 / 64.0, 0.0], [0.0, 40.0 / 64.0]], 1, true);
        let on_top = Object::spot([8.0 / 64.0, 0.0], false);
        let mut v = defaults();
        v[OBJECTS] = with_rest(std::slice::from_ref(&lattice), false);
        let alone = run(&img, &v);
        v[OBJECTS] = with_rest(&[lattice.clone(), on_top.clone()], false);
        assert_eq!(run(&img, &v), alone);
        // With the rest on, the spot switched off takes away only the soft edge the lattice's
        // aperture fades over, not its wave.
        v[OBJECTS] = with_rest(&[lattice, on_top], true);
        let t = std::f64::consts::TAU;
        let corr = |o: &[f32]| o.iter().enumerate().map(|(i, x)| (*x as f64 - 10.0) * (t * 8.0 / 64.0 * (i % 64) as f64).cos()).sum::<f64>() / (64.0 * 64.0 / 2.0);
        let (kept, whole) = (corr(&run(&img, &v)), corr(&img.data));
        assert!((kept - whole).abs() < 0.02 * whole, "{kept} of {whole}");
    }

    #[test]
    fn a_lattice_s_spots_left_out_are_kept_and_have_no_aperture() {
        let mut hex = Object::lattice(LatticeKind::Hexagonal, [[0.2, 0.0], [0.1, 0.17]], 2, true);
        assert_eq!(hex.spots().len(), 9);
        // A spot and its mirror are one pair, whichever is clicked.
        hex.leave_out(-1, 0);
        hex.leave_out(1, 0);
        hex.leave_out(1, 1);
        hex.leave_out(2, -1);
        hex.leave_out(0, 2);
        assert_eq!(hex.left_out, vec![(1, 0), (1, 1), (2, -1), (0, 2)]);
        assert_eq!((hex.spots().len(), hex.all_spots().len()), (5, 9));
        assert!(!hex.spots().iter().any(|(h, k, _)| (*h, *k) == (1, 0)));
        // Stored and read back, the rest's switch with them; four spots take two groups.
        let list = vec![Object::spot([0.3, 0.1], false), Object { id: 1, ..hex.clone() }, Object { id: 2, ..Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.2]], 1, true) }];
        let v = with_rest(&list, true);
        let Value::Weights(w) = &v else { unreachable!() };
        assert_eq!(w.len(), (1 + 1 + 2 + 1 + 1) * FIELDS);
        assert_eq!(objects(&v), list);
        assert!(rest_on(&v));
        // Kept through the order going down and up, a new basis (Fit), and Duplicate.
        let mut back = objects(&v)[1].clone();
        back.order = 1;
        assert_eq!(back.spots().len(), 2);
        back.order = 2;
        back.g = [[0.21, 0.01], [0.09, 0.18]];
        assert_eq!(back.spots().len(), 5);
        assert_eq!(objects(&flipped(&v))[1].left_out, hex.left_out);
        // Carried to the next image with its lattice, and the rest's switch.
        let mut from = defaults();
        from[OBJECTS] = v.clone();
        let mut to = defaults();
        assert!(Bragg::default().carry(&from, &mut to, &ImageInfo::default()));
        assert_eq!(objects(&to[OBJECTS]), vec![list[1].clone(), list[2].clone()]);
        assert!(rest_on(&to[OBJECTS]));
        // A spot left out of the image's lattice is not in the result.
        let img = made_up(64);
        let mut lattice = Object::lattice(LatticeKind::Rectangular, [[8.0 / 64.0, 0.0], [0.0, 12.0 / 64.0]], 1, true);
        let mut v = defaults();
        let corr = |o: &[f32], fx: f64, fy: f64| {
            let t = std::f64::consts::TAU;
            o.iter().enumerate().map(|(i, x)| (*x as f64 - 10.0) * (t * (fx * (i % 64) as f64 + fy * (i / 64) as f64)).cos()).sum::<f64>() / (64.0 * 64.0 / 2.0)
        };
        v[OBJECTS] = with_rest(std::slice::from_ref(&lattice), false);
        let all = run(&img, &v);
        assert!(corr(&all, 8.0 / 64.0, 0.0) > 0.9 && corr(&all, 0.0, 12.0 / 64.0) > 0.7);
        lattice.leave_out(0, 1);
        v[OBJECTS] = with_rest(std::slice::from_ref(&lattice), false);
        let less = run(&img, &v);
        assert!(corr(&less, 8.0 / 64.0, 0.0) > 0.9 && corr(&less, 0.0, 12.0 / 64.0).abs() < 0.05, "{}", corr(&less, 0.0, 12.0 / 64.0));
    }

    #[test]
    fn outputs_are_the_result_each_lattice_however_many_and_the_rest() {
        let lattice = |f: f64| Object::lattice(LatticeKind::Rectangular, [[f, 0.0], [0.0, f]], 1, true);
        let mut v = defaults();
        v[OBJECTS] = with_rest(&[Object::spot([0.3, 0.0], true)], false);
        assert!(Bragg::default().outputs(&v).is_none());
        v[OBJECTS] = with_rest(&(1..=6).map(|k| lattice(0.05 * k as f64)).collect::<Vec<_>>(), false);
        let o = Bragg::default().outputs(&v).unwrap();
        assert_eq!(o.each.len(), 8);
        assert_eq!(o.each[0], (0, String::new(), "Result".to_string(), String::new()));
        assert_eq!(o.each[6], (lattice_output(6), "_lattice6".to_string(), "Lattice 6".to_string(), "lattice6".to_string()));
        assert_eq!(o.each[7], (OUTPUT_REST, "_rest".to_string(), "The rest".to_string(), String::new()));
        v[OUTPUT] = Value::Choice(lattice_output(5));
        assert_eq!(Bragg::default().summary(&v, &ImageInfo::default()), "lattice 5");
    }

    #[test]
    fn a_lattice_keeps_its_output_key_when_one_before_it_is_deleted() {
        let lattice = |f: f64, id: u32| Object { id, ..Object::lattice(LatticeKind::Rectangular, [[f, 0.0], [0.0, f]], 1, true) };
        let mut list = vec![lattice(0.1, 1), lattice(0.2, 2)];
        assert_eq!(next_id(&list), 3);
        let mut v = defaults();
        v[OBJECTS] = with_rest(&list, false);
        let keys = |v: &Params| Bragg::default().outputs(v).unwrap().each.into_iter().map(|e| (e.1, e.2, e.3)).collect::<Vec<_>>();
        assert_eq!(keys(&v)[1..3], [("_lattice1".to_string(), "Lattice 1".to_string(), "lattice1".to_string()), ("_lattice2".to_string(), "Lattice 2".to_string(), "lattice2".to_string())]);
        list.remove(0);
        v[OBJECTS] = with_rest(&list, false);
        assert_eq!(keys(&v)[1], ("_lattice1".to_string(), "Lattice 1".to_string(), "lattice2".to_string()));
        assert_eq!(next_id(&list), 3);
        // Output 1 is still the first lattice in the list: the one now called Lattice 1.
        assert_eq!(objects(&v[OBJECTS])[0].g[0][0], 0.2);
    }
}
