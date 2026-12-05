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
    kept: super::basic::Kept<spectral::FourierPrep>,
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
        let kept = if p.w * p.h > super::basic::FOURIER_KEEP_PIXELS { None } else { self.kept.get(p, spectral::FourierPrep::bytes_for(p.w, p.h) as u64, || Ok(spectral::fourier_prepare(&p.data, p.w, p.h, cx.stop)?))? };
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
#[path = "bragg_tests.rs"]
mod tests;
