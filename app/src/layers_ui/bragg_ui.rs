//! Bragg filtering on the FFT of the layer's input: placing apertures by hand, singly or as
//! whole lattices, moving them, and the list of them in the settings bar.
//!
//! On the FFT (the left half of the main area while the layer is selected):
//! - a click snaps an aperture onto the spot under it, or, with Hexagon or Rectangle chosen,
//!   starts a lattice from it (Rectangle takes two clicks); with Box chosen, a drag draws a box;
//!   with Polygon chosen, clicks place its points, and a click on the first point or a
//!   double-click closes it;
//! - dragging an aperture moves it; dragging a lattice's aperture turns and stretches the whole
//!   lattice so that spot follows the pointer; dragging an aperture's rim changes the radius, and
//!   a box's edge its size; a box or polygon is moved by its centre;
//! - right-click on an aperture deletes what it belongs to.
//!
//! Frequencies are in cycles per pixel, as the filter stores them (`fsb_engine::layers::bragg`).

use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Weak};

use fsb_engine::fmt_len;
use fsb_engine::lattice::{FftMap, FftOptions, FitOptions, LatticeKind, Seed, fit_lattice, kind_of_pair, moire, spacing_and_angle};
use fsb_engine::layers::bragg::{self, MAX_ORDER, MAX_POINTS, OBJECTS, Object, RADIUS, Shape};
use fsb_engine::layers::fft_view::FftImage;
use fsb_engine::layers::{ImageInfo, Plane, Stop, Value};
use fsb_engine::measure::Scale;
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Stroke, StrokeKind};

use super::filter_ui::FilterUi;
use super::layer_views::contrast_colours;
use super::rows::OpenLayer;
use crate::App;
use crate::display::Slot;
use crate::fft_pane::{FftView, unit_of};
use crate::overlays::shapes::{self, ShapeKind, outline_colour};

/// How far from a click to look for the spot it means, in screen points.
const SNAP_REACH: f32 = 10.0;
/// A press this close to an aperture's centre, in screen points, picks it up even if it is small.
const HIT: f32 = 7.0;
/// A press this close to an aperture's rim, in screen points, changes its radius.
const RIM: f32 = 4.0;
/// A spot clicked by hand must stand this many times above its background to be snapped to.
const CLICK_RATIO: f64 = 3.0;

/// What a click on the FFT places.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Tool {
    #[default]
    Spot,
    Hexagon,
    Rectangle,
    /// A box drawn on the FFT by dragging.
    Box,
    /// A polygon placed point by point.
    Polygon,
}

impl Tool {
    const ALL: [Tool; 5] = [Tool::Spot, Tool::Hexagon, Tool::Rectangle, Tool::Box, Tool::Polygon];
    fn name(self) -> &'static str {
        match self {
            Tool::Spot => "+ Spot",
            Tool::Hexagon => "+ Hexagon",
            Tool::Rectangle => "+ Rectangle",
            Tool::Box => "+ Box",
            Tool::Polygon => "+ Polygon",
        }
    }
}

/// What a drag on the FFT has hold of.
#[derive(Clone, Copy, Debug)]
enum Grab {
    /// A single spot, held by its image (`sign` -1) or itself.
    Spot { obj: usize, sign: f64 },
    /// A lattice, held by the spot at `at` when the drag began, with the basis it had then.
    Point { obj: usize, at: [f64; 2], basis: [[f64; 2]; 2] },
    /// An aperture's rim, round the spot at `centre`: the object's own size if it has one, or
    /// the shared one.
    Rim { obj: usize, centre: [f64; 2] },
    /// A box's edge (its sides, its top or bottom, or both at a corner), round its centre or its
    /// mirror's at `centre`.
    Edge { obj: usize, centre: [f64; 2], edges: [bool; 2] },
}

/// What a point on the FFT is over.
#[derive(Clone, Copy, Debug)]
struct Hit {
    obj: usize,
    /// The spot's frequency, mirror images included.
    at: [f64; 2],
    sign: f64,
    rim: bool,
}

#[derive(Default)]
pub(crate) struct BraggUi {
    /// The FFT of the layer's input, for snapping, and the image it is of.
    map: Option<(Weak<Vec<f32>>, Arc<FftMap>)>,
    job: Option<(Weak<Vec<f32>>, Receiver<Option<FftMap>>)>,
    /// The image whose FFT couldn't be made (under 16 px a side, or no numbers in it): not tried
    /// again every frame, which started a thread a frame and kept the window redrawing.
    failed: Option<Weak<Vec<f32>>>,
    /// Clicks made before the FFT was ready, with the tool they were made with.
    pending: Vec<([f64; 2], f64, Tool)>,
    pub(crate) tool: Tool,
    /// Rectangle: the first spot.
    first: Option<[f64; 2]>,
    /// Box: the corner the drag began at and the one under the pointer.
    drawing: Option<([f64; 2], [f64; 2])>,
    /// Polygon: the points placed so far.
    poly: Vec<[f64; 2]>,
    grab: Option<Grab>,
    /// A right-click deleted something: the FFT's own menu stays shut this time.
    pub(crate) took_right: bool,
    /// Why the last lattice couldn't be fitted, briefly.
    note: Option<String>,
    /// The Bragg layer and image the unfinished placing (`first`, `drawing`, `poly`) is for.
    owner: Option<(u64, (u64, usize))>,
}

impl BraggUi {
    #[cfg(feature = "dev")]
    pub(crate) fn busy(&self) -> bool {
        self.job.is_some()
    }

    /// Each frame, the Bragg layer selected and its image, if one is: when that changes, a shape
    /// half placed or dragged is given up. A polygon's points or a Rectangle's first spot carried
    /// to the next image, and a box whose drag Esc cut short was finished on reselecting.
    pub(crate) fn follow(&mut self, owner: Option<(u64, (u64, usize))>) {
        if self.owner != owner {
            self.first = None;
            self.drawing = None;
            self.poly.clear();
            self.grab = None;
            self.pending.clear();
            self.owner = owner;
        }
    }
}

/// Cycles per pixel to the screen and back, on one FFT pane.
struct Frame<'a> {
    rect: Rect,
    view: &'a FftView,
    unit: f64,
}

impl Frame<'_> {
    fn to_screen(&self, f: [f64; 2]) -> Pos2 {
        self.view.to_screen(self.rect, [f[0] * self.unit, f[1] * self.unit])
    }
    fn at(&self, q: Pos2) -> [f64; 2] {
        let g = self.view.to_g(self.rect, q);
        [g[0] / self.unit, g[1] / self.unit]
    }
    /// Screen points per cycle per pixel.
    fn per_freq(&self) -> f64 {
        self.unit / self.view.per_point(self.rect)
    }
}

/// Each object's aperture radius in cycles per pixel: its own, or the shared setting, both in FFT
/// bins of the image's width.
fn radii(list: &[Object], vals: &[Value], info: &ImageInfo) -> Vec<f64> {
    list.iter().map(|o| o.radius_or(vals[RADIUS].num()) / info.w.max(1) as f64).collect()
}

/// The shortest basis of the lattice two spots make (Lagrange's reduction), or `None` if they are
/// in one line.
fn reduced(a: [f64; 2], b: [f64; 2]) -> Option<[[f64; 2]; 2]> {
    let len2 = |v: [f64; 2]| v[0] * v[0] + v[1] * v[1];
    let cross = a[0] * b[1] - a[1] * b[0];
    if len2(a) <= 0.0 || len2(b) <= 0.0 || cross.abs() < 0.1 * (len2(a) * len2(b)).sqrt() {
        return None;
    }
    let (mut u, mut v) = if len2(a) <= len2(b) { (a, b) } else { (b, a) };
    for _ in 0..32 {
        let m = ((u[0] * v[0] + u[1] * v[1]) / len2(u)).round();
        v = [v[0] - m * u[0], v[1] - m * u[1]];
        if len2(v) >= len2(u) {
            break;
        }
        std::mem::swap(&mut u, &mut v);
    }
    Some([u, v])
}

/// The angle between two vectors, 0 to 180 degrees.
fn between_deg(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1]).abs().to_degrees()
}

/// A moiré basis that can be a lattice: two vectors of some length, not along one line.
fn moire_usable(mg: [[f64; 2]; 2]) -> bool {
    let cross = mg[0][0] * mg[1][1] - mg[0][1] * mg[1][0];
    let (a, b) = (mg[0][0].hypot(mg[0][1]), mg[1][0].hypot(mg[1][1]));
    a > 1e-6 && b > 1e-6 && cross.abs() > 0.05 * a * b
}

/// The shared aperture radius in cycles per pixel.
fn radius_freq_shared(vals: &[Value], info: &ImageInfo) -> f64 {
    vals[RADIUS].num() / info.w.max(1) as f64
}

/// Every aperture of every object, mirror images included, as (object, frequency, sign).
fn apertures(list: &[Object]) -> Vec<(usize, [f64; 2], f64)> {
    let mut out = Vec::new();
    for (i, o) in list.iter().enumerate() {
        for (_, _, q) in o.spots() {
            out.push((i, q, 1.0));
            out.push((i, [-q[0], -q[1]], -1.0));
        }
    }
    out
}

/// The aperture under `q`, nearest first. `radii` is each object's, in cycles per pixel. A box is
/// held by its centre or its edges, so that spots can still be placed inside it.
fn hit(list: &[Object], f: &Frame, radii: &[f64], q: Pos2) -> Option<Hit> {
    let mut best: Option<(f32, Hit)> = None;
    for (obj, at, sign) in apertures(list) {
        let d = q.distance(f.to_screen(at));
        let (inside, rim) = if list[obj].shape == Shape::Box {
            let e = box_edges(&list[obj], f, at, q);
            (d <= HIT, e[0] || e[1])
        } else if list[obj].shape == Shape::Polygon {
            (d <= HIT, false)
        } else {
            let r = (radii.get(obj).copied().unwrap_or(0.0) * f.per_freq()) as f32;
            (d <= r.max(HIT), r > 2.0 * RIM && (d - r).abs() <= RIM)
        };
        if (inside || rim) && best.is_none_or(|b| d < b.0) {
            best = Some((d, Hit { obj, at, sign, rim }));
        }
    }
    best.map(|b| b.1)
}

/// Which of a box's edges, centred at `at` (itself or its mirror), the screen point `q` is on: its
/// sides, its top or bottom, or both at a corner.
fn box_edges(o: &Object, f: &Frame, at: [f64; 2], q: Pos2) -> [bool; 2] {
    let p = f.to_screen(at);
    let s = f.per_freq() as f32;
    let (hx, hy) = (o.g[1][0] as f32 * s, o.g[1][1] as f32 * s);
    let (dx, dy) = ((q.x - p.x).abs(), (q.y - p.y).abs());
    let within = dx <= hx + RIM && dy <= hy + RIM;
    [within && (dx - hx).abs() <= RIM, within && (dy - hy).abs() <= RIM]
}

/// The basis turned and stretched so that the lattice point `from` lands on `to`.
fn follow(basis: [[f64; 2]; 2], from: [f64; 2], to: [f64; 2]) -> [[f64; 2]; 2] {
    let n = from[0] * from[0] + from[1] * from[1];
    if n <= 0.0 {
        return basis;
    }
    // to / from as complex numbers.
    let (a, b) = ((to[0] * from[0] + to[1] * from[1]) / n, (to[1] * from[0] - to[0] * from[1]) / n);
    let turn = |v: [f64; 2]| [a * v[0] - b * v[1], b * v[0] + a * v[1]];
    [turn(basis[0]), turn(basis[1])]
}

fn rotated(v: [f64; 2], deg: f64) -> [f64; 2] {
    let (s, c) = deg.to_radians().sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

/// A spacing in the image's units: nm when calibrated, pixels otherwise.
fn spacing_text(d_px: f64, info: &ImageInfo) -> String {
    match info.nm_per_px() {
        Some(nm) => fmt_len(d_px * nm, "nm"),
        None => format!("{d_px:.2} px"),
    }
}

/// A polygon of these points can be closed by a click at `q`: on its first point, in screen
/// points.
fn closes_polygon(pts: &[[f64; 2]], f: &Frame, q: Pos2) -> bool {
    pts.len() >= 3 && q.distance(f.to_screen(pts[0])) <= HIT
}

fn shape_name(s: Shape) -> &'static str {
    match s {
        Shape::Spot => "Spot",
        Shape::Lattice(LatticeKind::Hexagonal) => "Hex",
        Shape::Lattice(LatticeKind::Rectangular) => "Rect",
        Shape::Lattice(LatticeKind::Oblique) => "Oblique",
        Shape::Box => "Box",
        Shape::Polygon => "Polygon",
    }
}

/// The smallest turn from lattice `a` to lattice `b`, in degrees, and how much longer `b`'s
/// matching spacing is than `a`'s, in percent.
fn twist_and_mismatch(a: &Object, b: &Object) -> (f64, f64) {
    let g = a.g[0];
    let mut best = (f64::INFINITY, 0.0);
    for (_, _, q) in b.spots().into_iter().take(6) {
        for s in [1.0, -1.0] {
            let v = [s * q[0], s * q[1]];
            let cos = (g[0] * v[0] + g[1] * v[1]) / (g[0].hypot(g[1]) * v[0].hypot(v[1]));
            let ang = cos.clamp(-1.0, 1.0).acos().to_degrees();
            if ang < best.0 {
                best = (ang, (g[0].hypot(g[1]) / v[0].hypot(v[1]) - 1.0) * 100.0);
            }
        }
    }
    best
}

/// A lattice fitted to the FFT from a seed, as a basis, or why not.
fn fitted(map: &FftMap, seed: &Seed, order: i32) -> Result<[[f64; 2]; 2], String> {
    let opts = FitOptions { max_order: order.max(2), min_ratio: 4.0, ..FitOptions::default() };
    fit_lattice(map, seed, &opts).map(|f| [f.g1, f.g2]).map_err(|e| e.reason)
}

/// The window's extras for Bragg filtering.
pub(super) const FILTER_UI: FilterUi = FilterUi { id: "bragg", every_frame: Some(App::bragg_follow), step: Some(App::bragg_step), rows: Some(App::bragg_rows), ..FilterUi::NONE };

impl App {
    /// The selected layer, if it is Bragg filtering.
    fn bragg_open(&self) -> Option<OpenLayer> {
        self.open_layer().filter(|o| o.filter.id() == "bragg")
    }

    /// Each frame: when the Bragg layer selected or its image changes, a shape half placed or
    /// dragged is given up.
    fn bragg_follow(&mut self) {
        let owner = self.bragg_open().map(|o| (o.id, o.k));
        self.layers.extras.bragg.follow(owner);
    }

    /// Each frame: keep the FFT used for snapping up to date, and place clicks that were waiting
    /// for it.
    pub(crate) fn bragg_step(&mut self, ctx: &egui::Context, input: Option<&Plane>) {
        self.layers.extras.bragg.took_right = false;
        let b = &mut self.layers.extras.bragg;
        if let Some((k, rx)) = &b.job {
            match rx.try_recv() {
                Ok(r) => {
                    match r {
                        Some(map) => b.map = Some((k.clone(), Arc::new(map))),
                        None => b.failed = Some(k.clone()),
                    }
                    b.job = None;
                }
                Err(TryRecvError::Disconnected) => {
                    b.failed = Some(k.clone());
                    b.job = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        let Some(input) = input else { return };
        let key = Arc::downgrade(&input.data);
        let current = |k: &Weak<Vec<f32>>| k.ptr_eq(&key);
        if b.map.as_ref().is_some_and(|m| current(&m.0)) {
            let clicks = std::mem::take(&mut b.pending);
            for (at, rho, tool) in clicks {
                self.bragg_place(at, rho, tool);
            }
            return;
        }
        if b.job.as_ref().is_some_and(|j| current(&j.0)) {
            return;
        }
        if b.failed.as_ref().is_some_and(|f| current(f)) {
            b.pending.clear();
            return;
        }
        // Clicks waiting for the old image's FFT no longer apply.
        b.pending.clear();
        b.map = None;
        if b.job.is_some() {
            return;
        }
        let (tx, rx) = channel();
        let (plane, c) = (input.clone(), ctx.clone());
        std::thread::Builder::new()
            .name("bragg fft".into())
            .spawn(move || {
                fsb_engine::background_priority(1);
                let map = FftMap::from_image(&plane.data, plane.w, plane.h, &Scale::pixels(), FftOptions::default(), &Stop::never()).ok();
                let _ = tx.send(map);
                c.request_repaint();
            })
            .ok();
        b.job = Some((key, rx));
    }

    /// Put down what the tool places, at the spot nearest `at` (within `rho` spot half-widths).
    fn bragg_place(&mut self, at: [f64; 2], rho: f64, tool: Tool) {
        let Some(mut o) = self.bragg_open() else { return };
        let Some(map) = self.layers.extras.bragg.map.as_ref().map(|m| m.1.clone()) else {
            self.layers.extras.bragg.pending.push((at, rho, tool));
            return;
        };
        let Some(p) = map.snap(at, rho, CLICK_RATIO) else { return };
        let mut list = bragg::objects(&o.vals[OBJECTS]);
        let b = &mut self.layers.extras.bragg;
        b.note = None;
        let added = match tool {
            // Drawn by dragging, or point by point, instead.
            Tool::Box | Tool::Polygon => None,
            Tool::Spot => Some(Object::spot(p.freq, true)),
            Tool::Hexagon => {
                let g = fitted(&map, &Seed::new(LatticeKind::Hexagonal, vec![p.freq]), 1).unwrap_or_else(|e| {
                    b.note = Some(e);
                    [p.freq, rotated(p.freq, 60.0)]
                });
                Some(Object::lattice(LatticeKind::Hexagonal, g, 1, true))
            }
            Tool::Rectangle => match b.first.take() {
                None => {
                    b.first = Some(p.freq);
                    b.note = Some("Second spot".into());
                    None
                }
                // Any two spots of the lattice not in one line will do: the shortest basis they
                // make is the lattice's own, so 01 and 11 give 01 and 10.
                Some(a) => match reduced(a, p.freq) {
                    None => {
                        b.first = Some(a);
                        b.note = Some("Second spot in line with the first".into());
                        None
                    }
                    Some(r) => {
                        let kind = if (between_deg(r[0], r[1]) - 90.0).abs() < 8.0 { LatticeKind::Rectangular } else { kind_of_pair(r[0], r[1]) };
                        let g = fitted(&map, &Seed::new(kind, vec![r[0], r[1]]), 1).unwrap_or_else(|e| {
                            b.note = Some(e);
                            r
                        });
                        Some(Object::lattice(kind, g, 1, true))
                    }
                },
            },
        };
        if let Some(obj) = added {
            list.push(obj);
            b.tool = Tool::Spot;
            o.vals[OBJECTS] = bragg::to_value(&list);
            self.apply_settings(&o, (true, false, true));
        }
    }

    /// Refit lattice `i` to the FFT from its current basis, up to its order.
    fn bragg_fit(&mut self, o: &mut OpenLayer, i: usize) -> bool {
        let Some(map) = self.layers.extras.bragg.map.as_ref().map(|m| m.1.clone()) else { return false };
        let mut list = bragg::objects(&o.vals[OBJECTS]);
        let Some(obj) = list.get_mut(i) else { return false };
        let Shape::Lattice(kind) = obj.shape else { return false };
        let seed = Seed::indexed(kind, (obj.g[0], (1, 0)), (obj.g[1], (0, 1)));
        match fitted(&map, &seed, obj.order) {
            Ok(g) => {
                obj.g = g;
                self.layers.extras.bragg.note = None;
                o.vals[OBJECTS] = bragg::to_value(&list);
                true
            }
            Err(e) => {
                self.layers.extras.bragg.note = Some(e);
                false
            }
        }
    }

    /// A press, drag, click or right-click on the FFT of the Bragg layer's input. True if it was
    /// used, so that the FFT doesn't pan or take a mark.
    pub(crate) fn bragg_input_fft(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, m: &FftImage, v: &FftView) -> bool {
        let Some(mut o) = self.bragg_open() else { return false };
        let f = Frame { rect, view: v, unit: unit_of(m) };
        let list = bragg::objects(&o.vals[OBJECTS]);
        let r_freq = radii(&list, &o.vals, &o.info);
        let press = ui.input(|i| i.pointer.press_origin());
        let tool = self.layers.extras.bragg.tool;
        if resp.drag_started_by(egui::PointerButton::Primary) {
            let inside = press.filter(|q| rect.contains(*q));
            if let Some((h, q)) = inside.and_then(|q| hit(&list, &f, &r_freq, q).map(|h| (h, q))) {
                let shape = list[h.obj].shape;
                self.layers.extras.bragg.grab = Some(if h.rim && shape == Shape::Box {
                    Grab::Edge { obj: h.obj, centre: h.at, edges: box_edges(&list[h.obj], &f, h.at, q) }
                } else if h.rim {
                    Grab::Rim { obj: h.obj, centre: h.at }
                } else if matches!(shape, Shape::Spot | Shape::Box | Shape::Polygon) {
                    Grab::Spot { obj: h.obj, sign: h.sign }
                } else {
                    Grab::Point { obj: h.obj, at: h.at, basis: list[h.obj].g }
                });
            } else if let Some(q) = inside.filter(|_| tool == Tool::Box) {
                let a = f.at(q);
                self.layers.extras.bragg.drawing = Some((a, a));
            }
        }
        if let Some((a, _)) = self.layers.extras.bragg.drawing {
            let ended = resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down());
            if let Some(q) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.hover_pos())) {
                self.layers.extras.bragg.drawing = Some((a, f.at(q)));
            }
            if ended && let Some((a, b)) = self.layers.extras.bragg.drawing.take() {
                // At least a bin of the FFT each way.
                let (bx, by) = (1.0 / o.info.w.max(1) as f64, 1.0 / o.info.h.max(1) as f64);
                if (a[0] - b[0]).abs() >= bx && (a[1] - b[1]).abs() >= by {
                    let mut list = list.clone();
                    list.push(Object::boxed(a, b, true));
                    o.vals[OBJECTS] = bragg::to_value(&list);
                    self.layers.extras.bragg.tool = Tool::Spot;
                    self.apply_settings(&o, (true, false, true));
                }
            }
            return true;
        }
        if let Some(g) = self.layers.extras.bragg.grab {
            let ended = resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down());
            if let Some(q) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.hover_pos())) {
                let to = f.at(q);
                let mut list = list.clone();
                match g {
                    Grab::Spot { obj, sign } => {
                        if let Some(x) = list.get_mut(obj) {
                            // A polygon's points go with its centre.
                            *x = x.moved_by([sign * to[0] - x.g[0][0], sign * to[1] - x.g[0][1]]);
                        }
                        o.vals[OBJECTS] = bragg::to_value(&list);
                    }
                    Grab::Point { obj, at, basis } => {
                        if let Some(x) = list.get_mut(obj) {
                            x.g = follow(basis, at, to);
                        }
                        o.vals[OBJECTS] = bragg::to_value(&list);
                    }
                    Grab::Rim { obj, centre } => {
                        let d = ((to[0] - centre[0]).hypot(to[1] - centre[1]) * o.info.w as f64).clamp(1.0, 40.0);
                        match list.get_mut(obj).filter(|x| x.radius > 0.0) {
                            Some(x) => {
                                x.radius = d;
                                o.vals[OBJECTS] = bragg::to_value(&list);
                            }
                            None => o.vals[RADIUS] = Value::Num(d),
                        }
                    }
                    Grab::Edge { obj, centre, edges } => {
                        // Half a bin of the FFT at least, so the box never vanishes.
                        let least = [0.5 / o.info.w.max(1) as f64, 0.5 / o.info.h.max(1) as f64];
                        if let Some(x) = list.get_mut(obj) {
                            for k in 0..2 {
                                if edges[k] {
                                    x.g[1][k] = (to[k] - centre[k]).abs().clamp(least[k], 0.5);
                                }
                            }
                        }
                        o.vals[OBJECTS] = bragg::to_value(&list);
                    }
                }
                self.apply_settings(&o, (true, !ended, ended));
            }
            if ended {
                self.layers.extras.bragg.grab = None;
            }
            return true;
        }
        if resp.secondary_clicked() {
            // A polygon being placed: given up.
            if !self.layers.extras.bragg.poly.is_empty() {
                self.layers.extras.bragg.poly.clear();
                self.layers.extras.bragg.took_right = true;
                return true;
            }
            if let Some(h) = resp.interact_pointer_pos().and_then(|q| hit(&list, &f, &r_freq, q)) {
                let mut list = list.clone();
                list.remove(h.obj);
                o.vals[OBJECTS] = bragg::to_value(&list);
                self.apply_settings(&o, (true, false, true));
                self.layers.extras.bragg.took_right = true;
                return true;
            }
            return false;
        }
        if resp.clicked() && tool == Tool::Polygon {
            let Some(q) = resp.interact_pointer_pos() else { return true };
            let b = &mut self.layers.extras.bragg;
            let close = resp.double_clicked() || closes_polygon(&b.poly, &f, q);
            if !close {
                b.poly.push(f.at(q));
            }
            if (close || b.poly.len() >= MAX_POINTS) && b.poly.len() >= 3 {
                let pts = std::mem::take(&mut b.poly);
                if let Some(obj) = Object::polygon(pts, true) {
                    let mut list = list.clone();
                    list.push(obj);
                    o.vals[OBJECTS] = bragg::to_value(&list);
                    self.layers.extras.bragg.tool = Tool::Spot;
                    self.apply_settings(&o, (true, false, true));
                }
            }
            return true;
        }
        if resp.clicked() {
            let Some(q) = resp.interact_pointer_pos() else { return true };
            if hit(&list, &f, &r_freq, q).is_some() {
                return true;
            }
            // Box: drawn by dragging, a click places nothing.
            if tool == Tool::Box {
                return true;
            }
            let rho = self.layers.extras.bragg.map.as_ref().map_or(3.0, |(_, map)| {
                let w = map.spot_width();
                SNAP_REACH as f64 / (w[0].max(w[1]) * f.per_freq()).max(1e-9)
            });
            self.bragg_place(f.at(q), rho.max(1.0), tool);
            return true;
        }
        // Over an aperture, or with Box or Polygon chosen, a press is the start of a drag or a
        // point: don't let it pan.
        press.is_some_and(|q| rect.contains(q) && (matches!(tool, Tool::Box | Tool::Polygon) || hit(&list, &f, &r_freq, q).is_some())) && resp.is_pointer_button_down_on()
    }

    /// The apertures over an FFT, in each object's colour, and the moiré of the first two
    /// lattices.
    pub(crate) fn bragg_draw_fft(&self, ui: &egui::Ui, rect: Rect, m: &FftImage, v: &FftView) {
        let Some(o) = self.bragg_open() else { return };
        let painter = ui.painter_at(rect);
        let f = Frame { rect, view: v, unit: unit_of(m) };
        let list = bragg::objects(&o.vals[OBJECTS]);
        let colours = contrast_colours(self.disp.shown(Slot::Fft), list.len() + 1);
        let rs_all = radii(&list, &o.vals, &o.info);
        let soft = o.vals.get(bragg::SOFT).map_or(0.5, |s| s.num());
        let to_scr = |p: [f64; 2]| f.to_screen(p);
        for (obj, at, sign) in apertures(&list) {
            let c = colours[obj];
            let r = rs_all[obj];
            let mut k = (r * f.per_freq()) as f32 * 0.7;
            if list[obj].shape == Shape::Box {
                let h = list[obj].g[1];
                let corners = |e: f64| [[at[0] - h[0] - e, at[1] - h[1] - e], [at[0] + h[0] + e, at[1] + h[1] + e]];
                shapes::draw(&painter, ShapeKind::Rect, &corners(0.0), &to_scr, c, 1.4, false, false);
                // The soft edge, and the centre it is moved by.
                let [a, b] = corners(r * soft);
                painter.rect_stroke(Rect::from_two_pos(f.to_screen(a), f.to_screen(b)), 0.0, Stroke::new(1.0, c.gamma_multiply(0.45)), StrokeKind::Middle);
                let p = f.to_screen(at);
                for (d0, d1) in [(egui::vec2(-4.0, 0.0), egui::vec2(4.0, 0.0)), (egui::vec2(0.0, -4.0), egui::vec2(0.0, 4.0))] {
                    painter.line_segment([p + d0, p + d1], Stroke::new(1.0, c));
                }
                k = ((h[0].min(h[1]) * f.per_freq()) as f32 * 0.7).max(4.0);
            } else if list[obj].shape == Shape::Polygon {
                // Itself or its mirror, and the centre it is moved by.
                let pts: Vec<[f64; 2]> = list[obj].pts.iter().map(|q| [sign * q[0], sign * q[1]]).collect();
                shapes::draw(&painter, ShapeKind::Polygon, &pts, &to_scr, c, 1.4, false, false);
                let p = f.to_screen(at);
                for (d0, d1) in [(egui::vec2(-4.0, 0.0), egui::vec2(4.0, 0.0)), (egui::vec2(0.0, -4.0), egui::vec2(0.0, 4.0))] {
                    painter.line_segment([p + d0, p + d1], Stroke::new(1.0, c));
                }
                k = 6.0;
            } else {
                shapes::draw(&painter, ShapeKind::Circle, &[at, [at[0] + r, at[1]]], &to_scr, c, 1.4, false, false);
                // The soft edge: where the aperture has faded to nothing.
                let rs = (r * (1.0 + soft) * f.per_freq()) as f32;
                painter.circle_stroke(f.to_screen(at), rs, Stroke::new(1.0, c.gamma_multiply(0.45)));
            }
            if !list[obj].keep {
                // Removed: crossed through.
                let p = f.to_screen(at);
                for (a, b) in [(egui::vec2(-k, -k), egui::vec2(k, k)), (egui::vec2(-k, k), egui::vec2(k, -k))] {
                    painter.line_segment([p + a, p + b], Stroke::new(2.4, outline_colour(c)));
                    painter.line_segment([p + a, p + b], Stroke::new(1.2, c));
                }
            }
        }
        // The moiré of the first two lattices, in the next colour: small crosses.
        let lattices: Vec<&Object> = list.iter().filter(|x| matches!(x.shape, Shape::Lattice(_))).collect();
        if let [a, b, ..] = lattices.as_slice() {
            let mg = moire(a.g, b.g);
            let c = colours[list.len()];
            for hh in -2i32..=2 {
                for k in -2i32..=2 {
                    if (hh, k) == (0, 0) {
                        continue;
                    }
                    let q = [hh as f64 * mg[0][0] + k as f64 * mg[1][0], hh as f64 * mg[0][1] + k as f64 * mg[1][1]];
                    let p = f.to_screen(q);
                    for (d0, d1) in [(egui::vec2(-4.0, 0.0), egui::vec2(4.0, 0.0)), (egui::vec2(0.0, -4.0), egui::vec2(0.0, 4.0))] {
                        painter.line_segment([p + d0, p + d1], Stroke::new(3.0, outline_colour(c)));
                        painter.line_segment([p + d0, p + d1], Stroke::new(1.4, c));
                    }
                }
            }
        }
        // Rectangle: its first spot, waiting for the second.
        if let Some(a) = self.layers.extras.bragg.first {
            painter.circle_stroke(f.to_screen(a), 6.0, Stroke::new(1.4, Color32::WHITE));
        }
        // Box: the one being drawn, and its mirror.
        if let Some((a, b)) = self.layers.extras.bragg.drawing {
            for s in [1.0, -1.0] {
                let (a, b) = ([s * a[0], s * a[1]], [s * b[0], s * b[1]]);
                shapes::draw(&painter, ShapeKind::Rect, &[a, b], &to_scr, Color32::WHITE, 1.4, false, false);
            }
        }
        // Polygon: the points so far and the pointer, and the mirror; the first point ringed once
        // a click on it would close the polygon.
        let poly = &self.layers.extras.bragg.poly;
        if !poly.is_empty() {
            let pointer = ui.input(|i| i.pointer.hover_pos()).filter(|q| rect.contains(*q));
            for s in [1.0, -1.0] {
                let mut pts: Vec<[f64; 2]> = poly.iter().map(|q| [s * q[0], s * q[1]]).collect();
                if let Some(q) = pointer {
                    let a = f.at(q);
                    pts.push([s * a[0], s * a[1]]);
                }
                shapes::draw(&painter, ShapeKind::Polygon, &pts, &to_scr, Color32::WHITE, 1.4, true, false);
            }
            if pointer.is_some_and(|q| closes_polygon(poly, &f, q)) {
                painter.circle_stroke(f.to_screen(poly[0]), HIT, Stroke::new(1.4, Color32::WHITE));
            }
        }
        // Under the pointer: what a click would snap to, or the aperture and its spacing.
        let Some(q) = ui.input(|i| i.pointer.hover_pos()).filter(|q| rect.contains(*q)) else { return };
        let r = radius_freq_shared(&o.vals, &o.info);
        let label = match hit(&list, &f, &rs_all, q) {
            Some(h) => {
                let (d, ang) = spacing_and_angle(h.at);
                Some((f.to_screen(h.at), format!("{}  {:.1}°", spacing_text(d, &o.info), ang)))
            }
            None => self.layers.extras.bragg.map.as_ref().and_then(|(_, map)| {
                let w = map.spot_width();
                let rho = SNAP_REACH as f64 / (w[0].max(w[1]) * f.per_freq()).max(1e-9);
                let p = map.snap(f.at(q), rho.max(1.0), CLICK_RATIO)?;
                let at = f.to_screen(p.freq);
                painter.circle_stroke(at, ((r * f.per_freq()) as f32).max(4.0), Stroke::new(1.0, Color32::WHITE));
                Some((at, format!("{}  {:.1}°", spacing_text(p.d, &o.info), p.angle_deg)))
            }),
        };
        if let Some((at, text)) = label {
            let g = painter.layout_no_wrap(text, egui::FontId::proportional(11.5), Color32::WHITE);
            let pos = at + egui::vec2(12.0, -12.0 - g.size().y);
            painter.rect_filled(Rect::from_min_size(pos - egui::vec2(3.0, 1.0), g.size() + egui::vec2(6.0, 2.0)), 3.0, Color32::from_black_alpha(160));
            painter.galley(pos, g, Color32::WHITE);
        }
    }

    /// The settings bar: one row per object, then the tools. Returns true if the settings changed.
    pub(crate) fn bragg_rows(&mut self, ui: &mut egui::Ui, o: &mut OpenLayer) -> bool {
        let p = self.pal;
        let mut list = bragg::objects(&o.vals[OBJECTS]);
        let colours = contrast_colours(self.disp.shown(Slot::Fft), list.len() + 1);
        let (mut edited, mut remove, mut fit) = (false, None, None);
        let mut fit_all = false;
        let small = |t: String| RichText::new(t).size(12.0);
        // Off with lattices: carried from the last image, waiting for Fit on this one's spots.
        let off = self.layers.stacks.get(&o.k).and_then(|st| st.layers.iter().find(|l| l.id == o.id)).is_some_and(|l| !l.on);
        let fit_button = |t: &str| if off { egui::Button::new(small(t.into()).color(egui::Color32::WHITE)).fill(p.accent) } else { egui::Button::new(small(t.into())) };
        for (i, obj) in list.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                ui.painter().circle_filled(r.center(), 5.0, colours[i]);
                ui.painter().circle_stroke(r.center(), 5.0, Stroke::new(1.0, outline_colour(colours[i])));
                ui.label(small(shape_name(obj.shape).into()).color(p.text));
                let (d, ang) = spacing_and_angle(obj.g[0]);
                ui.label(small(format!("{}  {:.1}°", spacing_text(d, &o.info), ang)).color(p.text2));
                if obj.shape == Shape::Box {
                    // Its size in FFT pixels.
                    let (bw, bh) = (2.0 * obj.g[1][0] * o.info.w as f64, 2.0 * obj.g[1][1] * o.info.h as f64);
                    ui.label(small(format!("{bw:.0} × {bh:.0} px")).color(p.text2));
                } else if obj.shape == Shape::Polygon {
                    ui.label(small(format!("{} points", obj.pts.len())).color(p.text2));
                } else {
                    // Its own aperture size; ↺ goes back to the shared one.
                    let mut r = obj.radius_or(o.vals[RADIUS].num());
                    if ui.add(egui::DragValue::new(&mut r).range(1.0..=40.0).speed(0.05).fixed_decimals(1).prefix("○ ").suffix(" px")).on_hover_text("Aperture radius").changed() {
                        obj.radius = r;
                        edited = true;
                    }
                    if obj.radius > 0.0 && ui.small_button("↺").on_hover_text("Shared aperture").clicked() {
                        obj.radius = 0.0;
                        edited = true;
                    }
                }
                if matches!(obj.shape, Shape::Lattice(_)) {
                    if ui.add_enabled(obj.order > 1, egui::Button::new(small("−".into()))).on_hover_text("Order").clicked() {
                        obj.order -= 1;
                        edited = true;
                    }
                    ui.label(small(format!("{}", obj.order)));
                    if ui.add_enabled(obj.order < MAX_ORDER, egui::Button::new(small("+".into()))).on_hover_text("Order").clicked() {
                        obj.order += 1;
                        edited = true;
                        fit = Some(i);
                    }
                }
                if ui.selectable_label(obj.keep, small("Keep".into())).clicked() && !obj.keep {
                    obj.keep = true;
                    edited = true;
                }
                if ui.selectable_label(!obj.keep, small("Remove".into())).clicked() && obj.keep {
                    obj.keep = false;
                    edited = true;
                }
                if matches!(obj.shape, Shape::Lattice(_)) && ui.add(fit_button("Fit")).clicked() {
                    fit = Some(i);
                }
                if ui.button(small("×".into())).on_hover_text("Delete").clicked() {
                    remove = Some(i);
                }
            });
        }
        if let Some(i) = remove {
            list.remove(i);
            edited = true;
            fit = None;
        }
        if edited {
            o.vals[OBJECTS] = bragg::to_value(&list);
        }
        let mut fitted_now = false;
        if let Some(i) = fit {
            fitted_now = self.bragg_fit(o, i);
        }
        if fit_all {
            for i in 0..bragg::objects(&o.vals[OBJECTS]).len() {
                fitted_now |= self.bragg_fit(o, i);
            }
        }
        edited |= fitted_now;
        // Fitted on this image: the filter goes on.
        if fitted_now && off {
            if let Some(l) = self.layers.stacks.get_mut(&o.k).and_then(|st| st.layers.iter_mut().find(|l| l.id == o.id)) {
                l.on = true;
                self.layers.dirty = true;
            }
        }
        // Two lattices: the turn between them, the difference in spacing and their moiré.
        let lattices: Vec<Object> = list.iter().filter(|x| matches!(x.shape, Shape::Lattice(_))).cloned().collect();
        if let [a, b, ..] = lattices.as_slice() {
            let (twist, mismatch) = twist_and_mismatch(a, b);
            let mg = moire(a.g, b.g);
            let (d, ang) = spacing_and_angle(mg[0]);
            ui.horizontal(|ui| {
                ui.label(small(format!("Twist {twist:.2}°  ·  mismatch {mismatch:+.2} %  ·  moiré {}  {ang:.1}°", spacing_text(d, &o.info))).color(p.text2));
                if ui.add_enabled(moire_usable(mg), egui::Button::new(small("+ Moiré".into()))).clicked() {
                    list.push(Object::lattice(kind_of_pair(mg[0], mg[1]), mg, 1, true));
                    o.vals[OBJECTS] = bragg::to_value(&list);
                    edited = true;
                }
            });
        }
        if let Some(n) = &self.layers.extras.bragg.note {
            ui.label(small(n.clone()).color(p.text3));
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            for t in Tool::ALL {
                let on = self.layers.extras.bragg.tool == t;
                let r = ui.selectable_label(on, small(t.name().into()));
                self.layers.note_rect(&format!("bragg_{}", t.name().trim_start_matches("+ ").to_lowercase()), r.rect);
                if r.clicked() {
                    self.layers.extras.bragg.tool = t;
                    self.layers.extras.bragg.first = None;
                    self.layers.extras.bragg.drawing = None;
                    self.layers.extras.bragg.poly.clear();
                }
            }
            ui.separator();
            if list.iter().filter(|x| matches!(x.shape, Shape::Lattice(_))).count() > 1 && ui.add(fit_button("Fit all")).clicked() {
                fit_all = true;
            }
            if ui.add_enabled(!list.is_empty(), egui::Button::new(small("Duplicate".into()))).clicked() {
                self.bragg_duplicate(o);
            }
            if ui.add_enabled(!list.is_empty(), egui::Button::new(small("Save CSV…".into()))).clicked() {
                // Numbers, with the unit in the heading.
                let (per_px, unit) = o.info.nm_per_px().map_or((1.0, "px"), |nm| (nm, "nm"));
                let rows: Vec<Vec<String>> = list.iter().enumerate().map(|(n, x)| {
                    let (d, ang) = spacing_and_angle(x.g[0]);
                    let (d2, ang2) = spacing_and_angle(x.g[1]);
                    let second = matches!(x.shape, Shape::Lattice(_));
                    vec![(n + 1).to_string(), shape_name(x.shape).into(), (d * per_px).to_string(), ang.to_string(),
                         if second { (d2 * per_px).to_string() } else { String::new() }, if second { ang2.to_string() } else { String::new() },
                         if second { x.order.to_string() } else { String::new() }, if x.keep { "keep".into() } else { "remove".into() }]
                }).collect();
                let (s1, s2) = (format!("spacing 1 ({unit})"), format!("spacing 2 ({unit})"));
                let text = crate::csv_out::csv(&["number", "shape", &s1, "direction 1 (degrees)", &s2, "direction 2 (degrees)", "order", "keep or remove"], &rows);
                self.save_csv("lattices", text);
            }
            if ui.add_enabled(!list.is_empty(), egui::Button::new(small("Clear".into()))).clicked() {
                o.vals[OBJECTS] = Value::Weights(vec![]);
                edited = true;
            }
        });
        edited
    }

    /// A second Bragg layer just above this one, with Keep and Remove swapped: the other half of
    /// a split.
    fn bragg_duplicate(&mut self, o: &OpenLayer) {
        let Some(st) = self.layers.stacks.get_mut(&o.k) else { return };
        let Some(i) = st.index(o.id) else { return };
        let mut copy = fsb_engine::layers::Layer::new(o.filter.clone(), &o.info);
        copy.params = o.vals.clone();
        copy.params[OBJECTS] = bragg::swapped(&o.vals[OBJECTS]);
        let id = st.add(copy);
        st.move_to(id, i + 1);
        self.layers.set_selection(vec![id]);
        self.layers.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lattice_follows_the_point_dragged() {
        let basis = [[0.1, 0.0], [0.05, 0.0866]];
        let from = [0.1, 0.0];
        // Turned by 90 degrees and twice as long.
        let g = follow(basis, from, [0.0, 0.2]);
        assert!((g[0][0]).abs() < 1e-12 && (g[0][1] - 0.2).abs() < 1e-12);
        assert!((g[1][0] + 0.1732).abs() < 1e-9 && (g[1][1] - 0.1).abs() < 1e-9);
        // The angle between the basis vectors is kept.
        let ang = |v: [[f64; 2]; 2]| ((v[0][0] * v[1][0] + v[0][1] * v[1][1]) / (v[0][0].hypot(v[0][1]) * v[1][0].hypot(v[1][1]))).acos();
        assert!((ang(g) - ang(basis)).abs() < 1e-9);
    }

    #[test]
    fn apertures_are_hit_at_their_centre_and_rim() {
        let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(400.0, 400.0));
        // 1 cycle per pixel across the pane: 400 points per cycle per pixel.
        let view = FftView { span: 1.0, centre: [0.0, 0.0] };
        let f = Frame { rect, view: &view, unit: 1.0 };
        let list = [Object::spot([0.25, 0.0], true)];
        let r = 0.05;
        let c = f.to_screen([0.25, 0.0]);
        let centre = hit(&list, &f, &[r], c).unwrap();
        assert!(!centre.rim && centre.sign == 1.0);
        let rim = hit(&list, &f, &[r], c + egui::vec2((r * f.per_freq()) as f32, 0.0)).unwrap();
        assert!(rim.rim);
        // The mirror image is the same spot, held the other way.
        let mirror = hit(&list, &f, &[r], f.to_screen([-0.25, 0.0])).unwrap();
        assert_eq!(mirror.sign, -1.0);
        assert!(hit(&list, &f, &[r], f.to_screen([0.0, 0.2])).is_none());
        // A spot with its own, larger aperture has its rim further out; the other keeps the shared one.
        let info = ImageInfo { w: 100, ..ImageInfo::default() };
        let vals = vec![Value::Num(4.0), Value::Weights(vec![]), Value::Num(0.5)];
        let two = [Object::spot([0.25, 0.0], true), Object { radius: 10.0, ..Object::spot([0.0, 0.25], true) }];
        let rs = radii(&two, &vals, &info);
        assert_eq!(rs, vec![0.04, 0.1]);
        let c2 = f.to_screen([0.0, 0.25]);
        let rim2 = hit(&two, &f, &rs, c2 + egui::vec2((0.1 * f.per_freq()) as f32, 0.0)).unwrap();
        assert!(rim2.rim && rim2.obj == 1);
    }

    #[test]
    fn a_box_is_held_by_its_centre_and_edges_not_its_inside() {
        let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(400.0, 400.0));
        let view = FftView { span: 1.0, centre: [0.0, 0.0] };
        let f = Frame { rect, view: &view, unit: 1.0 };
        // 0.1 by 0.05 cycles a pixel each way of 0.25, 0: 40 by 20 points.
        let list = [Object::boxed([0.15, -0.05], [0.35, 0.05], true)];
        let c = f.to_screen([0.25, 0.0]);
        let s = f.per_freq() as f32;
        let centre = hit(&list, &f, &[0.04], c).unwrap();
        assert!(!centre.rim);
        // Its right side, its top or bottom, and a corner.
        let side = c + egui::vec2(0.1 * s, 0.0);
        assert!(hit(&list, &f, &[0.04], side).unwrap().rim);
        assert_eq!(box_edges(&list[0], &f, [0.25, 0.0], side), [true, false]);
        assert_eq!(box_edges(&list[0], &f, [0.25, 0.0], c + egui::vec2(0.0, 0.05 * s)), [false, true]);
        assert_eq!(box_edges(&list[0], &f, [0.25, 0.0], c + egui::vec2(0.1 * s, 0.05 * s)), [true, true]);
        // Inside, away from the centre and the edges: free for a spot to be placed.
        assert!(hit(&list, &f, &[0.04], c + egui::vec2(0.05 * s, 0.0)).is_none());
        // The mirror is held too, the other way.
        assert_eq!(hit(&list, &f, &[0.04], f.to_screen([-0.25, 0.0])).unwrap().sign, -1.0);
    }

    #[test]
    fn a_shape_half_placed_is_given_up_on_another_layer_or_image() {
        let mut b = BraggUi::default();
        b.follow(Some((5, (1, 0))));
        b.poly = vec![[0.1, 0.1], [0.2, 0.1]];
        b.first = Some([0.1, 0.0]);
        b.follow(Some((5, (1, 0))));
        assert_eq!(b.poly.len(), 2, "the same layer and image keep it");
        b.follow(Some((5, (2, 0))));
        assert!(b.poly.is_empty() && b.first.is_none());
        b.drawing = Some(([0.0, 0.0], [0.1, 0.1]));
        b.follow(None);
        assert!(b.drawing.is_none(), "deselected");
    }

    #[test]
    fn a_polygon_closes_on_its_first_point_and_is_held_by_its_centre() {
        let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(400.0, 400.0));
        let view = FftView { span: 1.0, centre: [0.0, 0.0] };
        let f = Frame { rect, view: &view, unit: 1.0 };
        let pts = vec![[0.1, 0.1], [0.3, 0.1], [0.2, 0.3]];
        assert!(closes_polygon(&pts, &f, f.to_screen([0.1, 0.1]) + egui::vec2(3.0, 0.0)));
        assert!(!closes_polygon(&pts, &f, f.to_screen([0.3, 0.1])));
        assert!(!closes_polygon(&pts[..2], &f, f.to_screen([0.1, 0.1])));
        let list = [Object::polygon(pts, true).unwrap()];
        let c = list[0].g[0];
        assert!(hit(&list, &f, &[0.04], f.to_screen(c)).is_some_and(|h| !h.rim && h.sign == 1.0));
        // Inside, away from its centre: free for a spot.
        assert!(hit(&list, &f, &[0.04], f.to_screen([0.26, 0.12])).is_none());
        assert_eq!(hit(&list, &f, &[0.04], f.to_screen([-c[0], -c[1]])).unwrap().sign, -1.0);
    }

    #[test]
    fn any_two_spots_of_a_rectangle_give_its_own_basis() {
        let (x, y) = ([0.1, 0.0], [0.0, 0.2]);
        let add = |a: [f64; 2], b: [f64; 2]| [a[0] + b[0], a[1] + b[1]];
        // 01 and 11 (y and x + y), or 10 and 21: the basis is x and y, up to sign.
        for (a, b) in [(y, add(x, y)), (x, add(add(x, x), y)), (x, y)] {
            let r = reduced(a, b).unwrap();
            let lens = [r[0][0].hypot(r[0][1]), r[1][0].hypot(r[1][1])];
            assert!((lens[0] - 0.1).abs() < 1e-12 && (lens[1] - 0.2).abs() < 1e-12, "{r:?}");
            assert!((between_deg(r[0], r[1]) - 90.0).abs() < 1e-9);
        }
        // Two spots in one line make no lattice.
        assert!(reduced(x, [0.2, 0.0]).is_none());
    }

    #[test]
    fn a_moire_of_two_twisted_hexagons_is_a_hexagon() {
        let g = |deg: f64, len: f64| [rotated([len, 0.0], deg), rotated([len, 0.0], deg + 60.0)];
        let mg = moire(g(5.0, 0.1), g(8.0, 0.1));
        assert!(moire_usable(mg));
        assert_eq!(kind_of_pair(mg[0], mg[1]), LatticeKind::Hexagonal);
        // The same lattice twice has no moiré.
        assert!(!moire_usable(moire(g(5.0, 0.1), g(5.0, 0.1))));
    }

    #[test]
    fn twist_and_mismatch_between_two_lattices() {
        let g = |deg: f64, len: f64| [rotated([len, 0.0], deg), rotated([len, 0.0], deg + 60.0)];
        let a = Object::lattice(LatticeKind::Hexagonal, g(5.0, 0.1), 1, true);
        let b = Object::lattice(LatticeKind::Hexagonal, g(8.0, 0.102), 1, true);
        let (t, m) = twist_and_mismatch(&a, &b);
        assert!((t - 3.0).abs() < 1e-6, "{t}");
        assert!((m - (0.1 / 0.102 - 1.0) * 100.0).abs() < 1e-6, "{m}");
    }
}
