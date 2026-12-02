//! The graph drawn as boxes and wires on a canvas that pans and zooms. A file's box has an output
//! for each channel; every other box has its inputs down the left and its outputs down the right,
//! and each wire is coloured by what it carries. It draws into the rectangle it is given and
//! hands back what was done to it; the graph is changed by whoever called it. It keeps only the
//! view of each file and the box being dragged.

use std::collections::HashMap;

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Response, Sense, Stroke, StrokeKind, emath::TSTransform, pos2, vec2};
use fsb_engine::graph::{BoxId, FileSpec, Graph, Image, InRef, InputDef, Node, OutRef, OutputDef, Shape, What};
use fsb_engine::layers::Shading;
use fsb_engine::{Colormap, Look, Mode};

use super::draw_eye;
use crate::style::Pal;

/// A box's width, the heights of its title, of a row for an input or output, and of its picture,
/// and the sizes of the text on it.
pub(crate) const BOX_W: f32 = 208.0;
const TITLE_H: f32 = 26.0;
const ROW_H: f32 = 20.0;
const PICTURE_H: f32 = 128.0;
const TITLE_FONT: f32 = 15.0;
const PORT_FONT: f32 = 13.5;
/// The height of the strip along the top of the canvas.
const STRIP_H: f32 = 28.0;
/// How far a pointer can be from a wire and still be on it.
#[cfg_attr(not(test), allow(dead_code))]
const NEAR: f32 = 7.0;
/// The longest a file's name is on its box before the middle of it is left out.
const NAME_MAX: usize = 22;

/// A box's size on the canvas: `size` is 0 for its title only, else it has a row for each of its
/// `inputs` or `outputs` (whichever are more) and its picture.
pub(crate) fn box_size(size: u8, inputs: usize, outputs: usize) -> [f32; 2] {
    if size == 0 {
        return [BOX_W, TITLE_H];
    }
    [BOX_W, TITLE_H + inputs.max(outputs) as f32 * ROW_H + 6.0 + PICTURE_H + 6.0]
}

/// Where the dot of the `row`-th input or output of a box is, for a box at `pos`.
pub(crate) fn port_at(pos: [f32; 2], size: u8, row: usize, output: bool) -> Pos2 {
    let y = if size == 0 { TITLE_H * 0.5 } else { TITLE_H + ROW_H * (row as f32 + 0.5) };
    pos2(pos[0] + if output { BOX_W } else { 0.0 }, pos[1] + y)
}

/// The curve of a wire between two points: it leaves and arrives level.
fn curve(a: Pos2, b: Pos2) -> [Pos2; 4] {
    let dx = ((b.x - a.x).abs() * 0.5).max(40.0);
    [a, a + vec2(dx, 0.0), b - vec2(dx, 0.0), b]
}

fn curve_at(c: &[Pos2; 4], t: f32) -> Pos2 {
    let u = 1.0 - t;
    (c[0].to_vec2() * (u * u * u) + c[1].to_vec2() * (3.0 * u * u * t) + c[2].to_vec2() * (3.0 * u * t * t) + c[3].to_vec2() * (t * t * t)).to_pos2()
}

/// How far a point is from a wire.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn distance_to_wire(a: Pos2, b: Pos2, p: Pos2) -> f32 {
    let c = curve(a, b);
    let mut best = f32::INFINITY;
    let mut last = c[0];
    for i in 1..=24 {
        let q = curve_at(&c, i as f32 / 24.0);
        let (d, v) = (q - last, p - last);
        let t = if d.length_sq() > 0.0 { (v.dot(d) / d.length_sq()).clamp(0.0, 1.0) } else { 0.0 };
        best = best.min((v - d * t).length());
        last = q;
    }
    best
}

/// A wire, whole or dashed.
fn draw_wire(painter: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke, dashed: bool) {
    if dashed {
        let c = curve(a, b);
        let points: Vec<Pos2> = (0..=24).map(|i| curve_at(&c, i as f32 / 24.0)).collect();
        painter.extend(egui::Shape::dashed_line(&points, stroke, 6.0, 4.0));
    } else {
        painter.add(egui::epaint::CubicBezierShape::from_points_stroke(curve(a, b), false, Color32::TRANSPARENT, stroke));
    }
}

/// The pan and zoom that show all of `all` in `view`, at 100 % or smaller.
pub(crate) fn fit_to(all: Rect, view: Rect) -> TSTransform {
    let all = all.expand(30.0);
    let s = (view.width() / all.width()).min(view.height() / all.height()).clamp(0.1, 1.0);
    TSTransform { scaling: s, translation: view.center().to_vec2() - all.center().to_vec2() * s }
}

/// A name cut short: the middle of a long one is left out.
pub(crate) fn short_name(name: &str) -> String {
    let n: Vec<char> = name.chars().collect();
    if n.len() <= NAME_MAX {
        return name.to_string();
    }
    let keep = (NAME_MAX - 1) / 2;
    format!("{}…{}", n[..keep].iter().collect::<String>(), n[n.len() - keep..].iter().collect::<String>())
}

/// What the canvas is shown: the graph of one file with what each output will be, and what is
/// selected and looked at in it.
pub(crate) struct CanvasInput<'a> {
    pub pal: &'a Pal,
    /// The file's key: the canvas keeps its view of each file.
    pub file: u64,
    /// The name on the file's box.
    pub file_name: &'a str,
    pub graph: &'a Graph,
    /// What every output of the graph will be ([`Graph::shapes`]).
    pub shapes: &'a [(OutRef, OutputDef, Shape)],
    /// The boxes that are selected.
    pub selected: &'a [BoxId],
    /// The output the picture shows.
    pub shown: Option<&'a OutRef>,
    /// Why a box could not run, by its number.
    pub errors: &'a HashMap<u64, String>,
    /// A box's settings in a few words, for the tooltip of its title.
    pub summary: &'a dyn Fn(BoxId) -> String,
    /// What the window knows of each box's picture.
    pub looks: &'a HashMap<BoxId, BoxLook>,
    /// The colour map of the image on screen, which the small pictures use.
    pub map: Colormap,
}

/// What the window says of a box's small picture, for a box drawn with its picture.
pub(crate) struct BoxLook {
    /// The output the picture is of.
    pub out: OutRef,
    /// The name the output's full result has now: a picture of another name is out of date.
    pub name: u64,
    /// The box is being worked out: how far, 0 when that isn't known.
    pub working: Option<f32>,
    /// The box runs on Run and has not been run: its picture is its input's.
    pub not_run: bool,
    /// The box has been run and waits its turn: its picture is its input's.
    pub waiting: bool,
}

/// A small picture kept, with the name of the result it is of and the texture made of it.
struct Held {
    name: u64,
    image: Image,
    tex: Option<(Colormap, egui::TextureHandle)>,
}

/// A small picture coloured as the main picture would be: the image's colour map, or the signed
/// map of an output that is centred on zero; limits at the 0.5 and 99.5 per cent points of the
/// picture itself.
fn colour(i: &Image, map: Colormap) -> egui::ColorImage {
    let plane = i.frame(0);
    let mut v: Vec<f32> = plane.data.iter().copied().filter(|x| x.is_finite()).collect();
    v.sort_by(|a, b| a.total_cmp(b));
    let (lo, hi) = (fsb_engine::contrast::percentile(&v, 0.5), fsb_engine::contrast::percentile(&v, 99.5));
    let look = match i.values.look {
        Shading::Image => Look::plain(map, lo, hi),
        Shading::Signed(signed) => Look { map: signed, lo: -lo.abs().max(hi.abs()), hi: lo.abs().max(hi.abs()), gamma: 1.0, mode: Mode::Diverging },
    };
    let mut rgba = vec![0u8; plane.w * plane.h * 4];
    look.rgba_into(&plane.data, &mut rgba);
    egui::ColorImage::from_rgba_unmultiplied([plane.w, plane.h], &rgba)
}

/// What was done on the canvas.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CanvasEvent {
    /// A box was clicked.
    Box(BoxId),
    /// An output's name was clicked.
    Output(OutRef),
    /// A box was dragged to this place.
    Moved(BoxId, [f32; 2]),
    /// The arrow on a box's title: it is now drawn this much (`Node::size`).
    Size(BoxId, u8),
    /// The eye on a box.
    Switch(BoxId, bool),
    /// The × on a box.
    Delete(BoxId),
    /// The Tidy button.
    Tidy,
}

pub(crate) struct CanvasOut {
    pub events: Vec<CanvasEvent>,
    /// The Add button, for the caller to hang its menu on.
    pub add: Option<Response>,
}

/// What is kept of one file's canvas.
struct View {
    to_global: TSTransform,
    /// Show everything, for this many frames: the canvas's area settles over the first few.
    fit_wanted: u8,
    /// The order the boxes are drawn in: the last is on top.
    order: Vec<BoxId>,
}

impl Default for View {
    fn default() -> View {
        View { to_global: TSTransform::IDENTITY, fit_wanted: 3, order: Vec::new() }
    }
}

#[derive(Default)]
pub(crate) struct Canvas {
    views: HashMap<u64, View>,
    /// A box being dragged, and where it is now.
    moving: Option<(BoxId, [f32; 2])>,
    /// What each file's boxes were last laid out for (`laid_for`).
    laid: HashMap<u64, (u64, usize, usize)>,
    /// The small pictures of the file on screen, by output, and which file that is.
    small: HashMap<OutRef, Held>,
    small_file: u64,
}

/// A box, with what drawing it needs.
struct Placed<'a> {
    node: &'a Node,
    inputs: Vec<InputDef>,
    outputs: Vec<&'a (OutRef, OutputDef, Shape)>,
    /// How much of it is drawn: 0 its title only, else with its picture.
    size: u8,
    pos: [f32; 2],
    rect: Rect,
}

impl Placed<'_> {
    fn input_at(&self, row: usize) -> Pos2 {
        port_at(self.pos, self.size, row, false)
    }
    fn output_at(&self, row: usize) -> Pos2 {
        port_at(self.pos, self.size, row, true)
    }
}

/// How many inputs and outputs each box has: what a box's size is worked out from.
pub(crate) fn port_counts(graph: &Graph, shapes: &[(OutRef, OutputDef, Shape)]) -> HashMap<BoxId, (usize, usize)> {
    graph
        .nodes()
        .iter()
        .map(|n| {
            let inputs = match &n.what {
                What::Box(def) => def.inputs().len(),
                What::File(_) => 0,
            };
            (n.id, (inputs, shapes.iter().filter(|s| s.0.node == n.id).count()))
        })
        .collect()
}

impl Canvas {
    /// The file whose filters came to another file by Keep filters shows them where they were.
    pub(crate) fn carry_view(&mut self, from: u64, to: u64) {
        if from == to {
            return;
        }
        if let Some(v) = self.views.get(&from).filter(|v| v.fit_wanted == 0) {
            let view = View { to_global: v.to_global, fit_wanted: 0, order: v.order.clone() };
            self.views.insert(to, view);
        }
    }

    /// Takes in small pictures made for this file. One whose name is the one already held is not
    /// made into a texture again; those of another file are dropped.
    pub(crate) fn keep_small(&mut self, file: u64, got: Vec<(OutRef, u64, Image)>) {
        if self.small_file != file {
            self.small.clear();
            self.small_file = file;
        }
        for (out, name, image) in got {
            if self.small.get(&out).is_none_or(|h| h.name != name) {
                self.small.insert(out, Held { name, image, tex: None });
            }
        }
    }

    /// The name of the result the small picture of this output was made from.
    pub(crate) fn name_of(&self, out: &OutRef) -> Option<u64> {
        self.small.get(out).map(|h| h.name)
    }

    /// Shows everything of the file's graph, as the Fit button does.
    pub(crate) fn fit(&mut self, file: u64) {
        self.views.entry(file).or_default().fit_wanted = 3;
    }

    /// Whether the file's boxes have to be laid out again, from what they were last laid out for.
    pub(crate) fn laid_for(&mut self, file: u64, key: (u64, usize, usize)) -> bool {
        self.laid.insert(file, key) != Some(key)
    }

    /// The boxes of the graph, each with its ports and its place (a box being dragged is where
    /// the pointer has it).
    fn place<'a>(&self, input: &'a CanvasInput) -> Vec<Placed<'a>> {
        input
            .graph
            .nodes()
            .iter()
            .map(|node| {
                let inputs = match &node.what {
                    What::Box(def) => def.inputs(),
                    What::File(_) => Vec::new(),
                };
                let outputs: Vec<&(OutRef, OutputDef, Shape)> = input.shapes.iter().filter(|s| s.0.node == node.id).collect();
                let size = node.size.min(1);
                let pos = self.moving.filter(|m| m.0 == node.id).map_or(node.pos, |m| m.1);
                let rect = Rect::from_min_size(pos2(pos[0], pos[1]), vec2(BOX_W, box_size(size, inputs.len(), outputs.len())[1]));
                Placed { node, inputs, outputs, size, pos, rect }
            })
            .collect()
    }

    /// Draws the graph in `rect`, with the strip of buttons along its top, and says what was done.
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, input: &CanvasInput, rect: Rect) -> CanvasOut {
        let p = *input.pal;
        let mut events = Vec::new();
        ui.allocate_rect(rect, Sense::hover());
        if self.small_file != input.file {
            self.small.clear();
            self.small_file = input.file;
        }
        self.small.retain(|o, _| input.graph.node(o.node).is_some());
        let (strip, area) = (Rect::from_min_size(rect.min, vec2(rect.width(), STRIP_H)), Rect::from_min_max(rect.min + vec2(0.0, STRIP_H), rect.max));
        ui.painter().rect_filled(area, 0.0, p.bgv);
        ui.painter().rect_filled(strip, 0.0, p.bg3);
        ui.painter().line_segment([strip.left_bottom(), strip.right_bottom()], Stroke::new(1.0, p.line));
        crate::dev::note_rect("canvas", area);

        let mut strip_ui = ui.new_child(egui::UiBuilder::new().max_rect(strip.shrink2(vec2(6.0, 0.0))).layout(egui::Layout::left_to_right(egui::Align::Center)));
        let add = strip_ui.small_button("Add");
        crate::dev::note_rect("canvas_add", add.rect);
        let tidy = strip_ui.small_button("Tidy");
        crate::dev::note_rect("canvas_tidy", tidy.rect);
        let fit = strip_ui.small_button("Fit");
        crate::dev::note_rect("canvas_fit", fit.rect);
        if tidy.clicked() {
            events.push(CanvasEvent::Tidy);
        }

        let view = self.views.entry(input.file).or_default();
        if fit.clicked() {
            view.fit_wanted = 3;
        }
        view.order.retain(|id| input.graph.node(*id).is_some());
        for n in input.graph.nodes() {
            if !view.order.contains(&n.id) {
                view.order.push(n.id);
            }
        }
        if view.fit_wanted > 0 && area.width() > 10.0 {
            view.fit_wanted -= 1;
            ui.ctx().request_repaint();
            let all = self.place(input).iter().fold(Rect::NOTHING, |all, b| all.union(b.rect));
            if all.is_finite() {
                self.views.entry(input.file).or_default().to_global = fit_to(all, area);
            }
        }
        let view = self.views.entry(input.file).or_default();

        // A layer of its own, which egui draws through the pan and zoom: a plain drag pans, and
        // so do the middle button and the wheel's zoom.
        let layer = egui::LayerId::new(ui.layer_id().order, ui.scope_id().with(("graph canvas", input.file)));
        ui.ctx().set_sublayer(ui.layer_id(), layer);
        let mut cui = ui.new_child(egui::UiBuilder::new().layer_id(layer).max_rect(Rect::EVERYTHING));
        // What is dragged, clicked and zoomed on is the canvas's area alone, not the strip over it.
        let mut bg = cui.interact(view.to_global.inverse() * area, ui.scope_id().with(("graph canvas background", input.file)), Sense::click_and_drag());
        use egui::containers::DragPanButtons;
        egui::Scene::new().zoom_range(0.1..=2.0).scroll_zooms(true).drag_pan_buttons(DragPanButtons::PRIMARY | DragPanButtons::MIDDLE).register_pan_and_zoom(&cui, &mut bg, &mut view.to_global);
        let to_global = view.to_global;
        let from_global = to_global.inverse();
        let viewport = from_global * area;
        cui.set_clip_rect(from_global * area.intersect(ui.clip_rect()));
        cui.expand_to_include_rect(viewport);
        ui.ctx().set_transform_layer(layer, to_global);
        if bg.double_clicked() {
            view.fit_wanted = 1;
        }
        let painter = cui.painter().clone();
        let base = ui.scope_id().with(("graph canvas", input.file));
        let order = view.order.clone();

        // The boxes' bodies: clicked, or dragged to another place.
        let placed = self.place(input);
        let at = |id: BoxId| placed.iter().find(|b| b.node.id == id);
        let mut raise = None;
        let mut bodies: HashMap<BoxId, Response> = HashMap::new();
        for id in &order {
            let Some(b) = at(*id) else { continue };
            if !viewport.expand(60.0).intersects(b.rect) {
                continue;
            }
            let resp = cui.interact(b.rect, base.with(("box", id.0)), Sense::click_and_drag());
            if resp.drag_started_by(egui::PointerButton::Primary) {
                self.moving = Some((*id, b.node.pos));
                raise = Some(*id);
            }
            if resp.dragged_by(egui::PointerButton::Primary) {
                let d = resp.drag_delta();
                if let Some(m) = self.moving.as_mut().filter(|m| m.0 == *id) {
                    m.1 = [m.1[0] + d.x, m.1[1] + d.y];
                    events.push(CanvasEvent::Moved(*id, m.1));
                }
            }
            if resp.drag_stopped() && self.moving.is_some_and(|m| m.0 == *id) {
                self.moving = None;
            }
            if resp.clicked() {
                events.push(CanvasEvent::Box(*id));
                raise = Some(*id);
            }
            bodies.insert(*id, resp);
        }
        // Where they are drawn: a box just dragged is where the pointer has it now.
        let placed = self.place(input);
        let at = |id: BoxId| placed.iter().find(|b| b.node.id == id);

        // Wires first, under the boxes.
        for w in input.graph.wires() {
            let (Some(from), Some(to)) = (at(w.from.node), at(w.to.node)) else { continue };
            let Some(row) = to.inputs.iter().position(|i| i.key == w.to.input) else { continue };
            let made = from.outputs.iter().position(|o| o.0 == w.from);
            // A wire from an output that is not there, a channel the file lacks: drawn from the
            // box's title, dashed.
            let a = from.output_at(made.unwrap_or(0));
            let a = if made.is_none() { port_at(from.pos, 0, 0, true) } else { a };
            let b = to.input_at(row);
            let kind = made.map_or(to.inputs[row].kind, |m| from.outputs[m].2.kind());
            let (colour, width) = if made.is_some() { (p.kind(kind), 2.0) } else { (p.warn, 2.0) };
            let lit = input.selected.contains(&w.from.node) || input.selected.contains(&w.to.node);
            draw_wire(&painter, a, b, Stroke::new(if lit { width + 1.0 } else { width }, colour), made.is_none());
        }

        // The boxes' pictures made into textures, for those in view.
        for id in &order {
            let Some(look) = input.looks.get(id).filter(|_| at(*id).is_some_and(|b| b.size != 0 && viewport.expand(60.0).intersects(b.rect))) else { continue };
            if let Some(h) = self.small.get_mut(&look.out).filter(|h| h.tex.as_ref().is_none_or(|t| t.0 != input.map)) {
                h.tex = Some((input.map, ui.ctx().load_texture(format!("graph small {}:{}", look.out.node.0, look.out.output), colour(&h.image, input.map), egui::TextureOptions::LINEAR)));
            }
        }

        // The boxes.
        for id in &order {
            let Some(b) = at(*id) else { continue };
            if !viewport.expand(60.0).intersects(b.rect) {
                continue;
            }
            self.draw_box(&cui, &painter, input, b, base, bodies.get(id), to_global, &mut events);
        }
        if let Some(id) = raise {
            let view = self.views.entry(input.file).or_default();
            view.order.retain(|x| *x != id);
            view.order.push(id);
        }
        CanvasOut { events, add: Some(add) }
    }

    /// One box: its frame, title with the arrow, eye and ×, its inputs and outputs, and the
    /// reason it can't run, or that an input has no wire, where its picture goes.
    #[allow(clippy::too_many_arguments)]
    fn draw_box(&self, cui: &egui::Ui, painter: &egui::Painter, input: &CanvasInput, b: &Placed, base: egui::Id, body: Option<&Response>, to_global: TSTransform, events: &mut Vec<CanvasEvent>) {
        let p = *input.pal;
        let (n, r) = (b.node, b.rect);
        let id = n.id;
        let screen = |q: Rect| to_global * q;
        crate::dev::note_rect(format_args!("box:{}", id.0), screen(r));
        let title = Rect::from_min_size(r.min, vec2(BOX_W, TITLE_H));
        let round = 5;
        let selected = input.selected.contains(&id);
        painter.rect_filled(r, round, p.bg2);
        let bar = if b.size == 0 { CornerRadius::same(round) } else { CornerRadius { nw: round, ne: round, sw: 0, se: 0 } };
        painter.rect_filled(title, bar, p.bg3);
        let edge = if selected {
            Stroke::new(2.5, p.accent)
        } else if body.is_some_and(|r| r.hovered()) {
            Stroke::new(1.0, p.text3)
        } else {
            Stroke::new(1.0, p.line2)
        };
        painter.rect_stroke(r, round, edge, StrokeKind::Outside);

        // A thin bar along the foot of the title while the box is being worked out: how far, or
        // a stretch that runs along when that isn't known.
        if let Some(f) = input.looks.get(&id).and_then(|l| l.working) {
            let track = Rect::from_min_max(pos2(r.left() + 4.0, title.bottom() - 3.0), pos2(r.right() - 4.0, title.bottom()));
            painter.rect_filled(track, 0.0, p.line2);
            let width = track.width();
            let (a, z) = if f > 0.0 { (0.0, f.min(1.0)) } else { let t = (cui.input(|i| i.time) as f32 * 0.8).fract(); ((t - 0.25).max(0.0), t) };
            painter.rect_filled(Rect::from_min_max(pos2(track.left() + width * a, track.top()), pos2(track.left() + width * z, track.bottom())), 0.0, p.accent);
            cui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
        }

        // The arrow that steps a box between its title only and its picture.
        let arrow = Rect::from_center_size(pos2(r.left() + 13.0, title.center().y), vec2(20.0, 20.0));
        let step = cui.interact(arrow, base.with(("size", id.0)), Sense::click());
        if step.clicked() {
            events.push(CanvasEvent::Size(id, if n.size == 0 { 1 } else { 0 }));
        }
        let c = arrow.center();
        let points = if b.size == 0 { vec![c + vec2(-3.0, -5.0), c + vec2(4.0, 0.0), c + vec2(-3.0, 5.0)] } else { vec![c + vec2(-5.0, -3.0), c + vec2(5.0, -3.0), c + vec2(0.0, 4.0)] };
        painter.add(egui::Shape::convex_polygon(points, if step.hovered() { p.text } else { p.text2 }, Stroke::NONE));

        // The eye, on a box with a main input, and the ×, on every box but the file's own.
        let is_file = matches!(n.what, What::File(_));
        let has_eye = input.graph.main_in(id).is_some();
        let has_delete = !matches!(n.what, What::File(FileSpec::Follow));
        let mut right = r.right() - 4.0;
        if has_delete {
            let del = Rect::from_center_size(pos2(right - 9.0, title.center().y), vec2(18.0, 18.0));
            let del_r = cui.interact(del, base.with(("delete", id.0)), Sense::click()).on_hover_text("Delete");
            if del_r.hovered() {
                painter.rect_filled(del, 3.0, p.line2);
            }
            painter.text(del.center(), egui::Align2::CENTER_CENTER, "×", egui::FontId::proportional(14.0), if del_r.hovered() { p.text } else { p.text2 });
            if del_r.clicked() {
                events.push(CanvasEvent::Delete(id));
            }
            right = del.left() - 2.0;
        }
        if has_eye {
            let eye = Rect::from_center_size(pos2(right - 11.0, title.center().y), vec2(22.0, 20.0));
            let eye_r = cui.interact(eye, base.with(("eye", id.0)), Sense::click()).on_hover_text(if n.on { "Hide" } else { "Show" });
            draw_eye(painter, eye.center(), n.on, if eye_r.hovered() { p.text } else if n.on { p.text2 } else { p.text3 });
            if eye_r.clicked() {
                events.push(CanvasEvent::Switch(id, !n.on));
            }
            right = eye.left() - 2.0;
        }
        let name = match &n.what {
            What::Box(def) => def.name().to_string(),
            What::File(FileSpec::Follow) => short_name(input.file_name),
            What::File(FileSpec::Fixed(f)) => short_name(&f.path.file_name().map_or_else(String::new, |s| s.to_string_lossy().into_owned())),
        };
        let text_rect = Rect::from_min_max(pos2(r.left() + 26.0, title.top()), pos2(right, title.bottom()));
        painter.with_clip_rect(text_rect.intersect(cui.clip_rect())).text(pos2(r.left() + 26.0, title.center().y), egui::Align2::LEFT_CENTER, name, egui::FontId::proportional(TITLE_FONT), if n.on { p.text } else { p.text3 });
        if let Some(resp) = body.filter(|_| !is_file) {
            if resp.hovered() && cui.input(|i| i.pointer.latest_pos()).is_some_and(|q| title.contains(screen_back(to_global, q))) {
                let summary = (input.summary)(id);
                if !summary.is_empty() {
                    resp.clone().on_hover_text(summary);
                }
            }
        }

        // Inputs down the left, outputs down the right. Boxes showing their title only have the
        // first of each, as a dot on their edge.
        let font = egui::FontId::proportional(PORT_FONT);
        let shown_rows = |count: usize| if b.size == 0 { count.min(1) } else { count };
        let mut unwired = false;
        for (row, port) in b.inputs.iter().enumerate() {
            let wired = !input.graph.wires_into(InRef { node: id, input: port.key }).is_empty();
            unwired |= !wired && !port.optional;
            if row >= shown_rows(b.inputs.len()) {
                continue;
            }
            let at = b.input_at(row);
            crate::dev::note_rect(format_args!("in:{}:{}", id.0, port.key), screen(Rect::from_center_size(at, vec2(18.0, 18.0))));
            painter.circle(at, 4.5, if wired { p.kind(port.kind) } else { p.bg2 }, Stroke::new(1.5, p.kind(port.kind)));
            if b.size != 0 {
                painter.text(at + vec2(9.0, 0.0), egui::Align2::LEFT_CENTER, port.name, font.clone(), p.text);
            }
        }
        for (row, (out, def, shape)) in b.outputs.iter().map(|o| (&o.0, &o.1, &o.2)).enumerate().take(shown_rows(b.outputs.len())) {
            let at = b.output_at(row);
            let hit = if b.size == 0 { Rect::from_center_size(at, vec2(18.0, 18.0)) } else { Rect::from_min_max(pos2(at.x - BOX_W * 0.5, at.y - ROW_H * 0.5), pos2(at.x + 10.0, at.y + ROW_H * 0.5)) };
            crate::dev::note_rect(format_args!("out:{}:{}", id.0, out.output), screen(hit));
            let resp = cui.interact(hit, base.with(("out", id.0, row)), Sense::click());
            if resp.clicked() {
                events.push(CanvasEvent::Output(out.clone()));
            }
            let wired = input.graph.wires().iter().any(|w| w.from == *out);
            let kind = shape.kind();
            painter.circle(at, if resp.hovered() { 6.0 } else { 4.5 }, if wired { p.kind(kind) } else { p.bg2 }, Stroke::new(1.5, p.kind(kind)));
            // A series of frames has a second ring.
            if matches!(shape, Shape::Image { frames, .. } if *frames > 1) {
                painter.circle_stroke(at, 7.5, Stroke::new(1.0, p.kind(kind)));
            }
            if b.size != 0 {
                let lit = input.shown == Some(out);
                painter.text(at - vec2(9.0, 0.0), egui::Align2::RIGHT_CENTER, &def.name, font.clone(), if lit { p.accent } else if resp.hovered() { p.text } else { p.text2 });
            }
        }

        // Where its picture goes: why it could not run, or that something is not wired.
        if b.size != 0 {
            let rows = b.inputs.len().max(b.outputs.len()) as f32;
            let area = Rect::from_min_size(pos2(r.left() + 6.0, r.top() + TITLE_H + rows * ROW_H + 6.0), vec2(BOX_W - 12.0, PICTURE_H));
            painter.rect_filled(area, 3.0, p.bgv);
            let clip = painter.with_clip_rect(area.intersect(cui.clip_rect()));
            if let Some(e) = input.errors.get(&id.0) {
                let g = painter.layout(e.clone(), egui::FontId::proportional(PORT_FONT), p.err, area.width() - 8.0);
                clip.galley(area.min + vec2(4.0, 4.0), g, p.err);
            } else if unwired {
                clip.text(area.center(), egui::Align2::CENTER_CENTER, "Not wired", egui::FontId::proportional(PORT_FONT), p.warn);
            } else if let Some(look) = input.looks.get(&id) {
                let held = self.small.get(&look.out);
                if let Some((tex, held)) = held.and_then(|h| Some((&h.tex.as_ref()?.1, h))) {
                    let size = tex.size_vec2();
                    let fit = (area.width() / size.x).min(area.height() / size.y);
                    // Dimmed when it is of an older result, or is the input of a box not yet run.
                    let tint = if held.name != look.name || look.not_run || look.waiting { Color32::from_gray(110) } else { Color32::WHITE };
                    clip.image(tex.id(), Rect::from_center_size(area.center(), size * fit), Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), tint);
                }
                if look.not_run || look.waiting {
                    clip.text(area.center(), egui::Align2::CENTER_CENTER, if look.waiting { "Waiting" } else { "Not run" }, egui::FontId::proportional(PORT_FONT), p.text);
                }
            }
        }
    }
}

/// A point on the screen as the canvas's own layer has it.
fn screen_back(to_global: TSTransform, q: Pos2) -> Pos2 {
    to_global.inverse() * q
}

/// A small graph to draw in the tests: a file with two channels, a Gaussian and a Median in a line
/// from the first, and a Wiener filter on a branch from it.
#[cfg(test)]
pub(super) mod sample {
    use super::*;
    use fsb_engine::graph::{FileId, OnDisk};
    use fsb_engine::layers::{ImageInfo, Layer, Registry};

    pub(crate) struct Sample {
        pub graph: Graph,
        pub shapes: Vec<(OutRef, OutputDef, Shape)>,
        pub file: BoxId,
        pub gaussian: BoxId,
        pub median: BoxId,
        pub wiener: BoxId,
    }

    pub(crate) fn sample() -> Sample {
        let info = ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() };
        let reg = Registry::builtin();
        let layer = |id: &str| Layer::new(reg.get(id).unwrap(), &info);
        let (mut graph, file) = Graph::of_file(FileSpec::Follow);
        let (gaussian, median, wiener) = (layer("gaussian"), layer("median"), layer("local_wiener"));
        let ids = (BoxId(gaussian.id), BoxId(median.id), BoxId(wiener.id));
        let channel = OutRef::new(file, "HAADF");
        graph.add_chain(channel.clone(), &[gaussian, median]);
        graph.add_chain(channel, &[wiener]);
        let shapes = shapes_of(&graph);
        let counts = port_counts(&graph, &shapes);
        graph.tidy(&|n| box_size(n.size.min(1), counts[&n.id].0, counts[&n.id].1));
        Sample { graph, shapes, file, gaussian: ids.0, median: ids.1, wiener: ids.2 }
    }

    /// What every output of a graph on the sample's file will be.
    pub(crate) fn shapes_of(graph: &Graph) -> Vec<(OutRef, OutputDef, Shape)> {
        let info = ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() };
        let id = FileId { key: 1, path: "a.tif".into(), version: 0 };
        let mut disk = OnDisk::new();
        disk.tell_like(&id, &["HAADF".to_string(), "BF".to_string()], &info, 1);
        graph.shapes(&disk, Some(&id))
    }
}

#[cfg(test)]
mod tests {
    use super::sample::{Sample, sample};
    use super::*;

    #[test]
    fn a_boxes_size_is_its_title_or_its_rows_and_picture() {
        assert_eq!(box_size(0, 3, 2), [BOX_W, TITLE_H]);
        // The rows are as many as the inputs or the outputs, whichever are more.
        let (two, five) = (box_size(1, 2, 1), box_size(1, 2, 5));
        assert_eq!(two[1] - TITLE_H - 6.0 - PICTURE_H - 6.0, 2.0 * ROW_H);
        assert_eq!(five[1] - two[1], 3.0 * ROW_H);
        assert_eq!(box_size(1, 0, 0)[1], TITLE_H + 6.0 + PICTURE_H + 6.0);
    }

    #[test]
    fn a_dot_is_on_its_boxs_edge_in_its_row_or_on_its_title() {
        let pos = [100.0, 50.0];
        assert_eq!(port_at(pos, 1, 0, false), pos2(100.0, 50.0 + TITLE_H + ROW_H * 0.5));
        assert_eq!(port_at(pos, 1, 2, true), pos2(100.0 + BOX_W, 50.0 + TITLE_H + ROW_H * 2.5));
        // With its title only, every dot is on the title.
        assert_eq!(port_at(pos, 0, 3, true), pos2(100.0 + BOX_W, 50.0 + TITLE_H * 0.5));
        assert_eq!(port_at(pos, 0, 0, false), pos2(100.0, 50.0 + TITLE_H * 0.5));
    }

    #[test]
    fn a_point_on_a_wire_is_no_distance_from_it_and_one_off_it_is_how_far() {
        let (a, b) = (pos2(0.0, 0.0), pos2(300.0, 100.0));
        let c = curve(a, b);
        let mid = curve_at(&c, 0.5);
        assert!(distance_to_wire(a, b, mid) < 0.01);
        assert!(distance_to_wire(a, b, a) < 0.01 && distance_to_wire(a, b, b) < 0.01);
        // The curve is level where it leaves, so a point straight above the start is as far as it is high.
        let d = distance_to_wire(a, b, pos2(0.0, -30.0));
        assert!((d - 30.0).abs() < 1.5, "{d}");
        assert!(distance_to_wire(a, b, pos2(150.0, 50.0 + 3.0)) < NEAR, "close to the middle");
        assert!(distance_to_wire(a, b, pos2(150.0, 200.0)) > NEAR * 5.0);
    }

    #[test]
    fn fitting_shows_everything_at_most_whole_size() {
        let view = Rect::from_min_size(pos2(10.0, 20.0), vec2(400.0, 300.0));
        // Too big to fit: smaller. Every corner is inside the view.
        let all = Rect::from_min_size(pos2(0.0, 0.0), vec2(2000.0, 600.0));
        let t = fit_to(all, view);
        assert!(t.scaling < 1.0 && t.scaling >= 0.1);
        for corner in [all.left_top(), all.right_bottom()] {
            assert!(view.contains(t * corner), "{corner:?}");
        }
        // Small: not made larger than it is, and in the middle.
        let small = Rect::from_min_size(pos2(0.0, 0.0), vec2(100.0, 50.0));
        let t = fit_to(small, view);
        assert_eq!(t.scaling, 1.0);
        assert!((t * small.center() - view.center()).length() < 0.01);
        // Very large: no smaller than a tenth.
        assert_eq!(fit_to(Rect::from_min_size(pos2(0.0, 0.0), vec2(50000.0, 50000.0)), view).scaling, 0.1);
    }

    #[test]
    fn a_long_name_loses_its_middle() {
        assert_eq!(short_name("HAADF_0306.dm4"), "HAADF_0306.dm4");
        let long = "STEM HAADF 18.5 Mx 1323 crop512.emd";
        let s = short_name(long);
        assert_eq!(s.chars().count(), NAME_MAX - 1);
        assert!(s.starts_with("STEM HAADF") && s.ends_with("512.emd") && s.contains('…'));
    }

    #[test]
    fn the_view_of_a_file_goes_with_its_filters_to_the_next_only_once_fitted() {
        let mut c = Canvas::default();
        c.views.insert(1, View { to_global: TSTransform { scaling: 0.5, translation: vec2(3.0, 4.0) }, fit_wanted: 0, order: vec![BoxId(7)] });
        c.carry_view(1, 2);
        assert_eq!(c.views[&2].to_global.scaling, 0.5);
        assert_eq!(c.views[&2].fit_wanted, 0);
        // A view still being fitted is not carried: the next file is fitted for itself.
        c.views.insert(3, View::default());
        c.carry_view(3, 4);
        assert!(!c.views.contains_key(&4));
    }

    #[test]
    fn boxes_are_laid_out_again_only_when_what_they_were_laid_out_for_changes() {
        let mut c = Canvas::default();
        assert!(c.laid_for(1, (5, 2, 3)));
        assert!(!c.laid_for(1, (5, 2, 3)));
        assert!(c.laid_for(1, (6, 2, 3)));
        assert!(c.laid_for(2, (6, 2, 3)));
    }

    /// The sample drawn in a window, a frame at a time.
    struct Window {
        ctx: egui::Context,
        canvas: Canvas,
        sample: Sample,
        errors: HashMap<u64, String>,
        looks: HashMap<BoxId, BoxLook>,
    }

    const SCREEN: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(900.0, 600.0));

    impl Window {
        fn new() -> Window {
            let mut w = Window { ctx: egui::Context::default(), canvas: Canvas::default(), sample: sample(), errors: HashMap::new(), looks: HashMap::new() };
            // The first frames fit everything in view.
            for _ in 0..4 {
                w.frame(vec![]);
            }
            w
        }

        fn frame(&mut self, events: Vec<egui::Event>) -> Vec<CanvasEvent> {
            let (canvas, sample, ctx) = (&mut self.canvas, &self.sample, &self.ctx);
            let summary = |_: BoxId| String::new();
            let input = CanvasInput { pal: &crate::style::DARK, file: 1, file_name: "a.tif", graph: &sample.graph, shapes: &sample.shapes, selected: &[], shown: None, errors: &self.errors, summary: &summary, looks: &self.looks, map: Colormap::GREY };
            let mut done = Vec::new();
            let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(SCREEN), events, ..Default::default() }, |ui| {
                done = canvas.show(ui, &input, SCREEN).events;
            });
            out.textures_delta.clear();
            done
        }

        /// Where a point of the canvas is on the screen now.
        fn at(&self, q: Pos2) -> Pos2 {
            self.canvas.views[&1].to_global * q
        }

        fn input(&self) -> CanvasInput<'_> {
            CanvasInput { pal: &crate::style::DARK, file: 1, file_name: "a.tif", graph: &self.sample.graph, shapes: &self.sample.shapes, selected: &[], shown: None, errors: &self.errors, summary: &|_| String::new(), looks: &self.looks, map: Colormap::GREY }
        }

        fn rect_of(&self, id: BoxId) -> Rect {
            self.canvas.place(&self.input()).iter().find(|b| b.node.id == id).unwrap().rect
        }

        /// A press and release at `q` (canvas coordinates): what the release did.
        fn click(&mut self, q: Pos2) -> Vec<CanvasEvent> {
            let at = self.at(q);
            let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
            self.frame(vec![egui::Event::PointerMoved(at)]);
            self.frame(vec![button(true)]);
            let done = self.frame(vec![button(false)]);
            self.frame(vec![]);
            done
        }
    }

    #[test]
    fn every_box_is_drawn_in_view_once_fitted() {
        let w = Window::new();
        let s = &w.sample;
        let view = Rect::from_min_max(pos2(0.0, STRIP_H), SCREEN.max);
        for id in [s.file, s.gaussian, s.median, s.wiener] {
            let r = w.rect_of(id);
            assert!(view.contains(w.at(r.left_top())) && view.contains(w.at(r.right_bottom())), "a box is out of view");
        }
        assert!(w.canvas.views[&1].to_global.scaling <= 1.0);
    }

    #[test]
    fn a_click_on_a_box_is_that_box_and_on_an_outputs_name_that_output() {
        let mut w = Window::new();
        let g = w.rect_of(w.sample.gaussian);
        assert_eq!(w.click(g.center()), vec![CanvasEvent::Box(w.sample.gaussian)]);
        // The first output's name, a little in from the box's right edge.
        let out = port_at(w.sample.graph.node(w.sample.median).unwrap().pos, 1, 0, true);
        assert_eq!(w.click(out - vec2(30.0, 0.0)), vec![CanvasEvent::Output(OutRef::new(w.sample.median, "result"))]);
        // The file's box gives an output for each channel.
        let file_out = port_at(w.sample.graph.node(w.sample.file).unwrap().pos, 1, 1, true);
        assert_eq!(w.click(file_out - vec2(30.0, 0.0)), vec![CanvasEvent::Output(OutRef::new(w.sample.file, "BF"))]);
    }

    #[test]
    fn a_click_on_empty_canvas_is_nothing_and_dragging_it_pans() {
        let mut w = Window::new();
        let empty = w.canvas.views[&1].to_global.inverse() * pos2(860.0, 570.0);
        assert!(w.click(empty).is_empty());
        let before = w.canvas.views[&1].to_global;
        let (a, b) = (w.at(empty), w.at(empty) - vec2(60.0, 40.0));
        let button = |at, pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        w.frame(vec![egui::Event::PointerMoved(a)]);
        w.frame(vec![button(a, true)]);
        for k in 1..=4 {
            let step = a + (b - a) * (k as f32 / 4.0);
            assert!(w.frame(vec![egui::Event::PointerMoved(step)]).is_empty());
        }
        assert!(w.frame(vec![button(b, false)]).is_empty());
        let after = w.canvas.views[&1].to_global;
        assert_eq!(after.scaling, before.scaling);
        assert!(after.translation.x < before.translation.x && after.translation.y < before.translation.y, "{before:?} {after:?}");
    }

    #[test]
    fn dragging_a_box_says_where_it_has_gone_and_draws_it_there() {
        let mut w = Window::new();
        let id = w.sample.median;
        let (r, scale) = (w.rect_of(id), w.canvas.views[&1].to_global.scaling);
        let start = w.at(r.center());
        let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        w.frame(vec![egui::Event::PointerMoved(start)]);
        w.frame(vec![button(start, true)]);
        let mut moved = Vec::new();
        for k in 1..=6 {
            moved.extend(w.frame(vec![egui::Event::PointerMoved(start + vec2(10.0, 5.0) * k as f32)]));
        }
        let Some(CanvasEvent::Moved(who, [x, y])) = moved.last().cloned() else { panic!("{moved:?}") };
        assert_eq!(who, id);
        // To the right and down, by about what the pointer moved, in the canvas's own units.
        let (dx, dy) = (x - r.left(), y - r.top());
        assert!(dx > 20.0 / scale && dx <= 60.0 / scale + 0.01 && dy > 10.0 / scale && dy <= 30.0 / scale + 0.01, "{dx} {dy}");
        // It is drawn there at once, though the graph has not been told.
        assert_eq!(w.canvas.moving.map(|m| m.1), Some([x, y]));
        assert_eq!(w.rect_of(id).left_top(), pos2(x, y));
        // Let go: nothing is in hand.
        w.frame(vec![button(start + vec2(60.0, 30.0), false)]);
        assert!(w.canvas.moving.is_none());
    }

    #[test]
    fn the_arrow_eye_and_cross_on_a_title_say_what_they_are() {
        let mut w = Window::new();
        let id = w.sample.gaussian;
        let r = w.rect_of(id);
        let mid = r.top() + TITLE_H * 0.5;
        // The arrow at the left steps the box to its title only.
        assert_eq!(w.click(pos2(r.left() + 13.0, mid)), vec![CanvasEvent::Size(id, 0)]);
        // The cross at the right; the eye left of it.
        assert_eq!(w.click(pos2(r.right() - 13.0, mid)), vec![CanvasEvent::Delete(id)]);
        assert_eq!(w.click(pos2(r.right() - 35.0, mid)), vec![CanvasEvent::Switch(id, false)]);
        // The file's box has neither an eye nor a cross: a click there is a click on the box.
        let f = w.rect_of(w.sample.file);
        let mid = f.top() + TITLE_H * 0.5;
        assert_eq!(w.click(pos2(f.right() - 13.0, mid)), vec![CanvasEvent::Box(w.sample.file)]);
        assert_eq!(w.click(pos2(f.right() - 35.0, mid)), vec![CanvasEvent::Box(w.sample.file)]);
    }

    #[test]
    fn a_box_with_its_title_only_has_its_first_output_on_the_title() {
        let mut w = Window::new();
        let id = w.sample.gaussian;
        let tall = w.rect_of(id).height();
        w.sample.graph.set_size(id, 0);
        assert_eq!(w.rect_of(id).height(), TITLE_H);
        assert!(tall > TITLE_H);
        w.frame(vec![]);
        let at = port_at(w.sample.graph.node(id).unwrap().pos, 0, 0, true);
        assert_eq!(w.click(at), vec![CanvasEvent::Output(OutRef::new(id, "result"))]);
    }

    #[test]
    fn a_click_on_the_add_button_opens_a_menu_for_the_caller_to_fill() {
        let mut w = Window::new();
        let frame = |w: &mut Window, events: Vec<egui::Event>| {
            let summary = |_: BoxId| String::new();
            let (canvas, sample, ctx) = (&mut w.canvas, &w.sample, &w.ctx);
            let input = CanvasInput { pal: &crate::style::DARK, file: 1, file_name: "a.tif", graph: &sample.graph, shapes: &sample.shapes, selected: &[], shown: None, errors: &w.errors, summary: &summary, looks: &w.looks, map: Colormap::GREY };
            let (mut at, mut menu) = (Pos2::ZERO, false);
            let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(SCREEN), events, ..Default::default() }, |ui| {
                let add = canvas.show(ui, &input, SCREEN).add.unwrap();
                at = add.rect.center();
                menu = egui::Popup::menu(&add).show(|ui| ui.label("a menu")).is_some();
            });
            out.textures_delta.clear();
            (at, menu)
        };
        let (at, open) = frame(&mut w, vec![]);
        assert!(!open);
        let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        frame(&mut w, vec![egui::Event::PointerMoved(at)]);
        frame(&mut w, vec![button(true)]);
        frame(&mut w, vec![button(false)]);
        assert!(frame(&mut w, vec![]).1, "the menu is open after the click");
    }

    #[test]
    fn the_strip_has_an_add_button_and_a_file_has_a_view_of_its_own() {
        let mut w = Window::new();
        let kept = w.canvas.views[&1].to_global;
        let summary = |_: BoxId| String::new();
        let (canvas, sample, ctx) = (&mut w.canvas, &w.sample, &w.ctx);
        let input = CanvasInput { pal: &crate::style::DARK, file: 2, file_name: "b.tif", graph: &sample.graph, shapes: &sample.shapes, selected: &[], shown: None, errors: &w.errors, summary: &summary, looks: &w.looks, map: Colormap::GREY };
        let mut add = false;
        let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(SCREEN), ..Default::default() }, |ui| add = canvas.show(ui, &input, SCREEN).add.is_some());
        out.textures_delta.clear();
        assert!(add);
        assert_eq!(w.canvas.views[&1].to_global, kept);
        assert!(w.canvas.views.contains_key(&2));
    }
}
