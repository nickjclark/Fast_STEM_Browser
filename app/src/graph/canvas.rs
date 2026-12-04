//! The graph drawn as boxes and wires on a canvas that pans and zooms. A file's box has an output
//! for each channel; every other box has its inputs down the left and its outputs down the right,
//! and each wire is coloured by what it carries. It draws into the rectangle it is given and
//! hands back what was done to it; the graph is changed by whoever called it. It keeps only the
//! view of each file and the box being dragged.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Response, Sense, Stroke, StrokeKind, emath::TSTransform, pos2, vec2};
use fsb_engine::graph::{BoxId, DataKind, FileSpec, Graph, Image, InRef, InputDef, Node, OutRef, OutputDef, Refused, Shape, What};
use fsb_engine::filters::Shading;
use fsb_engine::{Colormap, Look, Mode};

use super::{OPEN, draw_eye};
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
const NEAR: f32 = 7.0;
/// How far outside a box a wire in hand is still over it.
const AIM: f32 = 12.0;
/// The longest a file's name is on its box before the middle of it is left out.
const NAME_MAX: usize = 22;

/// A box's size on the canvas: `size` is 0 for its title only, else it has a row for each of its
/// `inputs` or `outputs` (whichever are more) and its picture. A box opened out has its settings
/// under that, as tall as they come out when drawn (`Canvas::note_height`).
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

/// What a point is over on a box: a row of its inputs (a Mix's dots counted) or of its outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Over {
    In(usize),
    Out(usize),
}

/// The port of a box that a point is over, for a box of `size` with `inputs` and `outputs` rows,
/// its inputs on its left half and its outputs on its right. A box with its title only has its
/// first of each, anywhere on the title. `free` is the row of the free dot of the box's input that
/// takes many wires: a point on the box's input area, off every row, goes to it.
pub(crate) fn port_over(rect: Rect, size: u8, inputs: usize, outputs: usize, free: Option<usize>, p: Pos2) -> Option<Over> {
    if !rect.expand(AIM).contains(p) {
        return None;
    }
    let input_side = p.x < rect.center().x;
    let count = if input_side { inputs } else { outputs };
    let row = if size == 0 { 0 } else { ((p.y - rect.top() - TITLE_H) / ROW_H).floor() as isize };
    let on_row = row >= 0 && (row as usize) < count;
    match (input_side, on_row) {
        (true, true) => Some(Over::In(row as usize)),
        (false, true) => Some(Over::Out(row as usize)),
        (true, false) => free.filter(|_| rect.contains(p)).map(Over::In),
        (false, false) => None,
    }
}

/// One dot down the left of a box: the `place`-th wire into input `def`, or the dot with none.
struct Slot {
    def: usize,
    place: usize,
    wired: bool,
}

/// The dots of a box's inputs: one for each, wired or not, and for an input that takes many wires
/// one for each wire and a free one after them.
fn input_slots(graph: &Graph, node: BoxId, inputs: &[InputDef]) -> Vec<Slot> {
    let mut slots = Vec::new();
    for (def, input) in inputs.iter().enumerate() {
        let wires = graph.wires_into(InRef { node, input: input.key }).len();
        let count = if input.many { wires + 1 } else { wires.max(1) };
        slots.extend((0..count).map(|place| Slot { def, place, wired: place < wires }));
    }
    slots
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
    /// The boxes that are selected: the one the picture is of, or the file's.
    pub selected: &'a [BoxId],
    /// The others, when several are selected together: drawn with a thinner outline.
    pub also: &'a [BoxId],
    /// The second box picked with Ctrl for a comparison with the selected one, if there is one.
    pub second: Option<&'a OutRef>,
    /// The third and fourth, picked with Ctrl.
    pub more: &'a [OutRef],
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
    /// The strip's button for the canvas's window: None where there is no window to move to, else
    /// whether the canvas is in it (the button then docks it).
    pub window: Option<bool>,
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
    stats: Option<Arc<super::controls::SmallStats>>,
    tex: Option<(Colormap, egui::TextureHandle)>,
    /// A colour picture's own bytes, which `image` then holds the brightness of.
    colour: Option<Arc<fsb_engine::graph::Rgba>>,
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
    /// A box was clicked with Ctrl: the second of two compared.
    SecondBox(BoxId),
    /// An output's name was clicked with Ctrl: the second of two compared.
    SecondOutput(OutRef),
    /// Add Compare, from the menu of a box while two are compared.
    AddCompare,
    /// Find file…, from the menu of a second file's box or a Noise2Void box that says its file is not found.
    FindFile(BoxId),
    /// A box was dragged to this place.
    Moved(BoxId, [f32; 2]),
    /// Selected boxes were dragged together: each is now at its place.
    MovedAll(Vec<(BoxId, [f32; 2])>),
    /// A box was clicked with Shift: it joins the boxes selected, or leaves them.
    AddBox(BoxId),
    /// A rectangle was dragged over these boxes, the one drawn last the last of them.
    Boxes(Vec<BoxId>),
    /// Ctrl+C: copy the selected boxes.
    Copy,
    /// Ctrl+V: paste the boxes copied, with their top left here (canvas coordinates) if the pointer is.
    Paste(Option<[f32; 2]>),
    /// Ctrl+D: copy and paste the selected boxes a little down and right of where they are.
    Duplicate,
    /// The arrow on a box's title, or Smaller and Larger: it is now drawn this much (`Node::size`).
    Size(BoxId, u8),
    /// A box's settings take this much more height than they did (less if negative): the boxes
    /// under it in its column move by as much.
    Grew(BoxId, f32),
    /// The eye on a box.
    Switch(BoxId, bool),
    /// The × on a box.
    Delete(BoxId),
    /// The Tidy button.
    Tidy,
    /// The Window or Dock button: the canvas goes to a window of its own, or back to the panel.
    Window,
    /// A wire was let go on an input: from this output, which carries `kind`, to the input. A wire
    /// picked up by its input end that was dropped on another input says which it was (`was`: the
    /// input and the place among its wires), and that one goes.
    Connect { from: OutRef, kind: DataKind, to: InRef, was: Option<(InRef, usize)> },
    /// The `place`-th wire into an input was cut.
    Disconnect(InRef, usize),
    /// Every wire from an output was cut.
    DisconnectOutput(OutRef),
    /// The `place`-th wire into an input that takes many was dragged to another place among them.
    Reorder(InRef, usize, usize),
    /// A box with no wires was let go on the `place`-th wire into an input: it goes in the wire.
    PutOn(BoxId, InRef, usize),
}

/// The Add menu on the canvas while it is open: where it is on screen, where on the canvas a
/// box chosen from it goes, the output a wire dropped on empty canvas came from (the box is
/// wired from it), and what is typed in its search line.
#[derive(Default)]
pub(crate) struct AddMenu {
    pub screen: Pos2,
    pub at: [f32; 2],
    pub from: Option<(OutRef, DataKind)>,
    pub search: String,
    /// The search line takes the keyboard when the menu opens.
    pub fresh: bool,
}

/// Where a box goes so that its first input is at `at`.
pub(crate) fn pos_for_input(at: [f32; 2]) -> [f32; 2] {
    [at[0], at[1] - TITLE_H - ROW_H * 0.5]
}

/// Whether a box with no wires can go in a wire that carries `kind`: it has a main input and a
/// first output of that kind.
fn goes_in_wire(graph: &Graph, id: BoxId, kind: DataKind) -> bool {
    let Some(node) = graph.node(id) else { return false };
    let What::Box(def) = &node.what else { return false };
    if graph.wires().iter().any(|w| w.from.node == id || w.to.node == id) {
        return false;
    }
    let inputs = def.inputs();
    let Some(main) = def.follows().and_then(|f| inputs.get(f)) else { return false };
    main.kind == kind && def.outputs(&node.v, &vec![Vec::new(); inputs.len()]).first().is_some_and(|o| o.kind == kind)
}

/// What a click on a box says: Ctrl picks it to show beside the one selected, Shift adds it to the
/// boxes selected.
fn clicked_box(keys: egui::Modifiers, id: BoxId) -> CanvasEvent {
    if keys.command {
        CanvasEvent::SecondBox(id)
    } else if keys.shift {
        CanvasEvent::AddBox(id)
    } else {
        CanvasEvent::Box(id)
    }
}

/// A wire in hand.
#[derive(Clone, Debug)]
enum Hand {
    /// A new wire from an output.
    FromOut { from: OutRef, kind: DataKind },
    /// A new wire from an input, back to an output.
    FromIn { to: InRef },
    /// A wire picked up by its input end: it came from `from` and was the `place`-th wire into `was`.
    Held { from: OutRef, kind: DataKind, was: InRef, place: usize },
}

/// What a wire in hand is over: the box, the port on it if any, and whether the wire would go.
struct Aim {
    node: BoxId,
    over: Option<Over>,
    verdict: Option<Result<(), Refused>>,
}

/// What the ports of the boxes drawn this frame say was done on them.
#[derive(Default)]
struct Gestures {
    start: Option<Hand>,
}

pub(crate) struct CanvasOut {
    pub events: Vec<CanvasEvent>,
    /// The boxes opened out in view, whose settings the caller draws.
    pub opened: Vec<Opened>,
    /// The Add button, for the caller to hang its menu on.
    pub add: Option<Response>,
}

/// A box opened out, for the caller to draw its settings in: where, in the canvas's own layer.
pub(crate) struct Opened {
    pub id: BoxId,
    /// The room for them, as wide as the box and with no end below.
    pub space: Rect,
    pub clip: Rect,
    pub layer: egui::LayerId,
}

/// What is kept of one file's canvas.
struct View {
    to_global: TSTransform,
    /// How tall the settings of each box opened out came to when last drawn.
    heights: HashMap<BoxId, f32>,
    /// How much of those heights the boxes under each have been moved down for.
    applied: HashMap<BoxId, f32>,
    /// Show everything, for this many frames: the canvas's area settles over the first few.
    fit_wanted: u8,
    /// The order the boxes are drawn in: the last is on top.
    order: Vec<BoxId>,
}

impl Default for View {
    fn default() -> View {
        View { to_global: TSTransform::IDENTITY, heights: HashMap::new(), applied: HashMap::new(), fit_wanted: 3, order: Vec::new() }
    }
}

#[derive(Default)]
pub(crate) struct Canvas {
    views: HashMap<u64, View>,
    /// A box being dragged, and where it is now.
    moving: Option<(BoxId, [f32; 2])>,
    /// The other selected boxes dragged with it, and where each is now.
    moving_with: Vec<(BoxId, [f32; 2])>,
    /// A rectangle being dragged on empty canvas with Shift: where it began and where it is now.
    band: Option<(Pos2, Pos2)>,
    /// What each file's boxes were last laid out for (`laid_for`).
    laid: HashMap<u64, (u64, usize, usize)>,
    /// The small pictures of the file on screen, by output, and which file that is.
    small: HashMap<OutRef, Held>,
    small_file: u64,
    /// A wire being dragged.
    hand: Option<Hand>,
    /// The wire clicked: the input it goes into and its place among the wires into it.
    wire: Option<(InRef, usize)>,
    /// Why the wire in hand would be refused, as drawn beside the pointer.
    reason: Option<String>,
    /// The Add menu, while it is open.
    menu: Option<AddMenu>,
    /// The search line of the strip's Add menu.
    strip: AddMenu,
    /// The wire a box being dragged would go in if it were let go now: the input and the place.
    drop_on: Option<(InRef, usize)>,
    /// Where the canvas was drawn last, and in which frame: what a tile from the browser is let go on.
    seen: Option<(Rect, u64)>,
    /// A tile from the browser is over the canvas here, as of this frame.
    dropping: Option<(Pos2, u64)>,
    /// A message in the strip and the time it was said.
    notice: Option<(String, f64)>,
}

/// A box, with what drawing it needs.
struct Placed<'a> {
    node: &'a Node,
    inputs: Vec<InputDef>,
    /// The dots down its left, in order.
    slots: Vec<Slot>,
    outputs: Vec<&'a (OutRef, OutputDef, Shape)>,
    /// How much of it is drawn: 0 its title only, else with its picture.
    size: u8,
    /// Opened out: its settings are under its picture.
    open: bool,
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
    /// The input the dot in this row is of.
    fn in_ref(&self, row: usize) -> InRef {
        InRef { node: self.node.id, input: self.inputs[self.slots[row].def].key }
    }
    /// The row of the dot of the `place`-th wire into an input.
    fn row_of(&self, to: InRef, place: usize) -> Option<usize> {
        self.slots.iter().position(|s| s.place == place && self.inputs[s.def].key == to.input)
    }
    /// The row of the free dot of the first input that takes many wires.
    fn free_row(&self) -> Option<usize> {
        let def = self.inputs.iter().position(|i| i.many)?;
        self.slots.iter().rposition(|s| s.def == def)
    }
    fn over(&self, p: Pos2) -> Option<Over> {
        port_over(self.rect, self.size, self.slots.len(), self.outputs.len(), self.free_row(), p)
    }
    /// Where the wire from an output leaves: its dot, or for one the box no longer has, the title.
    fn leaves_at(&self, from: &OutRef) -> (Pos2, bool) {
        match self.outputs.iter().position(|o| o.0 == *from) {
            Some(row) => (self.output_at(row), true),
            None => (port_at(self.pos, 0, 0, true), false),
        }
    }
}

/// How many inputs and outputs each box has: what a box's size is worked out from.
pub(crate) fn port_counts(graph: &Graph, shapes: &[(OutRef, OutputDef, Shape)]) -> HashMap<BoxId, (usize, usize)> {
    graph
        .nodes()
        .iter()
        .map(|n| {
            let inputs = match &n.what {
                What::Box(def) => input_slots(graph, n.id, &def.inputs()).len(),
                What::File(_) => 0,
            };
            (n.id, (inputs, shapes.iter().filter(|s| s.0.node == n.id).count()))
        })
        .collect()
}

fn at_box<'a, 'b>(placed: &'b [Placed<'a>], id: BoxId) -> Option<&'b Placed<'a>> {
    placed.iter().find(|b| b.node.id == id)
}

/// A wire as it is drawn: the `place`-th into an input, from where it leaves to its dot.
struct WireView {
    from: OutRef,
    to: InRef,
    place: usize,
    a: Pos2,
    b: Pos2,
    kind: DataKind,
    /// Its output is not there: it is drawn dashed from its box's title.
    dead: bool,
}

fn wire_views(placed: &[Placed], input: &CanvasInput) -> Vec<WireView> {
    let at = |id: BoxId| placed.iter().find(|b| b.node.id == id);
    let mut seen: HashMap<InRef, usize> = HashMap::new();
    let mut views = Vec::new();
    for w in input.graph.wires() {
        let place = {
            let n = seen.entry(w.to).or_default();
            *n += 1;
            *n - 1
        };
        let (Some(from), Some(to)) = (at(w.from.node), at(w.to.node)) else { continue };
        let Some(row) = to.row_of(w.to, place) else { continue };
        let (a, made) = from.leaves_at(&w.from);
        let kind = from.outputs.iter().find(|o| o.0 == w.from).map_or(to.inputs[to.slots[row].def].kind, |o| o.2.kind());
        views.push(WireView { from: w.from.clone(), to: w.to, place, a, b: to.input_at(row), kind, dead: !made });
    }
    views
}

/// What a wire in hand is over at `p`: the topmost box there, and whether the wire would go in.
fn aim_at(hand: &Hand, placed: &[Placed], order: &[BoxId], graph: &Graph, p: Pos2) -> Option<Aim> {
    for id in order.iter().rev() {
        let Some(b) = placed.iter().find(|b| b.node.id == *id) else { continue };
        if !b.rect.expand(AIM).contains(p) {
            continue;
        }
        let over = b.over(p);
        let verdict = match (hand, over) {
            (Hand::FromOut { from, kind } | Hand::Held { from, kind, .. }, Some(Over::In(row))) => {
                let to = b.in_ref(row);
                Some(match hand {
                    Hand::Held { was, .. } if *was == to => Ok(()),
                    _ => graph.can_connect(from, *kind, to),
                })
            }
            (Hand::FromIn { to }, Some(Over::Out(row))) => {
                let out = b.outputs[row];
                Some(graph.can_connect(&out.0, out.2.kind(), *to))
            }
            _ => None,
        };
        return Some(Aim { node: *id, over, verdict });
    }
    None
}

/// What letting go of a wire does. A wire picked up and let go over empty canvas inside the canvas
/// is cut; one let go on a box but not on a port, or on an input it cannot go into, does nothing.
fn let_go(hand: &Hand, aim: Option<&Aim>, placed: &[Placed], inside: bool, graph: &Graph) -> Option<CanvasEvent> {
    let b = aim.and_then(|a| placed.iter().find(|b| b.node.id == a.node));
    let over = aim.and_then(|a| a.over);
    let fits = aim.is_some_and(|a| matches!(a.verdict, Some(Ok(()))));
    match (hand, b, over) {
        (Hand::FromOut { from, kind }, Some(b), Some(Over::In(row))) if fits => Some(CanvasEvent::Connect { from: from.clone(), kind: *kind, to: b.in_ref(row), was: None }),
        (Hand::FromIn { to }, Some(b), Some(Over::Out(row))) if fits => {
            let out = b.outputs[row];
            Some(CanvasEvent::Connect { from: out.0.clone(), kind: out.2.kind(), to: *to, was: None })
        }
        (Hand::Held { from, kind, was, place }, Some(b), Some(Over::In(row))) if fits => {
            let to = b.in_ref(row);
            if to == *was {
                // Among the dots of its own input: it moves to the one it is let go on.
                let slot = &b.slots[row];
                let new = slot.place.min(graph.wires_into(to).len().saturating_sub(1));
                (b.inputs[slot.def].many && new != *place).then_some(CanvasEvent::Reorder(to, *place, new))
            } else {
                Some(CanvasEvent::Connect { from: from.clone(), kind: *kind, to, was: Some((*was, *place)) })
            }
        }
        (Hand::Held { was, place, .. }, None, _) if inside => Some(CanvasEvent::Disconnect(*was, *place)),
        _ => None,
    }
}

impl Canvas {
    /// The Add menu is open (for the scripted checks).
    #[cfg(feature = "dev")]
    pub(crate) fn menu_open(&self) -> bool {
        self.menu.is_some()
    }
    /// The search line of the strip's Add menu, taken while the caller draws the menu; put back
    /// with `put_strip`.
    pub(crate) fn take_strip(&mut self) -> AddMenu {
        std::mem::take(&mut self.strip)
    }
    pub(crate) fn put_strip(&mut self, strip: AddMenu) {
        self.strip = strip;
    }
    /// Takes the Add menu while the caller draws it; `put_menu` gives it back.
    pub(crate) fn take_menu(&mut self) -> Option<AddMenu> {
        self.menu.take()
    }
    pub(crate) fn put_menu(&mut self, menu: AddMenu) {
        self.menu = Some(menu);
    }
    /// The wire a box being dragged would go in (for the scripted checks).
    #[cfg(feature = "dev")]
    pub(crate) fn drop_target(&self) -> Option<(InRef, usize)> {
        self.drop_on
    }

    /// Whether the point (on screen) is over the canvas as it was drawn in the last frame or this one.
    pub(crate) fn is_over(&self, ctx: &egui::Context, p: Pos2) -> bool {
        let now = super::frame_nr(ctx);
        self.seen.is_some_and(|(r, frame)| frame + 1 >= now && r.contains(p))
    }

    /// A tile from the browser is over the canvas at this point: a mark shows where it would go.
    pub(crate) fn drop_over(&mut self, ctx: &egui::Context, p: Pos2) {
        self.dropping = Some((p, super::frame_nr(ctx)));
        ctx.request_repaint();
    }

    /// A point on the screen, as a place on the canvas of the file's view.
    pub(crate) fn place_of(&self, file: u64, p: Pos2) -> Option<[f32; 2]> {
        let q = self.views.get(&file)?.to_global.inverse() * p;
        Some([q.x, q.y])
    }

    /// Says something in the strip for a few seconds.
    pub(crate) fn say(&mut self, ctx: &egui::Context, what: &str) {
        self.notice = Some((what.to_string(), ctx.input(|i| i.time)));
        ctx.request_repaint();
    }

    /// The message in the strip (for the checks).
    #[cfg(test)]
    pub(crate) fn said(&self) -> Option<&str> {
        self.notice.as_ref().map(|n| n.0.as_str())
    }

    /// What is being dragged on the canvas is let go of, with nothing written to the graph: a box
    /// moved, a rectangle, a wire in hand, the Add menu.
    pub(crate) fn drop_drag(&mut self) {
        self.moving = None;
        self.moving_with.clear();
        self.band = None;
        self.hand = None;
        self.wire = None;
        self.reason = None;
        self.menu = None;
        self.drop_on = None;
        self.dropping = None;
    }

    /// A wire is in hand.
    pub(crate) fn wire_in_hand(&self) -> bool {
        self.hand.is_some()
    }

    /// Why the wire in hand would be refused, as drawn beside the pointer (for the scripted checks).
    #[cfg(feature = "dev")]
    pub(crate) fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// The scale and the place of a file's view (for the scripted checks).
    #[cfg(feature = "dev")]
    pub(crate) fn view_of(&self, file: u64) -> Option<[f32; 3]> {
        self.views.get(&file).map(|v| [v.to_global.scaling, v.to_global.translation.x, v.to_global.translation.y])
    }

    /// The file whose filters came to another file by Keep filters shows them where they were.
    pub(crate) fn carry_view(&mut self, from: u64, to: u64) {
        if from == to {
            return;
        }
        // The boxes go with the places they were moved to, so with what they were moved for.
        let kept = self.views.get(&from).map(|v| (v.heights.clone(), v.applied.clone()));
        if let Some(v) = self.views.get(&from).filter(|v| v.fit_wanted == 0) {
            let (heights, applied) = kept.unwrap_or_default();
            let view = View { to_global: v.to_global, heights, applied, fit_wanted: 0, order: v.order.clone() };
            self.views.insert(to, view);
        } else if let Some((heights, applied)) = kept.filter(|k| !k.0.is_empty() || !k.1.is_empty()) {
            let view = self.views.entry(to).or_default();
            view.heights = heights;
            view.applied = applied;
        }
    }

    /// How tall the settings of the box opened out are, as drawn; whether that is not what it was.
    pub(crate) fn note_height(&mut self, file: u64, id: BoxId, h: f32) -> bool {
        let old = self.views.entry(file).or_default().heights.insert(id, h);
        old.is_none_or(|o| (o - h).abs() > 0.5)
    }

    /// The height of each box opened out in the file, for laying the boxes out.
    pub(crate) fn heights(&self, file: u64) -> HashMap<BoxId, f32> {
        self.views.get(&file).map_or_else(HashMap::new, |v| v.heights.clone())
    }

    /// A small picture of this output is held.
    #[cfg(feature = "dev")]
    pub(crate) fn has_small(&self, out: &OutRef) -> bool {
        self.small.contains_key(out)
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
                let stats = super::controls::SmallStats::of(&image.frame(0).data).map(Arc::new);
                self.small.insert(out, Held { name, image, stats, tex: None, colour: None });
            }
        }
    }

    /// As [`Canvas::keep_small`], for the outputs that are colour pictures.
    pub(crate) fn keep_small_colour(&mut self, file: u64, got: Vec<(OutRef, u64, Arc<fsb_engine::graph::Rgba>)>) {
        if self.small_file != file {
            self.small.clear();
            self.small_file = file;
        }
        for (out, name, picture) in got {
            if self.small.get(&out).is_none_or(|h| h.name != name) {
                let image = picture.as_image();
                let stats = super::controls::SmallStats::of(&image.frame(0).data).map(Arc::new);
                self.small.insert(out, Held { name, image, stats, tex: None, colour: Some(picture) });
            }
        }
    }

    /// What the small picture of this output holds, for a histogram of it.
    pub(crate) fn small_stats(&self, out: &OutRef) -> Option<Arc<super::controls::SmallStats>> {
        self.small.get(out)?.stats.clone()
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
                let slots = input_slots(input.graph, node.id, &inputs);
                let size = node.size.min(1);
                let open = node.size == OPEN && matches!(node.what, What::Box(_));
                let extra = if open { self.views.get(&input.file).and_then(|v| v.heights.get(&node.id)).copied().unwrap_or(0.0) } else { 0.0 };
                let pos = self.moving.filter(|m| m.0 == node.id).or_else(|| self.moving_with.iter().find(|m| m.0 == node.id).copied()).map_or(node.pos, |m| m.1);
                let rect = Rect::from_min_size(pos2(pos[0], pos[1]), vec2(BOX_W, box_size(size, slots.len(), outputs.len())[1] + extra));
                Placed { node, inputs, slots, outputs, size, open, pos, rect }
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
        self.seen = Some((area, super::frame_nr(ui.ctx())));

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
        if let Some(open) = input.window {
            let window = strip_ui.small_button(if open { "Dock" } else { "Window" });
            crate::dev::note_rect("canvas_window", window.rect);
            if window.clicked() {
                events.push(CanvasEvent::Window);
            }
        }
        if add.clicked() {
            self.strip = AddMenu { fresh: true, ..Default::default() };
        }
        if let Some((what, at)) = &self.notice {
            if ui.input(|i| i.time) - at < 5.0 {
                ui.painter().text(strip.right_center() - vec2(8.0, 0.0), egui::Align2::RIGHT_CENTER, what, egui::FontId::proportional(PORT_FONT), p.warn);
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(500));
            } else {
                self.notice = None;
            }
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
        // Its clip, in the layer's own coordinates, first: the background is cut to it.
        cui.set_clip_rect(view.to_global.inverse() * area.intersect(ui.clip_rect()));
        let mut bg = cui.interact(view.to_global.inverse() * area, ui.scope_id().with(("graph canvas background", input.file)), Sense::click_and_drag());
        use egui::containers::DragPanButtons;
        // Shift and a drag on empty canvas draws a rectangle round boxes, and does not pan.
        let band_begins = bg.drag_started_by(egui::PointerButton::Primary) && cui.input(|i| i.modifiers.shift);
        let held_view = view.to_global;
        egui::Scene::new().zoom_range(0.1..=2.0).scroll_zooms(true).drag_pan_buttons(DragPanButtons::PRIMARY | DragPanButtons::MIDDLE).register_pan_and_zoom(&cui, &mut bg, &mut view.to_global);
        if band_begins || self.band.is_some() {
            view.to_global = held_view;
        }
        let to_global = view.to_global;
        let from_global = to_global.inverse();
        if band_begins {
            self.band = cui.input(|i| i.pointer.press_origin()).map(|q| (from_global * q, from_global * q));
        }
        if let Some(b) = self.band.as_mut() {
            if let Some(q) = cui.input(|i| i.pointer.latest_pos()) {
                b.1 = from_global * q;
            }
        }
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
                // A box among several selected takes the others with it.
                let together = input.selected.iter().chain(input.also).any(|s| s == id) && input.selected.len() + input.also.len() > 1;
                self.moving_with = if together { input.selected.iter().chain(input.also).filter(|s| *s != id).filter_map(|s| at(*s).map(|o| (*s, o.node.pos))).collect() } else { Vec::new() };
                raise = Some(*id);
            }
            if resp.dragged_by(egui::PointerButton::Primary) {
                let d = resp.drag_delta();
                if let Some(m) = self.moving.as_mut().filter(|m| m.0 == *id) {
                    m.1 = [m.1[0] + d.x, m.1[1] + d.y];
                    if self.moving_with.is_empty() {
                        events.push(CanvasEvent::Moved(*id, m.1));
                    } else {
                        let mut all = vec![(*id, m.1)];
                        for w in self.moving_with.iter_mut() {
                            w.1 = [w.1[0] + d.x, w.1[1] + d.y];
                            all.push(*w);
                        }
                        events.push(CanvasEvent::MovedAll(all));
                    }
                }
            }
            if resp.drag_stopped() && self.moving.is_some_and(|m| m.0 == *id) {
                self.moving = None;
                self.moving_with.clear();
                if let Some((to, place)) = self.drop_on.take() {
                    events.push(CanvasEvent::PutOn(*id, to, place));
                }
            }
            if resp.clicked() {
                events.push(clicked_box(cui.input(|i| i.modifiers), *id));
                raise = Some(*id);
            }
            bodies.insert(*id, resp);
        }
        // Where they are drawn: a box just dragged is where the pointer has it now.
        let placed = self.place(input);
        let at = |id: BoxId| placed.iter().find(|b| b.node.id == id);

        // A rectangle let go: the boxes it touches, the one on top last.
        if bg.drag_stopped() {
            if let Some((a, z)) = self.band.take() {
                let sweep = Rect::from_two_pos(a, z);
                let touched: Vec<BoxId> = order.iter().copied().filter(|id| at(*id).is_some_and(|b| b.rect.intersects(sweep))).collect();
                if !touched.is_empty() {
                    events.push(CanvasEvent::Boxes(touched));
                }
            }
        }

        // The wires, and which of them is under the pointer.
        let broken: HashSet<usize> = input.graph.broken(input.shapes).into_iter().collect();
        let views = wire_views(&placed, input);
        let (global_pointer, released, escape, delete) = ui.ctx().input(|i| (i.pointer.latest_pos(), i.pointer.any_released(), i.key_pressed(egui::Key::Escape), i.key_pressed(egui::Key::Delete)));
        let pointer = global_pointer.map(|q| from_global * q);
        self.reason = None;
        if escape && self.hand.is_some() {
            self.hand = None;
        }
        let near = NEAR / to_global.scaling.max(0.2);
        let hovered = pointer.filter(|_| bg.hovered() && self.hand.is_none() && self.moving.is_none()).and_then(|p| views.iter().enumerate().map(|(i, w)| (i, distance_to_wire(w.a, w.b, p))).filter(|(_, d)| *d < near).min_by(|x, y| x.1.total_cmp(&y.1)).map(|(i, _)| i));
        if bg.clicked() {
            self.wire = hovered.map(|i| (views[i].to, views[i].place));
        }
        if bg.secondary_clicked() {
            match (hovered, pointer.zip(global_pointer)) {
                (Some(i), _) => events.push(CanvasEvent::Disconnect(views[i].to, views[i].place)),
                (None, Some((p, g))) => self.menu = Some(AddMenu { screen: g, at: [p.x, p.y], from: None, search: String::new(), fresh: true }),
                _ => {}
            }
        }
        // A box with no wires being dragged over a wire it can go in: the wire lights up.
        let target = match (self.moving, pointer) {
            (Some((id, _)), Some(p)) if self.moving_with.is_empty() => views.iter().enumerate().filter(|(_, w)| !w.dead && goes_in_wire(input.graph, id, w.kind)).map(|(i, w)| (i, distance_to_wire(w.a, w.b, p))).filter(|(_, d)| *d < near).min_by(|x, y| x.1.total_cmp(&y.1)).map(|(i, _)| i),
            _ => None,
        };
        self.drop_on = target.map(|i| (views[i].to, views[i].place));
        if self.wire.is_some_and(|w| !views.iter().any(|v| (v.to, v.place) == w)) {
            self.wire = None;
        }
        let held = match &self.hand {
            Some(Hand::Held { was, place, .. }) => Some((*was, *place)),
            _ => None,
        };

        // Where a wire in hand would land.
        let aim = match (&self.hand, pointer) {
            (Some(hand), Some(p)) => aim_at(hand, &placed, &order, input.graph, p),
            _ => None,
        };

        // Wires first, under the boxes.
        for (i, w) in views.iter().enumerate() {
            if held == Some((w.to, w.place)) {
                continue;
            }
            let selected = self.wire == Some((w.to, w.place));
            let lit = [w.from.node, w.to.node].iter().any(|n| input.selected.contains(n) || input.also.contains(n));
            let (colour, width) = if w.dead { (p.warn, 2.0) } else { (p.kind(w.kind), 2.0) };
            let (colour, width) = if selected || target == Some(i) { (p.text, 3.5) } else if hovered == Some(i) { (colour, 4.0) } else { (colour, if lit { width + 1.0 } else { width }) };
            draw_wire(&painter, w.a, w.b, Stroke::new(width, colour), w.dead);
            // Where a scripted check can click it: the point of it furthest from every box.
            #[cfg(feature = "dev")]
            {
                let c = curve(w.a, w.b);
                let clear = |q: &Pos2| placed.iter().map(|b| b.rect.distance_to_pos(*q)).fold(f32::INFINITY, f32::min);
                let free = (1..10).map(|k| curve_at(&c, k as f32 / 10.0)).filter(|q| viewport.shrink(8.0).contains(*q)).max_by(|a, b| clear(a).total_cmp(&clear(b)));
                crate::dev::note_rect(format_args!("wire:{}:{}:{}", w.to.node.0, w.to.input, w.place), Rect::from_center_size(to_global * free.unwrap_or(w.a), vec2(2.0, 2.0)));
            }
        }

        // The boxes' pictures made into textures, for those in view.
        for id in &order {
            let Some(look) = input.looks.get(id).filter(|_| at(*id).is_some_and(|b| b.size != 0 && viewport.expand(60.0).intersects(b.rect))) else { continue };
            if let Some(h) = self.small.get_mut(&look.out).filter(|h| h.tex.as_ref().is_none_or(|t| h.colour.is_none() && t.0 != input.map)) {
                let made = match &h.colour {
                    Some(c) => egui::ColorImage::from_rgba_unmultiplied([c.w, c.h], &c.px),
                    None => colour(&h.image, input.map),
                };
                h.tex = Some((input.map, ui.ctx().load_texture(format!("graph small {}:{}", look.out.node.0, look.out.output), made, egui::TextureOptions::LINEAR)));
            }
        }

        // The boxes.
        let mut gestures = Gestures::default();
        for id in &order {
            let Some(b) = at(*id) else { continue };
            if !viewport.expand(60.0).intersects(b.rect) {
                continue;
            }
            self.draw_box(&cui, &painter, input, b, base, bodies.get(id), to_global, aim.as_ref(), &broken, &mut gestures, &mut events);
        }
        if let Some(id) = raise {
            let view = self.views.entry(input.file).or_default();
            view.order.retain(|x| *x != id);
            view.order.push(id);
        }
        if events.iter().any(|e| matches!(e, CanvasEvent::Box(_) | CanvasEvent::Output(_) | CanvasEvent::SecondBox(_) | CanvasEvent::SecondOutput(_))) {
            self.wire = None;
        }
        if gestures.start.is_some() {
            self.hand = gestures.start;
            self.wire = None;
        }

        // The wire in hand: red with the reason beside the pointer where it would be refused.
        if let (Some(hand), Some(hp)) = (self.hand.clone(), pointer) {
            let fixed = match &hand {
                Hand::FromOut { from, .. } | Hand::Held { from, .. } => at(from.node).map(|b| b.leaves_at(from).0),
                Hand::FromIn { to } => at(to.node).map(|b| b.input_at(b.row_of(*to, input.graph.wires_into(*to).len()).unwrap_or(0))),
            };
            let refused = aim.as_ref().and_then(|a| a.verdict.clone()).and_then(|v| v.err());
            if let Some(q) = fixed {
                let (a, z) = if matches!(hand, Hand::FromIn { .. }) { (hp, q) } else { (q, hp) };
                draw_wire(&painter, a, z, Stroke::new(2.5, if refused.is_some() { p.err } else { p.text }), false);
            }
            if let Some(why) = refused.map(|r| r.reason()) {
                let g = painter.layout_no_wrap(why.clone(), egui::FontId::proportional(12.0), Color32::WHITE);
                let corner = hp + vec2(14.0, 14.0);
                painter.rect_filled(Rect::from_min_size(corner, g.size()).expand(4.0), 3.0, p.err.gamma_multiply(0.85));
                painter.galley(corner, g, Color32::WHITE);
                self.reason = Some(why);
            }
            ui.ctx().request_repaint();
            if released {
                self.hand = None;
                let inside = global_pointer.is_some_and(|q| area.contains(q));
                events.extend(let_go(&hand, aim.as_ref(), &placed, inside, input.graph));
                // A new wire let go on empty canvas: the menu of boxes that take it.
                if let (Hand::FromOut { from, kind }, None, Some(g), true) = (&hand, &aim, global_pointer, inside) {
                    self.menu = Some(AddMenu { screen: g, at: [hp.x, hp.y], from: Some((from.clone(), *kind)), search: String::new(), fresh: true });
                }
            }
        } else if released {
            self.hand = None;
        }

        // The wire a menu was opened with stays drawn to where it was let go.
        if let Some(AddMenu { at, from: Some((from, _)), .. }) = &self.menu {
            if let Some(b) = at_box(&placed, from.node) {
                draw_wire(&painter, b.leaves_at(from).0, pos2(at[0], at[1]), Stroke::new(2.5, p.text), false);
            }
        }

        // Delete: the wire clicked, else the boxes selected. The pointer is on the canvas, and no
        // text is being typed.
        if delete && self.hand.is_none() && self.menu.is_none() && global_pointer.is_some_and(|q| area.contains(q)) && !ui.ctx().text_edit_focused() {
            match self.wire.take() {
                Some((to, place)) => events.push(CanvasEvent::Disconnect(to, place)),
                None => events.extend(input.selected.iter().chain(input.also).filter(|id| input.graph.node(**id).is_some_and(|n| matches!(n.what, What::Box(_)))).map(|id| CanvasEvent::Delete(*id))),
            }
        }

        // Ctrl+C, Ctrl+V and Ctrl+D, when the pointer is on the canvas and no text is being typed.
        if self.hand.is_none() && self.menu.is_none() && global_pointer.is_some_and(|q| area.contains(q)) && !ui.ctx().text_edit_focused() {
            let (copy, paste, duplicate) = ui.ctx().input(|i| {
                let with_command = |k: egui::Key| i.events.iter().any(|e| matches!(e, egui::Event::Key { key, pressed: true, modifiers, .. } if *key == k && modifiers.command));
                (i.events.iter().any(|e| matches!(e, egui::Event::Copy)) || with_command(egui::Key::C), i.events.iter().any(|e| matches!(e, egui::Event::Paste(_))) || with_command(egui::Key::V), with_command(egui::Key::D))
            });
            if copy {
                events.push(CanvasEvent::Copy);
            }
            if paste {
                events.push(CanvasEvent::Paste(pointer.map(|q| [q.x, q.y])));
            }
            if duplicate {
                events.push(CanvasEvent::Duplicate);
            }
        }

        // The rectangle being dragged.
        if let Some((a, z)) = self.band {
            let sweep = Rect::from_two_pos(a, z);
            painter.rect_filled(sweep, 0.0, p.accent.gamma_multiply(0.12));
            painter.rect_stroke(sweep, 0.0, Stroke::new(1.0 / to_global.scaling.max(0.1), p.accent), StrokeKind::Inside);
            ui.ctx().request_repaint();
        }

        // Boxes opened out: where the caller draws their settings, and how far the boxes under one
        // have to move for the height they came to.
        let opened: Vec<Opened> = order
            .iter()
            .filter_map(|id| at(*id).filter(|b| b.open && viewport.expand(60.0).intersects(b.rect)))
            .map(|b| Opened { id: b.node.id, space: Rect::from_min_size(pos2(b.rect.left() + 8.0, b.rect.top() + box_size(1, b.slots.len(), b.outputs.len())[1]), vec2(BOX_W - 16.0, 2000.0)), clip: cui.clip_rect(), layer })
            .collect();
        let view = self.views.entry(input.file).or_default();
        view.heights.retain(|id, _| input.graph.node(*id).is_some());
        view.applied.retain(|id, _| input.graph.node(*id).is_some());
        for n in input.graph.nodes() {
            let target = if n.size == OPEN { view.heights.get(&n.id).copied().unwrap_or(0.0) } else { 0.0 };
            let was = view.applied.get(&n.id).copied().unwrap_or(0.0);
            if (target - was).abs() > 0.5 {
                view.applied.insert(n.id, target);
                events.push(CanvasEvent::Grew(n.id, target - was));
                ui.ctx().request_repaint();
            }
        }
        // A tile from the browser is over the canvas: the edge lights, and a box's place shows.
        if let Some((at, frame)) = self.dropping.filter(|d| d.1 + 1 >= super::frame_nr(ui.ctx()) && area.contains(d.0)) {
            let _ = frame;
            let scale = self.views.get(&input.file).map_or(1.0, |v| v.to_global.scaling);
            ui.painter().rect_stroke(area, 0.0, Stroke::new(2.0, p.accent), egui::StrokeKind::Inside);
            ui.painter().rect_filled(Rect::from_min_size(at, vec2(BOX_W, TITLE_H) * scale), 4.0, p.accent.gamma_multiply(0.5));
        }
        CanvasOut { events, opened, add: Some(add) }
    }

    /// One box: its frame, title with the arrow, eye and ×, its inputs and outputs, and the
    /// reason it can't run, or that an input has no wire, where its picture goes.
    #[allow(clippy::too_many_arguments)]
    fn draw_box(&self, cui: &egui::Ui, painter: &egui::Painter, input: &CanvasInput, b: &Placed, base: egui::Id, body: Option<&Response>, to_global: TSTransform, aim: Option<&Aim>, broken: &HashSet<usize>, gest: &mut Gestures, events: &mut Vec<CanvasEvent>) {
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
        } else if input.also.contains(&id) {
            Stroke::new(1.5, p.accent)
        } else if input.second.is_some_and(|o| o.node == id) || input.more.iter().any(|o| o.node == id) {
            Stroke::new(2.0, p.accent.gamma_multiply(0.6))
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
        crate::dev::note_rect(format_args!("arrow:{}", id.0), screen(arrow));
        // Title only, then with its picture, then opened out with its settings (the file's box has none).
        let most = if matches!(n.what, What::File(_)) { 1 } else { OPEN };
        if step.clicked() {
            events.push(CanvasEvent::Size(id, if n.size >= most { 0 } else { n.size + 1 }));
        }
        let c = arrow.center();
        let points = if b.size == 0 {
            vec![c + vec2(-3.0, -5.0), c + vec2(4.0, 0.0), c + vec2(-3.0, 5.0)]
        } else if b.open {
            vec![c + vec2(-5.0, 3.0), c + vec2(5.0, 3.0), c + vec2(0.0, -4.0)]
        } else {
            vec![c + vec2(-5.0, -3.0), c + vec2(5.0, -3.0), c + vec2(0.0, 4.0)]
        };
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
            What::File(FileSpec::Fixed(_)) if !gives_outputs(input, id) => FILE_NOT_FOUND.to_string(),
            What::File(FileSpec::Fixed(f)) => short_name(&f.path.file_name().map_or_else(String::new, |s| s.to_string_lossy().into_owned())),
        };
        let name = match (is_file, (input.summary)(id)) {
            (true, s) if !s.is_empty() => format!("{name} · {s}"),
            _ => name,
        };
        // A second file's box has a small lock: it stays on its file.
        let locked = matches!(n.what, What::File(FileSpec::Fixed(_)));
        let name_x = if locked { r.left() + 38.0 } else { r.left() + 26.0 };
        if locked {
            let c = pos2(r.left() + 31.0, title.center().y + 1.0);
            let lock = if n.on { p.text2 } else { p.text3 };
            painter.rect_filled(Rect::from_center_size(c + vec2(0.0, 2.0), vec2(8.0, 6.0)), 1.0, lock);
            painter.add(egui::Shape::line(vec![c + vec2(-2.5, -0.5), c + vec2(-2.5, -3.0), c + vec2(2.5, -3.0), c + vec2(2.5, -0.5)], Stroke::new(1.3, lock)));
        }
        let text_rect = Rect::from_min_max(pos2(name_x, title.top()), pos2(right, title.bottom()));
        painter.with_clip_rect(text_rect.intersect(cui.clip_rect())).text(pos2(name_x, title.center().y), egui::Align2::LEFT_CENTER, name, egui::FontId::proportional(TITLE_FONT), if n.on { p.text } else { p.text3 });
        if let (Some(resp), What::File(FileSpec::Fixed(f))) = (body, &n.what) {
            if resp.hovered() && cui.input(|i| i.pointer.latest_pos()).is_some_and(|q| title.contains(screen_back(to_global, q))) {
                resp.clone().on_hover_text(f.path.to_string_lossy());
            }
        }
        if let Some(resp) = body {
            resp.context_menu(|ui| {
                if ui.add_enabled(n.size > 0, egui::Button::new("Smaller")).clicked() {
                    events.push(CanvasEvent::Size(id, n.size - 1));
                    ui.close();
                }
                if ui.add_enabled(n.size < most, egui::Button::new("Larger")).clicked() {
                    events.push(CanvasEvent::Size(id, n.size + 1));
                    ui.close();
                }
                let lost = match &n.what {
                    What::File(FileSpec::Fixed(_)) => !gives_outputs(input, id),
                    What::Box(def) => def.as_filter().is_some_and(|f| f.file_lost()),
                    _ => false,
                };
                if lost && ui.button("Find file…").clicked() {
                    events.push(CanvasEvent::FindFile(id));
                    ui.close();
                }
                if input.second.is_some() && ui.button("Add Compare").clicked() {
                    events.push(CanvasEvent::AddCompare);
                    ui.close();
                }
            });
        }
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
        // What the box is wired to: an input that has no wire, or only wires from outputs that
        // are not there, is not wired. A channel the file lacks is said by its name.
        let mut unwired: Option<String> = None;
        for port in &b.inputs {
            let to = InRef { node: id, input: port.key };
            let wires: Vec<(usize, &fsb_engine::graph::Wire)> = input.graph.wires().iter().enumerate().filter(|(_, w)| w.to == to).collect();
            if port.optional || wires.iter().any(|(i, _)| !broken.contains(i)) {
                continue;
            }
            let lacked = wires.iter().find(|(_, w)| input.graph.node(w.from.node).is_some_and(|n| matches!(n.what, What::File(_))));
            let gone = lacked.is_some_and(|(_, w)| input.graph.node(w.from.node).is_some_and(|n| matches!(n.what, What::File(FileSpec::Fixed(_)))) && !gives_outputs(input, w.from.node));
            unwired.get_or_insert_with(|| if gone { format!("Not wired: {FILE_NOT_FOUND}") } else { lacked.map_or("Not wired".to_string(), |(_, w)| format!("{}: not in this file", w.from.output)) });
        }
        let aimed_in = |row: usize| aim.filter(|a| a.node == id && a.over == Some(Over::In(row)));
        let aimed_out = |row: usize| aim.filter(|a| a.node == id && a.over == Some(Over::Out(row)));
        let aimed_fill = |a: &Aim| if matches!(a.verdict, Some(Err(_))) { p.err } else { p.text };
        for (row, slot) in b.slots.iter().enumerate() {
            let port = &b.inputs[slot.def];
            if row >= shown_rows(b.slots.len()) {
                continue;
            }
            let (to, at) = (b.in_ref(row), b.input_at(row));
            let in_hand = matches!(&self.hand, Some(Hand::Held { was, place, .. }) if *was == to && *place == slot.place);
            let wired = slot.wired && !in_hand;
            let screen_dot = screen(Rect::from_center_size(at, vec2(18.0, 18.0)));
            crate::dev::note_rect(format_args!("in:{}:{}:{}", id.0, port.key, slot.place), screen_dot);
            if slot.place == 0 {
                crate::dev::note_rect(format_args!("in:{}:{}", id.0, port.key), screen_dot);
            }
            if !slot.wired {
                crate::dev::note_rect(format_args!("free:{}:{}", id.0, port.key), screen_dot);
            }
            // The dot and the name beside it; on a box showing its title only, just the dot, so that the
            // title can still be dragged and its arrow clicked.
            let hit = if b.size == 0 { Rect::from_min_max(pos2(at.x - 9.0, at.y - 9.0), pos2(at.x + 3.0, at.y + 9.0)) } else { Rect::from_min_max(pos2(at.x - 10.0, at.y - ROW_H * 0.5), pos2(at.x + BOX_W * 0.45, at.y + ROW_H * 0.5)) };
            let resp = cui.interact(hit, base.with(("in", id.0, row)), Sense::click_and_drag());
            if resp.drag_started_by(egui::PointerButton::Primary) {
                let wire = input.graph.wires_into(to).get(slot.place).copied().filter(|_| slot.wired);
                gest.start = Some(match wire {
                    // Pull a wire off its input: it is in hand again, from where it started.
                    Some(w) => Hand::Held { from: w.from.clone(), kind: input.shapes.iter().find(|s| s.0 == w.from).map_or(port.kind, |s| s.2.kind()), was: to, place: slot.place },
                    None => Hand::FromIn { to },
                });
            }
            if resp.clicked() {
                events.push(clicked_box(cui.input(|i| i.modifiers), id));
            }
            if resp.secondary_clicked() && slot.wired {
                events.push(CanvasEvent::Disconnect(to, slot.place));
            }
            let aimed = aimed_in(row);
            let fill = if let Some(a) = aimed { aimed_fill(a) } else if wired { p.kind(port.kind) } else { p.bg2 };
            painter.circle(at, if aimed.is_some() || resp.hovered() { 6.0 } else { 4.5 }, fill, Stroke::new(1.5, p.kind(port.kind)));
            if b.size != 0 && (slot.place == 0 || !port.many) {
                painter.text(at + vec2(9.0, 0.0), egui::Align2::LEFT_CENTER, port.name, font.clone(), p.text);
            }
        }
        for (row, (out, def, shape)) in b.outputs.iter().map(|o| (&o.0, &o.1, &o.2)).enumerate().take(shown_rows(b.outputs.len())) {
            let at = b.output_at(row);
            let hit = if b.size == 0 { Rect::from_center_size(at, vec2(18.0, 18.0)) } else { Rect::from_min_max(pos2(at.x - BOX_W * 0.5, at.y - ROW_H * 0.5), pos2(at.x + 10.0, at.y + ROW_H * 0.5)) };
            crate::dev::note_rect(format_args!("out:{}:{}", id.0, out.output), screen(hit));
            let resp = cui.interact(hit, base.with(("out", id.0, row)), Sense::click_and_drag());
            if resp.clicked() {
                let keys = cui.input(|i| i.modifiers);
                events.push(if keys.command { CanvasEvent::SecondOutput(out.clone()) } else if keys.shift { CanvasEvent::AddBox(out.node) } else { CanvasEvent::Output(out.clone()) });
            }
            if resp.drag_started_by(egui::PointerButton::Primary) {
                gest.start = Some(Hand::FromOut { from: out.clone(), kind: shape.kind() });
            }
            if resp.secondary_clicked() {
                events.push(CanvasEvent::DisconnectOutput(out.clone()));
            }
            let wired = input.graph.wires().iter().any(|w| w.from == *out);
            let kind = shape.kind();
            let aimed = aimed_out(row);
            painter.circle(at, if aimed.is_some() || resp.hovered() { 6.0 } else { 4.5 }, if let Some(a) = aimed { aimed_fill(a) } else if wired { p.kind(kind) } else { p.bg2 }, Stroke::new(1.5, p.kind(kind)));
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
            let rows = b.slots.len().max(b.outputs.len()) as f32;
            let area = Rect::from_min_size(pos2(r.left() + 6.0, r.top() + TITLE_H + rows * ROW_H + 6.0), vec2(BOX_W - 12.0, PICTURE_H));
            painter.rect_filled(area, 3.0, p.bgv);
            let clip = painter.with_clip_rect(area.intersect(cui.clip_rect()));
            if let Some(e) = input.errors.get(&id.0) {
                let g = painter.layout(e.clone(), egui::FontId::proportional(PORT_FONT), p.err, area.width() - 8.0);
                clip.galley(area.min + vec2(4.0, 4.0), g, p.err);
            } else if let Some(message) = unwired {
                clip.text(area.center(), egui::Align2::CENTER_CENTER, message, egui::FontId::proportional(PORT_FONT), p.warn);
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

/// What a second file's box is called when its file can't be read.
pub(crate) const FILE_NOT_FOUND: &str = "File not found";

/// Whether the file box gives any output.
fn gives_outputs(input: &CanvasInput, id: BoxId) -> bool {
    input.shapes.iter().any(|s| s.0.node == id)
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
    use fsb_engine::filters::{ImageInfo, Layer, Registry};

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
#[path = "canvas_tests.rs"]
mod tests;
