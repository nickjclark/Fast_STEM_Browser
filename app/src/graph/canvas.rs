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

impl Canvas {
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

mod show;
mod hands;
mod draw;
use {hands::*, draw::*};
