//! A graph of boxes and wires, the Filters list read out of it, and a graph with what is looked
//! at in it.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::data::{DataKind, Feed, Scan, Shape};
use super::read::Read;
use super::FilterBox;
use super::def::{BoxDef, Frames, InputDef, OutputDef};
use crate::filters::{Layer, ParamDef, Params, Plane, hash_params};
use crate::spectrum::EelsSignal;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoxId(pub u64);

impl BoxId {
    /// A number no box or layer has had.
    pub fn fresh() -> BoxId {
        BoxId(crate::filters::fresh_id())
    }
}

/// One output of one box, by its key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OutRef {
    pub node: BoxId,
    pub output: String,
}

impl OutRef {
    pub fn new(node: BoxId, output: &str) -> OutRef {
        OutRef { node, output: output.to_string() }
    }
}

/// The output every box with a `removed_from` has, made by the engine.
pub const REMOVED: &str = "removed";

/// One input of one box, by its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InRef {
    pub node: BoxId,
    pub input: &'static str,
}

/// A file on disk. `version` is 0 for its own pixels; a pixel size set by hand gives another.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FileId {
    pub key: u64,
    pub path: PathBuf,
    pub version: u64,
}

/// Which file a file box reads.
#[derive(Clone, Debug, PartialEq)]
pub enum FileSpec {
    /// The file the browser is on.
    Follow,
    /// This file, wherever the browser is.
    Fixed(FileId),
}

/// What a node is: a file, which the engine reads itself, or a box.
#[derive(Clone)]
pub enum What {
    File(FileSpec),
    Box(Arc<dyn BoxDef>),
}

#[derive(Clone)]
pub struct Node {
    pub id: BoxId,
    pub what: What,
    pub v: Params,
    /// Off: it passes its main input through. Only a box with a main input can be switched off.
    pub on: bool,
    /// Where it sits on the canvas, and how much of it is drawn: 0 its title only, 1 with its
    /// picture, 2 with its main settings.
    pub pos: [f32; 2],
    pub size: u8,
    /// A name the user gave the box. For a box that saves, the ending of its file's name; empty
    /// until one is typed ([`Graph::ending_of`] then says what it is).
    pub label: String,
}

impl Node {
    /// A new node with a number of its own, switched on.
    pub fn new(what: What, v: Params) -> Node {
        Node { id: BoxId::fresh(), what, v, on: true, pos: [0.0, 0.0], size: 1, label: String::new() }
    }
}

/// Boxes copied from a graph ([`Graph::copy_of`]), to paste in it or in another file's.
#[derive(Clone)]
pub struct Clip {
    nodes: Vec<Node>,
    inside: Vec<Wire>,
    incoming: Vec<Incoming>,
}

/// A wire that came into a copied box from outside the copy.
#[derive(Clone)]
struct Incoming {
    wire: Wire,
    /// What it read is a file's box, so that another file's can stand in for it.
    from_file: bool,
}

impl Clip {
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
    /// The top left of the copied boxes on the canvas.
    pub fn corner(&self) -> [f32; 2] {
        self.nodes.iter().fold([f32::MAX, f32::MAX], |c, n| [c[0].min(n.pos[0]), c[1].min(n.pos[1])])
    }
}

#[derive(Clone)]
pub struct Wire {
    pub from: OutRef,
    pub to: InRef,
    /// This wire's own settings (`InputDef::per_wire`).
    pub v: Params,
}

/// What files are read through. The window gives one that hands over images it
/// already holds, so nothing is read twice.
pub trait Files: Send + Sync {
    /// What a file's box gives: its outputs, and what each will be.
    fn outputs(&self, file: &FileId) -> Vec<(OutputDef, Shape)>;
    /// One frame of one image output.
    fn image(&self, file: &FileId, output: &str, frame: usize) -> Result<Plane, String>;
    /// Memory taken now by frames read ahead of the one asked for, which a background run counts
    /// in its budget. None for files read a frame at a time.
    fn read_ahead_bytes(&self) -> usize {
        0
    }
    /// A 4D file's scan, read into memory. Takes as long as the file does, so the engine calls it
    /// in the background.
    fn scan(&self, _file: &FileId, _output: &str, _read: &Read) -> Result<Scan, String> {
        Err("Not a 4D scan".into())
    }
    /// A file's spectrum image, read (EDS decoded).
    fn spectrum_image(&self, _file: &FileId, _output: &str, _read: &Read) -> Result<Arc<EelsSignal>, String> {
        Err("Not a spectrum image".into())
    }
}

/// The keys of a file's channels, from their names in order: what a file box's outputs are known
/// by. A channel with no name is "Channel 1", "Channel 2" by its place; a name a channel before
/// it has gets " 2", " 3" after it. Names that already differ stay as they are, and a channel's
/// key doesn't depend on the channels after it.
pub fn channel_keys(names: &[String]) -> Vec<String> {
    let mut keys: Vec<String> = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let base = if name.is_empty() { format!("Channel {}", i + 1) } else { name.clone() };
        let mut key = base.clone();
        let mut n = 1;
        while keys.contains(&key) {
            n += 1;
            key = format!("{base} {n}");
        }
        keys.push(key);
    }
    keys
}

/// Boxes and the wires between them. Changed only through its methods, which keep to: one wire
/// into an input unless it takes many, no loops, kinds that match when the wire is made. A wire
/// can outlive its output (a lattice deleted in Bragg, a channel missing from the next file): it
/// stays, drawn as broken, and what reads it is absent.
#[derive(Clone, Default)]
pub struct Graph {
    pub(super) nodes: Vec<Node>,
    pub(super) wires: Vec<Wire>,
}

/// Why a change was refused. The graph is left as it was.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    Kind { from: DataKind, to: DataKind },
    Loop,
    /// A box, an input or a wire that isn't in the graph.
    Missing,
}

impl Refused {
    /// Why, in a few words with no full stop.
    pub fn reason(&self) -> String {
        match self {
            Refused::Kind { from, to } => format!("Takes {}, not {}", with_article(to.name()), with_article(from.name())),
            Refused::Loop => "Would make a loop".to_string(),
            Refused::Missing => "Not in the graph".to_string(),
        }
    }
}

/// A name with "a" or "an" before it.
fn with_article(name: &str) -> String {
    let an = name.chars().next().is_some_and(|c| "aeiou".contains(c));
    format!("{} {name}", if an { "an" } else { "a" })
}

/// A Filters list: the boxes from `start` to an endpoint, each joined to the next by its main
/// input.
#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    /// What the list's bottom row stands for: a file's channel, or a joining box's output. None
    /// when the first box's main input has no wire.
    pub start: Option<OutRef>,
    pub rows: Vec<Row>,
}

/// What [`Recipe::add_reading`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Added {
    /// Wired after the end of the line: it is the line's new end.
    After,
    /// Put on the wire along the line, between the box that makes what it reads and the next.
    Between,
    /// Wired to the box that makes what it reads, as a second reader: the file is a graph now.
    Reader,
    /// Nothing along the line makes what it reads: added with no wire.
    Unwired,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub node: BoxId,
    /// The output the next row reads, or for the last row the one shown: the row's Output choice.
    pub leaves_by: String,
}

/// A graph and what is looked at in it: what is saved, undone, and carried to the next file.
/// Removing a box, copying, refitting to a new file and the fingerprint are its methods, not the
/// graph's, so that the ends and what is shown are kept in step.
#[derive(Clone, Default)]
pub struct Recipe {
    pub(super) graph: Graph,
    /// For each channel of a file, the output its Filters list ends at: what is shown and saved
    /// for that channel.
    pub(super) ends: Vec<End>,
    /// What the picture shows when that is not a channel's end: a Mix, a Compare box.
    pub(super) shown: Option<OutRef>,
    /// The outputs each file box had when the recipe was last fitted to its file, in order: how
    /// a channel's place is known when the next file has none of its name.
    pub(super) fitted: Vec<(BoxId, Vec<String>)>,
    /// Whether a box has been put where it is by hand. Until one has, the window lays the boxes
    /// out itself after each change.
    pub(super) arranged: bool,
    /// The file the filters were made on, when the recipe was read from a filters file that says.
    pub(super) made_on: Option<super::filters_file::MadeOn>,
    /// See [`Recipe::stamp`].
    stamp: u64,
}

/// The next number for [`Recipe::stamp`]. A recipe with nothing in it has 0.
static NEXT_STAMP: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct End {
    /// The file box's output this list starts from.
    pub channel: OutRef,
    pub out: OutRef,
}

/// How far apart the boxes of a list are put on the canvas, and how far below a list its copy.
const ROW_STEP: f32 = 250.0;
const COPY_STEP: f32 = 260.0;

/// A wire's settings as its input gives them to begin with.
fn defaults(per_wire: &[ParamDef]) -> Params {
    per_wire.iter().map(|d| d.default.clone()).collect()
}

/// How one output was reached going back along the wires: the output it was reached from, and
/// the input of that output's box the wire goes into. None for where the walk began.
type Reached = Vec<(OutRef, Option<(OutRef, usize)>)>;

impl Graph {
    /// A graph with one file box.
    pub fn of_file(file: FileSpec) -> (Graph, BoxId) {
        let node = Node::new(What::File(file), Vec::new());
        let id = node.id;
        (Graph { nodes: vec![node], wires: Vec::new() }, id)
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    pub fn wires(&self) -> &[Wire] {
        &self.wires
    }
    pub fn node(&self, id: BoxId) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }
    /// The wires into an input, in order.
    pub fn wires_into(&self, to: InRef) -> Vec<&Wire> {
        self.wires.iter().filter(|w| w.to == to).collect()
    }

    /// Where the wires into an input are among the graph's wires, in order.
    fn places(&self, to: InRef) -> Vec<usize> {
        self.wires.iter().enumerate().filter(|(_, w)| w.to == to).map(|(i, _)| i).collect()
    }
    pub(super) fn def(&self, id: BoxId) -> Option<&Arc<dyn BoxDef>> {
        match &self.node(id)?.what {
            What::Box(def) => Some(def),
            What::File(_) => None,
        }
    }
    fn input_of(&self, to: InRef) -> Option<InputDef> {
        self.def(to.node)?.inputs().into_iter().find(|i| i.key == to.input)
    }
    /// The input a list follows back through a box, and its kind.
    fn main_of(&self, id: BoxId) -> Option<(InRef, DataKind)> {
        let def = self.def(id)?;
        let main = def.inputs().into_iter().nth(def.follows()?)?;
        Some((InRef { node: id, input: main.key }, main.kind))
    }
    /// What a box reads by the input a list follows.
    fn main_read(&self, id: BoxId) -> Option<OutRef> {
        let (main, _) = self.main_of(id)?;
        self.places(main).first().map(|&i| self.wires[i].from.clone())
    }
    /// Whether the graph's `i`-th wire is the one a list follows back: the first into its box's
    /// main input.
    fn is_main_wire(&self, i: usize) -> bool {
        self.main_of(self.wires[i].to.node).is_some_and(|(main, _)| self.places(main).first() == Some(&i))
    }
    /// What each wire into each input of a box brings, with `shape_of` saying what an output will
    /// be, where that is known.
    pub(super) fn feeds(&self, id: BoxId, def: &Arc<dyn BoxDef>, shape_of: &dyn Fn(&OutRef) -> Option<Shape>) -> Vec<Vec<Feed>> {
        def.inputs().iter().map(|input| self.wires_into(InRef { node: id, input: input.key }).into_iter().map(|w| Feed { shape: shape_of(&w.from).unwrap_or(Shape::Unknown(input.kind)), v: w.v.clone() }).collect()).collect()
    }
    /// A box's outputs as far as the graph alone can say: with nothing known of what is wired in.
    pub(super) fn outputs_of(&self, id: BoxId) -> Vec<OutputDef> {
        let Some((node, def)) = self.node(id).zip(self.def(id)) else { return Vec::new() };
        def.outputs(&node.v, &self.feeds(id, def, &|_| None))
    }
    /// The kind of an output of a box, if the box has it. A file's aren't known to the graph.
    fn kind_of(&self, o: &OutRef) -> Option<DataKind> {
        if o.output == REMOVED {
            let (node, def) = self.node(o.node).zip(self.def(o.node))?;
            let from = def.removed_from(&node.v, &self.feeds(o.node, def, &|_| None))?;
            return def.inputs().get(from).map(|i| i.kind);
        }
        self.outputs_of(o.node).into_iter().find(|d| d.key == o.output).map(|d| d.kind)
    }
    /// The kind of thing an output is, with nothing worked out: a file's from what the file
    /// gives, a box's from the box.
    pub fn kind_at(&self, o: &OutRef, files: &dyn Files, following: Option<&FileId>) -> Option<DataKind> {
        match &self.node(o.node)?.what {
            What::File(spec) => {
                let file = match spec {
                    FileSpec::Follow => following?,
                    FileSpec::Fixed(f) => f,
                };
                files.outputs(file).into_iter().find(|d| d.0.key == o.output).map(|d| d.0.kind)
            }
            What::Box(_) => self.kind_of(o),
        }
    }
    /// Whether what `from` makes goes, along the wires, into `to`.
    fn reaches(&self, from: BoxId, to: BoxId) -> bool {
        let mut seen = HashSet::new();
        let mut next = vec![from];
        while let Some(at) = next.pop() {
            if at == to {
                return true;
            }
            if seen.insert(at) {
                next.extend(self.wires.iter().filter(|w| w.from.node == at).map(|w| w.to.node));
            }
        }
        false
    }
    /// What a reference to an output becomes when `node` is removed: itself for another box's;
    /// what the box read by its main input, for an output of that input's kind; else nothing.
    fn without(&self, node: BoxId, o: &OutRef) -> Option<OutRef> {
        if o.node != node {
            return Some(o.clone());
        }
        let (_, kind) = self.main_of(node)?;
        (self.kind_of(o) == Some(kind) && o.output != REMOVED).then(|| self.main_read(node)).flatten()
    }

    /// Whether a box's first output is not the kind of the input a list follows through it.
    fn changes_kind(&self, id: BoxId) -> bool {
        let (Some((_, kind)), Some(first)) = (self.main_of(id), self.outputs_of(id).into_iter().next()) else { return false };
        first.kind != kind
    }

    /// The inputs the wires from an output go into, in the order the wires were made.
    pub fn readers(&self, from: &OutRef) -> Vec<InRef> {
        self.wires.iter().filter(|w| w.from == *from).map(|w| w.to).collect()
    }

    /// The boxes that read an output by their main input.
    fn main_readers(&self, from: &OutRef) -> Vec<BoxId> {
        self.readers(from).into_iter().filter(|r| self.main_of(r.node).is_some_and(|(main, _)| main == *r)).map(|r| r.node).collect()
    }

    /// Where the branch an output is on ends: forward along the wires into main inputs for as
    /// long as exactly one box reads what is reached, through that box's first output. It stops
    /// at an output nothing reads that way. At a fork it goes on only into a box named in
    /// `prefer` (the boxes of the list on screen), and then leaves by the output that list reads.
    pub fn end_from(&self, from: &OutRef, prefer: &[BoxId]) -> OutRef {
        let mut at = from.clone();
        let mut seen = HashSet::from([at.node]);
        loop {
            let readers = self.main_readers(&at);
            let next = match readers.as_slice() {
                [one] => *one,
                _ => match readers.iter().filter(|r| prefer.contains(r)).collect::<Vec<_>>().as_slice() {
                    [one] => **one,
                    _ => return at,
                },
            };
            if !seen.insert(next) {
                return at;
            }
            let outs = self.outputs_of(next);
            // An output other than the first that a box of the list on screen is read from.
            let by_list = outs.iter().skip(1).find(|d| self.main_readers(&OutRef { node: next, output: d.key.clone() }).iter().any(|r| prefer.contains(r)));
            let Some(out) = by_list.or(outs.first()) else { return at };
            at = OutRef { node: next, output: out.key.clone() };
        }
    }

    /// Where the line a box is on ends: from the output of the box that a main input reads (the
    /// first if none is), on as [`Graph::end_from`] goes, with the boxes in `prefer` taken at a
    /// fork. None if the box has no output.
    pub fn end_through(&self, id: BoxId, prefer: &[BoxId]) -> Option<OutRef> {
        let outs = self.outputs_of(id);
        let of = |key: &str| OutRef { node: id, output: key.to_string() };
        let by = outs.iter().find(|d| !self.main_readers(&of(&d.key)).is_empty()).or(outs.first())?;
        Some(self.end_from(&of(&by.key), prefer))
    }

    /// The boxes in an order where each comes after everything that feeds it.
    pub(super) fn in_order(&self) -> Vec<BoxId> {
        let mut left: HashMap<BoxId, usize> = self.nodes.iter().map(|n| (n.id, self.wires.iter().filter(|w| w.to.node == n.id && self.node(w.from.node).is_some()).count())).collect();
        let mut ready: Vec<BoxId> = self.nodes.iter().filter(|n| left[&n.id] == 0).map(|n| n.id).collect();
        let mut out = Vec::new();
        while let Some(n) = ready.pop() {
            out.push(n);
            for w in self.wires.iter().filter(|w| w.from.node == n) {
                if let Some(c) = left.get_mut(&w.to.node) {
                    *c -= 1;
                    if *c == 0 {
                        ready.push(w.to.node);
                    }
                }
            }
        }
        out
    }

    /// Lays the boxes out left to right: each one column right of the furthest box that feeds
    /// it, the boxes of a column below each other in the order of what feeds them. More than 8 in
    /// a column go into a second column. `size` gives a box's width and height.
    pub fn tidy(&mut self, size: &dyn Fn(&Node) -> [f32; 2]) {
        let mut depth: HashMap<BoxId, usize> = HashMap::new();
        for id in self.in_order() {
            let d = self.wires.iter().filter(|w| w.to.node == id).map(|w| depth.get(&w.from.node).map_or(0, |d| d + 1)).max().unwrap_or(0);
            depth.insert(id, d);
        }
        let columns = depth.values().copied().max().map_or(0, |m| m + 1);
        let mut x = 0.0;
        // Where each box ended up, to order the next column by what feeds it.
        let mut placed: HashMap<BoxId, f32> = HashMap::new();
        for c in 0..columns {
            let mut ids: Vec<BoxId> = self.nodes.iter().filter(|n| depth.get(&n.id) == Some(&c)).map(|n| n.id).collect();
            let rank = |g: &Graph, id: BoxId| -> f32 {
                let ys: Vec<f32> = g.wires.iter().filter(|w| w.to.node == id).filter_map(|w| placed.get(&w.from.node).map(|y| *y + 22.0 * g.outputs_of(w.from.node).iter().position(|d| d.key == w.from.output).unwrap_or(0) as f32)).collect();
                if ys.is_empty() { g.node(id).map_or(0.0, |n| n.pos[1]) } else { ys.iter().sum::<f32>() / ys.len() as f32 }
            };
            ids.sort_by(|a, b| rank(self, *a).total_cmp(&rank(self, *b)));
            for part in ids.chunks(8) {
                let (mut y, mut widest) = (0.0f32, 0.0f32);
                for &id in part {
                    let Some(n) = self.node(id) else { continue };
                    let s = size(n);
                    if let Some(n) = self.nodes.iter_mut().find(|n| n.id == id) {
                        n.pos = [x, y];
                    }
                    placed.insert(id, y);
                    y += s[1] + 24.0;
                    widest = widest.max(s[0]);
                }
                x += widest + 70.0;
            }
        }
    }

    /// The wires whose output is not among `shapes` (what [`Graph::shapes`] gave), by their place
    /// in [`Graph::wires`]. A wire from a file's box counts only once the file has told of an
    /// output: a file not read yet has none.
    pub fn broken(&self, shapes: &[(OutRef, OutputDef, Shape)]) -> Vec<usize> {
        let told = |node: BoxId| shapes.iter().any(|s| s.0.node == node);
        let file = |node: BoxId| self.node(node).is_some_and(|n| matches!(n.what, What::File(_)));
        self.wires.iter().enumerate().filter(|(_, w)| !shapes.iter().any(|s| s.0 == w.from) && (!file(w.from.node) || told(w.from.node))).map(|(i, _)| i).collect()
    }

    /// A Filters list added as a line of boxes from one output. A layer's "With", "Apply to" or
    /// "Patches from" setting becomes a wire to the row it names. Gives the list's endpoint.
    /// Each box has its layer's number; a layer whose number is in the graph already is left out.
    pub fn add_chain(&mut self, from: OutRef, layers: &[Layer]) -> OutRef {
        let mut pos = self.node(from.node).map_or([0.0, 0.0], |n| n.pos);
        // What the list starts from, then what each switched-on row leaves: the levels a
        // layer's setting counts.
        let mut levels = vec![from.clone()];
        let mut at = from;
        for l in layers {
            let id = BoxId(l.id);
            if self.node(id).is_some() {
                continue;
            }
            let def: Arc<dyn BoxDef> = Arc::new(FilterBox(l.filter.clone()));
            self.wires.push(Wire { from: at.clone(), to: InRef { node: id, input: FilterBox::IMAGE }, v: Vec::new() });
            // A level at or above the layer means its own input: no wire.
            if let Some(level) = l.filter.second_input(&l.params).filter(|k| *k + 1 < levels.len()) {
                if def.inputs().len() > 1 {
                    self.wires.push(Wire { from: levels[level].clone(), to: InRef { node: id, input: FilterBox::SECOND }, v: Vec::new() });
                }
            }
            at = OutRef { node: id, output: def.leaves_by(&l.params) };
            if l.on {
                levels.push(at.clone());
            }
            pos[0] += ROW_STEP;
            self.nodes.push(Node { id, what: What::Box(def), v: l.params.clone(), on: l.on, pos, size: 1, label: String::new() });
        }
        at
    }

    /// The first output of a kind going back along the list that ends at `end`, the end itself
    /// counting, as far back as the list's start. `shapes` is what [`Graph::shapes`] gave.
    pub fn nearest(&self, end: &OutRef, kind: DataKind, shapes: &[(OutRef, OutputDef, Shape)]) -> Option<OutRef> {
        let route = self.route(end);
        let is_kind = |o: &OutRef| shapes.iter().find(|s| s.0 == *o).map(|s| s.1.kind).or_else(|| self.kind_of(o)) == Some(kind);
        let back = route.rows.iter().rev().map(|r| OutRef { node: r.node, output: r.leaves_by.clone() });
        std::iter::once(end.clone()).chain(back.skip(1)).chain(route.start).find(is_kind)
    }

    /// The list for an endpoint: back along the inputs a list follows until a file or a joining box. A row
    /// whose output is none of its box's is taken to leave by the box's default output
    /// (a recipe made when the box had one output).
    pub fn route(&self, end: &OutRef) -> Route {
        let mut route = self.route_as_wired(end);
        for row in &mut route.rows {
            let Some(What::Box(def)) = self.node(row.node).map(|n| &n.what) else { continue };
            let v = &self.node(row.node).unwrap().v;
            let outs = def.outputs(v, &[]);
            if row.leaves_by != REMOVED && !outs.is_empty() && !outs.iter().any(|o| o.key == row.leaves_by) {
                row.leaves_by = outs.get(def.default_output(v)).unwrap_or(&outs[0]).key.clone();
            }
        }
        route
    }

    /// [`Graph::route`] with each row leaving by the output its wire is on.
    pub(super) fn route_as_wired(&self, end: &OutRef) -> Route {
        let mut rows = Vec::new();
        let mut at = end.clone();
        let start = loop {
            let Some((main, _)) = self.main_of(at.node) else { break self.node(at.node).map(|_| at) };
            rows.push(Row { node: at.node, leaves_by: at.output });
            match self.places(main).first() {
                Some(&i) => at = self.wires[i].from.clone(),
                None => break None,
            }
        };
        rows.reverse();
        Route { start, rows }
    }

    /// Copies boxes, for [`Recipe::paste`]: the boxes among `ids` that are not files, the wires
    /// between them, and the wires that come into them from outside, each remembering what it read.
    pub fn copy_of(&self, ids: &[BoxId]) -> Clip {
        let nodes: Vec<Node> = self.nodes.iter().filter(|n| ids.contains(&n.id) && matches!(n.what, What::Box(_))).cloned().collect();
        let held = |id: BoxId| nodes.iter().any(|n| n.id == id);
        let inside = self.wires.iter().filter(|w| held(w.from.node) && held(w.to.node)).cloned().collect();
        let incoming = self
            .wires
            .iter()
            .filter(|w| held(w.to.node) && !held(w.from.node))
            .map(|w| Incoming { wire: w.clone(), from_file: self.node(w.from.node).is_some_and(|n| matches!(n.what, What::File(_))) })
            .collect();
        Clip { nodes, inside, incoming }
    }

    /// Adds a node. One whose number is in the graph already is not added.
    pub fn add(&mut self, node: Node) {
        if self.node(node.id).is_none() {
            self.nodes.push(node);
        }
    }

    /// Whether [`Graph::connect`] would make this wire, and if not why not. Changes nothing.
    pub fn can_connect(&self, from: &OutRef, kind: DataKind, to: InRef) -> Result<(), Refused> {
        let Some(input) = self.input_of(to) else { return Err(Refused::Missing) };
        if self.node(from.node).is_none() {
            return Err(Refused::Missing);
        }
        if kind != input.kind {
            return Err(Refused::Kind { from: kind, to: input.kind });
        }
        if from.node == to.node || self.reaches(to.node, from.node) {
            return Err(Refused::Loop);
        }
        Ok(())
    }

    /// Adds a wire from an output of kind `kind` (the caller knows it from `shapes`; the graph
    /// knows the input's own). Into an input that takes one, it replaces the wire there.
    pub fn connect(&mut self, from: OutRef, kind: DataKind, to: InRef) -> Result<(), Refused> {
        self.can_connect(&from, kind, to)?;
        let Some(input) = self.input_of(to) else { return Err(Refused::Missing) };
        let start = self.def(to.node).and_then(|d| d.wire_start(to.input, self.places(to).len()));
        let wire = Wire { from, to, v: start.unwrap_or_else(|| defaults(&input.per_wire)) };
        match self.places(to).first() {
            Some(&i) if !input.many => self.wires[i] = wire,
            _ => self.wires.push(wire),
        }
        Ok(())
    }

    /// Changes a box's settings, or the settings of the `place`-th wire into an input.
    pub fn set(&mut self, node: BoxId, v: Params) {
        if let Some(n) = self.nodes.iter_mut().find(|n| n.id == node) {
            n.v = v;
        }
    }
    /// Puts another file in a second file's box, keeping its place, wires and size.
    pub fn set_file(&mut self, node: BoxId, file: FileId) {
        if let Some(n) = self.nodes.iter_mut().find(|n| n.id == node && matches!(n.what, What::File(FileSpec::Fixed(_)))) {
            n.what = What::File(FileSpec::Fixed(file));
        }
    }
    /// Replaces the definition of a box, keeping its id, wires, place, size, label and on/off. Its
    /// settings are fitted to the new definition: one with the same label stays, one the new
    /// definition lacks is dropped, and one it adds is at its default.
    pub fn set_def(&mut self, node: BoxId, def: Arc<dyn BoxDef>) {
        let Some(n) = self.nodes.iter_mut().find(|n| n.id == node) else { return };
        let old: Vec<(&'static str, crate::filters::Value)> = match &n.what {
            What::Box(d) => d.params(&[]).iter().map(|p| p.label).zip(n.v.iter().cloned()).collect(),
            _ => return,
        };
        n.v = def.params(&[]).iter().map(|p| old.iter().find(|(l, _)| *l == p.label).map_or_else(|| p.default.clone(), |(_, v)| v.clone())).collect();
        n.what = What::Box(def);
    }
    pub fn set_wire(&mut self, to: InRef, place: usize, v: Params) {
        if let Some(&i) = self.places(to).get(place) {
            self.wires[i].v = v;
        }
    }
    /// Switches a box on or off. Only a box with a main input can be switched off, and one
    /// with none is left as it is.
    pub fn set_on(&mut self, node: BoxId, on: bool) {
        let can = self.def(node).is_none_or(|d| d.main_input().is_some()) && (on || self.main_of(node).is_some());
        if let Some(n) = self.nodes.iter_mut().find(|n| n.id == node && can) {
            n.on = on;
        }
    }
    /// Moves a node on the canvas, or sets how much of it is drawn (`Node::size`).
    pub fn set_pos(&mut self, node: BoxId, pos: [f32; 2]) {
        if let Some(n) = self.nodes.iter_mut().find(|n| n.id == node) {
            n.pos = pos;
        }
    }
    pub fn set_size(&mut self, node: BoxId, size: u8) {
        if let Some(n) = self.nodes.iter_mut().find(|n| n.id == node) {
            n.size = size;
        }
    }

    /// Removes the `place`-th wire into an input, or moves it among the wires of a `many` input.
    pub fn disconnect(&mut self, to: InRef, place: usize) {
        if let Some(&i) = self.places(to).get(place) {
            self.wires.remove(i);
        }
    }
    /// Removes every wire from an output.
    pub fn disconnect_from(&mut self, from: &OutRef) {
        self.wires.retain(|w| w.from != *from);
    }
    pub fn reorder(&mut self, to: InRef, place: usize, new_place: usize) {
        let at = self.places(to);
        if place >= at.len() {
            return;
        }
        let mut wires: Vec<Wire> = at.iter().map(|&i| self.wires[i].clone()).collect();
        let moved = wires.remove(place);
        wires.insert(new_place.min(wires.len()), moved);
        for (&i, w) in at.iter().zip(wires) {
            self.wires[i] = w;
        }
    }

    /// Removes a box. If it had a main input, whatever read an output of that input's kind now
    /// reads what the box read.
    fn remove(&mut self, node: BoxId) {
        let mut kept = Vec::new();
        for w in &self.wires {
            if w.to.node == node {
                continue;
            }
            if let Some(from) = self.without(node, &w.from) {
                kept.push(Wire { from, to: w.to, v: w.v.clone() });
            }
        }
        self.wires = kept;
        self.nodes.retain(|n| n.id != node);
    }

    /// Puts a box on the `place`-th wire into an input: the wire goes into the box's main input
    /// and leaves by its first output. Nothing is done for a node with no main input or whose
    /// number is in the graph already.
    pub fn insert_on(&mut self, to: InRef, place: usize, node: Node) -> Result<(), Refused> {
        let (Some(&at), Some(input)) = (self.places(to).get(place), self.input_of(to)) else { return Err(Refused::Missing) };
        let What::Box(def) = &node.what else { return Ok(()) };
        if self.node(node.id).is_some() {
            return Ok(());
        }
        if self.splice(at, &input, node.id, def, &node.v)? {
            self.nodes.push(node);
        }
        Ok(())
    }

    /// Puts a box that is in the graph already, with no wires, on the `place`-th wire into an
    /// input, as [`Graph::insert_on`] does a new one. Nothing is done for a box with wires or no
    /// main input, or for a file.
    pub fn put_on(&mut self, to: InRef, place: usize, id: BoxId) -> Result<(), Refused> {
        let (Some(&at), Some(input)) = (self.places(to).get(place), self.input_of(to)) else { return Err(Refused::Missing) };
        let Some(node) = self.node(id) else { return Err(Refused::Missing) };
        let What::Box(def) = &node.what else { return Ok(()) };
        if self.wires.iter().any(|w| w.from.node == id || w.to.node == id) {
            return Ok(());
        }
        let (def, v) = (def.clone(), node.v.clone());
        self.splice(at, &input, id, &def, &v)?;
        Ok(())
    }

    /// The wire at `at`, which goes into `input`, now goes into the box's main input and comes
    /// from the box's first output, where it was. False if the box has no main input.
    fn splice(&mut self, at: usize, input: &InputDef, id: BoxId, def: &Arc<dyn BoxDef>, v: &Params) -> Result<bool, Refused> {
        let inputs = def.inputs();
        let Some(main) = def.follows().and_then(|m| inputs.get(m)) else { return Ok(false) };
        let Some(first) = def.outputs(v, &vec![Vec::new(); inputs.len()]).into_iter().next() else { return Ok(false) };
        if main.kind != input.kind {
            return Err(Refused::Kind { from: input.kind, to: main.kind });
        }
        if first.kind != input.kind {
            return Err(Refused::Kind { from: first.kind, to: input.kind });
        }
        // The wire into `to` keeps its place and its settings there, and now comes from the box.
        let from = std::mem::replace(&mut self.wires[at].from, OutRef { node: id, output: first.key });
        self.wires.push(Wire { from, to: InRef { node: id, input: main.key }, v: defaults(&main.per_wire) });
        Ok(true)
    }

    /// Moves a row of a list to another place in it. Anything else that reads the moved box goes
    /// on reading it. A side wire that the move would turn into a loop (a Blend moved below the
    /// row its "With" reads) is removed, as the choice falls back for a layer. Gives the wires
    /// removed. Each row still leaves by the output it left by, so when the last row changes the
    /// list ends at the new last row's. Nothing is done if the rows would no longer fit each
    /// other's kinds.
    pub fn move_row(&mut self, end: &OutRef, row: usize, to: usize) -> Vec<Wire> {
        let route = self.route(end);
        let n = route.rows.len();
        if row >= n || to.min(n - 1) == row {
            return Vec::new();
        }
        // A row that makes another kind of thing stays where it is.
        if self.changes_kind(route.rows[row].node) {
            return Vec::new();
        }
        let mut order: Vec<&Row> = route.rows.iter().collect();
        let moved = order.remove(row);
        order.insert(to.min(n - 1), moved);
        // What each row reads by its main input now.
        let reads: Vec<Option<OutRef>> = (0..n).map(|k| if k == 0 { route.start.clone() } else { Some(OutRef { node: order[k - 1].node, output: order[k - 1].leaves_by.clone() }) }).collect();
        let mains: Vec<(InRef, DataKind)> = order.iter().filter_map(|r| self.main_of(r.node)).collect();
        if mains.len() != n || mains.iter().zip(&reads).any(|(m, from)| from.as_ref().and_then(|f| self.kind_of(f)).is_some_and(|k| k != m.1)) {
            return Vec::new();
        }
        for ((main, _), from) in mains.iter().zip(reads) {
            match (self.places(*main).first().copied(), from) {
                (Some(i), Some(from)) => self.wires[i].from = from,
                (Some(i), None) => drop(self.wires.remove(i)),
                (None, Some(from)) => {
                    let v = self.input_of(*main).map_or_else(Vec::new, |i| defaults(&i.per_wire));
                    self.wires.push(Wire { from, to: *main, v });
                }
                (None, None) => {}
            }
        }
        // Any loop made goes through a wire into a row that isn't the one its list follows.
        // Those into the moved row are tried first.
        let rows: HashSet<BoxId> = order.iter().map(|r| r.node).collect();
        let mut removed = Vec::new();
        for into_moved in [true, false] {
            let mut i = 0;
            while i < self.wires.len() {
                let w = &self.wires[i];
                let side = rows.contains(&w.to.node) && (w.to.node == moved.node) == into_moved && !self.is_main_wire(i);
                if side && (w.from.node == w.to.node || self.reaches(w.to.node, w.from.node)) {
                    removed.push(self.wires.remove(i));
                } else {
                    i += 1;
                }
            }
        }
        removed
    }

    /// What every output will be, from what the files are: the outputs of each node in turn, a
    /// box's Removed last. A box switched off gives what its main input will be. How many frames
    /// an image has is the file's, and follows the wires from there ([`Frames`]).
    pub fn shapes(&self, files: &dyn Files, following: Option<&FileId>) -> Vec<(OutRef, OutputDef, Shape)> {
        let mut done = HashMap::new();
        for n in &self.nodes {
            self.shapes_into(n.id, files, following, &mut done);
        }
        let mut out = Vec::new();
        for n in &self.nodes {
            for (def, shape) in done.remove(&n.id).unwrap_or_default() {
                out.push((OutRef { node: n.id, output: def.key.clone() }, def, shape));
            }
        }
        out
    }

    /// The outputs of one node into `done`, after those of everything it reads.
    pub(super) fn shapes_into(&self, id: BoxId, files: &dyn Files, following: Option<&FileId>, done: &mut HashMap<BoxId, Vec<(OutputDef, Shape)>>) {
        let Some(node) = self.node(id) else { return };
        if done.contains_key(&id) {
            return;
        }
        let out = match &node.what {
            What::File(FileSpec::Follow) => following.map_or_else(Vec::new, |f| files.outputs(f)),
            What::File(FileSpec::Fixed(f)) => files.outputs(f),
            What::Box(def) => {
                for w in self.wires.iter().filter(|w| w.to.node == id) {
                    self.shapes_into(w.from.node, files, following, done);
                }
                let feeds = self.feeds(id, def, &|o| done.get(&o.node)?.iter().find(|d| d.0.key == o.output).map(|d| d.1.clone()));
                let outs = def.outputs(&node.v, &feeds);
                // Each output's shape, where the box gives one of the output's kind.
                let known = |o: OutputDef, s: Option<Shape>| {
                    let s = s.filter(|s| s.kind() == o.kind).unwrap_or(Shape::Unknown(o.kind));
                    (o, s)
                };
                let mut out: Vec<(OutputDef, Shape)> = if node.on || def.main_input().is_none() {
                    let mut shapes = def.shapes(&node.v, &feeds).into_iter();
                    // How many frames the outputs of a box that works frame by frame have is
                    // worked out here, not by the box: the most of what is wired into it, where a
                    // single image serves every frame; or as many as it picks.
                    let frames = match def.frames(&node.v, &feeds) {
                        Frames::Each => feeds.iter().flatten().filter_map(|f| if let Shape::Image { frames, .. } = f.shape { Some(frames) } else { None }).max(),
                        Frames::Picked { count, .. } => Some(count.max(1)),
                        Frames::Series { .. } => None,
                    };
                    let counted = |(o, mut s): (OutputDef, Shape)| {
                        if let (Shape::Image { frames: of, .. }, Some(n)) = (&mut s, frames) {
                            *of = n;
                        }
                        (o, s)
                    };
                    outs.into_iter().map(|o| counted(known(o, shapes.next()))).collect()
                } else {
                    let passed = def.main_input().and_then(|m| feeds.get(m)?.first()).map(|f| f.shape.clone());
                    outs.into_iter().map(|o| known(o, passed.clone())).collect()
                };
                if let Some(from) = def.removed_from(&node.v, &feeds) {
                    if let Some(input) = def.inputs().get(from) {
                        let shape = feeds.get(from).and_then(|f| f.first()).map_or(Shape::Unknown(input.kind), |f| f.shape.clone());
                        out.push((OutputDef { key: REMOVED.to_string(), name: def.removed_name().to_string(), kind: input.kind }, shape));
                    }
                }
                out
            }
        };
        done.insert(id, out);
    }

    /// A point of one output carried to another: back along the wires to what the two share, and
    /// forward again, through crops, bins and rotations. None if they share nothing. `shapes`
    /// is what [`Graph::shapes`] gave: a crop or a rotation needs the size of what it works on.
    /// Where there are several ways back, the one a list follows (main inputs) is taken.
    pub fn map_point(&self, shapes: &[(OutRef, OutputDef, Shape)], from: &OutRef, to: &OutRef, p: [f64; 2]) -> Option<[f64; 2]> {
        // Every output behind `from`, with the point there.
        let mut behind: HashMap<OutRef, [f64; 2]> = HashMap::new();
        for (o, how) in self.walk_back(from) {
            let q = match how {
                None => p,
                Some((down, input)) => self.through(shapes, &down, input, behind[&down], true),
            };
            behind.insert(o, q);
        }
        // The nearest output behind `to` that is also behind `from`, and forward from it.
        let back = self.walk_back(to);
        let how: HashMap<&OutRef, &(OutRef, usize)> = back.iter().filter_map(|(o, how)| Some((o, how.as_ref()?))).collect();
        let mut at = back.iter().map(|b| &b.0).find(|o| behind.contains_key(*o))?;
        let mut q = behind[at];
        while let Some((down, input)) = how.get(at) {
            q = self.through(shapes, down, *input, q, false);
            at = down;
        }
        Some(q)
    }

    /// Every output reached going back along the wires from `start`, itself first, each after
    /// the one it was reached from. A box's main input is followed before its others.
    pub(super) fn walk_back(&self, start: &OutRef) -> Reached {
        let mut out: Reached = vec![(start.clone(), None)];
        let mut seen: HashSet<OutRef> = HashSet::from([start.clone()]);
        // Depth first, so that the way a list goes is found before a side wire's short cut.
        let mut stack = vec![start.clone()];
        while let Some(at) = stack.pop() {
            let Some((node, def)) = self.node(at.node).zip(self.def(at.node)) else { continue };
            let inputs = def.inputs();
            let main = def.main_input();
            let mut order: Vec<usize> = main.into_iter().chain((0..inputs.len()).filter(|i| Some(*i) != main)).collect();
            if at.output == REMOVED {
                order = def.removed_from(&node.v, &self.feeds(at.node, def, &|_| None)).into_iter().collect();
            }
            let mut found = Vec::new();
            for i in order {
                for w in self.wires_into(InRef { node: at.node, input: inputs[i].key }) {
                    if seen.insert(w.from.clone()) {
                        out.push((w.from.clone(), Some((at.clone(), i))));
                        found.push(w.from.clone());
                    }
                }
            }
            // The first found is walked first.
            stack.extend(found.into_iter().rev());
        }
        out
    }

    /// A point carried through one box, between its `input` and the output `out`.
    fn through(&self, shapes: &[(OutRef, OutputDef, Shape)], out: &OutRef, input: usize, p: [f64; 2], back: bool) -> [f64; 2] {
        let Some((node, def)) = self.node(out.node).zip(self.def(out.node)) else { return p };
        // Switched off it passes its input through; what it removed is the size of its input.
        if (!node.on && def.main_input().is_some()) || out.output == REMOVED {
            return p;
        }
        let feeds = self.feeds(out.node, def, &|o| shapes.iter().find(|s| s.0 == *o).map(|s| s.2.clone()));
        def.map_point(&node.v, &feeds, input, &out.output, p, back)
    }

    /// The fingerprint of one list: the same for two lists with the same boxes, settings and
    /// wires, whatever their boxes' numbers and places on the canvas.
    pub fn fingerprint_of(&self, end: &OutRef) -> u64 {
        self.fp_out(end, &mut HashMap::new())
    }

    fn fp_out(&self, o: &OutRef, memo: &mut HashMap<BoxId, u64>) -> u64 {
        let mut s = DefaultHasher::new();
        (self.fp_node(o.node, memo), &o.output).hash(&mut s);
        s.finish()
    }

    /// A number for a node and everything behind it.
    pub(super) fn fp_node(&self, id: BoxId, memo: &mut HashMap<BoxId, u64>) -> u64 {
        if let Some(k) = memo.get(&id) {
            return *k;
        }
        let mut s = DefaultHasher::new();
        match self.node(id).map(|n| (n, &n.what)) {
            None => 0u8.hash(&mut s),
            Some((_, What::File(FileSpec::Follow))) => 1u8.hash(&mut s),
            Some((_, What::File(FileSpec::Fixed(f)))) => (2u8, f).hash(&mut s),
            Some((n, What::Box(def))) => {
                (3u8, def.id(), def.state_key(), n.on, &n.label).hash(&mut s);
                hash_params(&n.v, &mut s);
                for input in def.inputs() {
                    let wires = self.wires_into(InRef { node: id, input: input.key });
                    (input.key, wires.len()).hash(&mut s);
                    for w in wires {
                        self.fp_out(&w.from, memo).hash(&mut s);
                        hash_params(&w.v, &mut s);
                    }
                }
            }
        }
        let k = s.finish();
        memo.insert(id, k);
        k
    }
}

impl Recipe {
    /// A graph with nothing looked at in it yet.
    pub fn new(graph: Graph) -> Recipe {
        let mut r = Recipe { graph, ..Default::default() };
        r.touch();
        r
    }
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    /// A number that every change to the recipe replaces with one no recipe has had. Two recipes
    /// with the same number are the same, one a `clone` of the other, so what was read from a
    /// recipe (a channel's list) stands for as long as the number does.
    pub fn stamp(&self) -> u64 {
        self.stamp
    }
    pub(super) fn touch(&mut self) {
        self.stamp = NEXT_STAMP.fetch_add(1, Ordering::Relaxed);
    }
    /// Every other change to the graph goes through here.
    pub fn edit<R>(&mut self, change: impl FnOnce(&mut Graph) -> R) -> R {
        self.touch();
        change(&mut self.graph)
    }
    /// Gives a box another definition, as one change ([`Graph::set_def`]).
    pub fn set_def(&mut self, node: BoxId, def: Arc<dyn BoxDef>) {
        self.edit(|g| g.set_def(node, def));
    }
    /// A change to where boxes are or how much of them is drawn. It leaves the stamp alone: a
    /// place on the canvas changes no list and no result. A box moved makes the recipe
    /// [`arranged`](Recipe::arranged).
    pub fn arrange(&mut self, change: impl FnOnce(&mut Graph)) {
        let before: Vec<[f32; 2]> = self.graph.nodes.iter().map(|n| n.pos).collect();
        change(&mut self.graph);
        let after: Vec<[f32; 2]> = self.graph.nodes.iter().map(|n| n.pos).collect();
        self.arranged |= before != after;
    }
    /// Lays the boxes out ([`Graph::tidy`]) without making the recipe arranged, for the window's
    /// own tidying.
    pub fn tidy(&mut self, size: &dyn Fn(&Node) -> [f32; 2]) {
        self.graph.tidy(size);
    }
    /// Whether a box has been moved by hand.
    pub fn arranged(&self) -> bool {
        self.arranged
    }
    /// Makes the recipe arranged: the boxes stay where they are, as when one has been moved.
    pub fn keep_arranged(&mut self) {
        self.arranged = true;
    }

    /// After a change made on the canvas: a channel's end is where the branch it was on now ends,
    /// so a box wired after the last one becomes the end, as a row added in the list does; an end
    /// whose list no longer starts at its channel goes back to where the channel's branch ends.
    /// The picture follows an end that moves.
    pub fn settle_ends(&mut self) {
        let g = &self.graph;
        let mut moved: Vec<(OutRef, OutRef)> = Vec::new();
        // A channel of the file that has a box wired from it and no end yet gets one where its branch ends.
        let mut fresh: Vec<End> = Vec::new();
        for w in g.wires() {
            let from_file = g.node(w.from.node).is_some_and(|n| matches!(n.what, What::File(FileSpec::Follow)));
            if from_file && !self.ends.iter().chain(&fresh).any(|e| e.channel == w.from) {
                fresh.push(End { channel: w.from.clone(), out: g.end_from(&w.from, &[]) });
            }
        }
        let mut ends: Vec<End> = self
            .ends
            .iter()
            .map(|e| {
                let route = g.route(&e.out);
                let prefer: Vec<BoxId> = route.rows.iter().map(|r| r.node).collect();
                let out = if route.start.as_ref() == Some(&e.channel) { g.end_from(&e.out, &prefer) } else { g.end_from(&e.channel, &prefer) };
                if out != e.out {
                    moved.push((e.out.clone(), out.clone()));
                }
                End { channel: e.channel.clone(), out }
            })
            .collect();
        if moved.is_empty() && fresh.is_empty() {
            return;
        }
        self.touch();
        ends.extend(fresh);
        self.ends = ends;
        if let Some(shown) = &self.shown {
            if let Some((_, new)) = moved.iter().find(|(old, _)| old == shown) {
                self.shown = Some(new.clone());
            }
        }
    }

    /// Whether the recipe is more than lines: lines are what the Filters list can hold, one line
    /// from each channel of the following file, through boxes that each have an input a list
    /// follows. A branch, a box that joins, a second file, a wire from another channel or a box
    /// with nothing wired in makes it a graph.
    pub fn is_graph(&self) -> bool {
        let g = &self.graph;
        if g.nodes.iter().filter(|n| matches!(n.what, What::File(_))).count() > 1 {
            return true;
        }
        for n in &g.nodes {
            match &n.what {
                What::File(FileSpec::Follow) => {}
                What::File(FileSpec::Fixed(_)) => return true,
                What::Box(_) => {
                    let Some((main, _)) = g.main_of(n.id) else { return true };
                    if g.places(main).is_empty() {
                        return true;
                    }
                }
            }
        }
        let mut read = HashSet::new();
        for (i, w) in g.wires.iter().enumerate() {
            let Some(to) = g.node(w.to.node) else { return true };
            if g.is_main_wire(i) {
                // A box is read by main inputs once; so is each channel of a file.
                let from_file = matches!(g.node(w.from.node).map(|n| &n.what), Some(What::File(_)));
                if !read.insert(if from_file { (w.from.node, w.from.output.clone()) } else { (w.from.node, String::new()) }) {
                    return true;
                }
            } else {
                // A side wire comes from the line its box is on, or from where that line starts.
                let route = g.route(&OutRef { node: to.id, output: String::new() });
                let above = route.rows.iter().any(|r| r.node == w.from.node && r.node != to.id);
                if !above && route.start.as_ref() != Some(&w.from) {
                    return true;
                }
            }
        }
        false
    }

    /// Adds a box that reads a line, by the Add menu's rule. `src` is the nearest output on the
    /// line, back from its end, of the kind the box's followed input takes.
    /// After the line's end: wired after it, and the new end. Else, if the box's first output is
    /// the kind of `src`: put on the wire that leaves `src` along the line. Else wired to `src`
    /// as a second reader, and shown. With no `src` the box is added with no wire. A box with no
    /// main input (Mix, Maths) is wired by its first input from the nearest output of that
    /// input's kind, as a second reader, and shown.
    pub fn add_reading(&mut self, line_end: &OutRef, node: Node, shapes: &[(OutRef, OutputDef, Shape)]) -> Added {
        let g = &self.graph;
        let id = node.id;
        let What::Box(def) = &node.what else { return Added::Unwired };
        let inputs = def.inputs();
        let joins = def.follows().is_none();
        let follows = def.follows().and_then(|f| inputs.get(f)).or_else(|| inputs.first());
        let first = def.outputs(&node.v, &vec![Vec::new(); inputs.len()]).into_iter().next();
        let src = follows.and_then(|f| g.nearest(line_end, f.kind, shapes).map(|s| (s, f.clone())));
        let Some((src, follows)) = src else {
            self.edit(|g| g.add(node));
            return Added::Unwired;
        };
        let to = InRef { node: id, input: follows.key };
        if src == *line_end && !joins {
            let ok = self.edit(|g| {
                g.add(node);
                g.connect(src.clone(), follows.kind, to).is_ok()
            });
            if ok {
                if let Some(first) = first {
                    let new_end = OutRef { node: id, output: first.key };
                    for e in self.ends.iter_mut().filter(|e| e.out == *line_end) {
                        e.out = new_end.clone();
                    }
                    if self.shown.as_ref() == Some(line_end) {
                        self.shown = Some(new_end);
                    }
                }
            }
            return Added::After;
        }
        if !joins && first.as_ref().is_some_and(|f| f.kind == follows.kind) {
            // The row that reads `src` along the line, by the input its list follows.
            let route = g.route(line_end);
            let after = if route.start.as_ref() == Some(&src) { Some(0) } else { route.rows.iter().position(|r| r.node == src.node && r.leaves_by == src.output).map(|k| k + 1) };
            if let Some((into, _)) = after.and_then(|k| route.rows.get(k)).and_then(|r| g.main_of(r.node)) {
                if self.edit(|g| g.insert_on(into, 0, node.clone())).is_ok() {
                    return Added::Between;
                }
            }
        }
        let shown = first.map(|f| OutRef { node: id, output: f.key });
        self.edit(|g| {
            g.add(node);
            let _ = g.connect(src, follows.kind, to);
        });
        if shown.is_some() {
            self.show(shown);
        }
        Added::Reader
    }

    pub fn ends(&self) -> &[End] {
        &self.ends
    }
    /// Where a channel's list ends, if it has one.
    pub fn end_of(&self, channel: &OutRef) -> Option<&OutRef> {
        self.ends.iter().find(|e| e.channel == *channel).map(|e| &e.out)
    }
    /// Sets where a channel's list ends.
    pub fn set_end(&mut self, channel: OutRef, out: OutRef) {
        self.touch();
        match self.ends.iter_mut().find(|e| e.channel == channel) {
            Some(e) => e.out = out,
            None => self.ends.push(End { channel, out }),
        }
    }
    pub fn shown(&self) -> Option<&OutRef> {
        self.shown.as_ref()
    }
    /// What the picture shows when that is not a channel's end, or None for a channel's end.
    pub fn show(&mut self, shown: Option<OutRef>) {
        self.touch();
        self.shown = shown;
    }

    /// Moves a row of a list to another place in it ([`Graph::move_row`]). When the last row
    /// changes, the channel's end and the picture move to the new last row with it.
    pub fn move_row(&mut self, end: &OutRef, row: usize, to: usize) -> Vec<Wire> {
        self.touch();
        let before = self.graph.route(end);
        let removed = self.graph.move_row(end, row, to);
        let n = before.rows.len();
        if row < n {
            let mut order: Vec<&Row> = before.rows.iter().collect();
            let moved = order.remove(row);
            order.insert(to.min(n - 1), moved);
            let new_end = OutRef { node: order[n - 1].node, output: order[n - 1].leaves_by.clone() };
            // The rows are in the new order only if the move was made.
            let made = self.graph.route(&new_end).rows.iter().map(|r| r.node).eq(order.iter().map(|r| r.node));
            if made && new_end != *end {
                for e in self.ends.iter_mut().filter(|e| e.out == *end) {
                    e.out = new_end.clone();
                }
                if self.shown.as_ref() == Some(end) {
                    self.shown = Some(new_end);
                }
            }
        }
        removed
    }

    /// Removes a box. An end or a picture on it moves to what the box read, or is dropped.
    pub fn remove(&mut self, node: BoxId) {
        self.touch();
        let g = &self.graph;
        self.ends = self.ends.iter().filter_map(|e| Some(End { channel: g.without(node, &e.channel)?, out: g.without(node, &e.out)? })).collect();
        self.shown = self.shown.take().and_then(|o| g.without(node, &o));
        self.fitted.retain(|f| f.0 != node);
        self.graph.remove(node);
    }

    /// A copy with new numbers for its boxes (for the next file), ends and picture included.
    pub fn copied(&self) -> Recipe {
        self.copied_by().0
    }

    /// [`Recipe::copied`], with the new number of each box by its old one.
    pub(super) fn copied_by(&self) -> (Recipe, HashMap<BoxId, BoxId>) {
        let ids: HashMap<BoxId, BoxId> = self.graph.nodes.iter().map(|n| (n.id, BoxId::fresh())).collect();
        let id = |old: BoxId| ids.get(&old).copied().unwrap_or(old);
        let out = |o: &OutRef| OutRef { node: id(o.node), output: o.output.clone() };
        let copy = Recipe {
            graph: Graph {
                nodes: self.graph.nodes.iter().map(|n| Node { id: id(n.id), ..n.clone() }).collect(),
                wires: self.graph.wires.iter().map(|w| Wire { from: out(&w.from), to: InRef { node: id(w.to.node), input: w.to.input }, v: w.v.clone() }).collect(),
            },
            ends: self.ends.iter().map(|e| End { channel: out(&e.channel), out: out(&e.out) }).collect(),
            shown: self.shown.as_ref().map(out),
            fitted: self.fitted.iter().map(|f| (id(f.0), f.1.clone())).collect(),
            arranged: self.arranged,
            made_on: None,
            stamp: NEXT_STAMP.fetch_add(1, Ordering::Relaxed),
        };
        (copy, ids)
    }

    /// A number that is the same for two recipes with the same boxes, settings, wires, ends and
    /// picture, whatever their boxes' numbers and places on the canvas: for undo and Keep filters
    /// to know whether anything changed.
    pub fn fingerprint(&self) -> u64 {
        self.print(true)
    }

    /// [`Recipe::fingerprint`] with what the picture shows left out: looking at another box
    /// changes no filter, so it is no step of undo.
    pub fn fingerprint_of_work(&self) -> u64 {
        self.print(false)
    }

    fn print(&self, with_shown: bool) -> u64 {
        let g = &self.graph;
        let mut memo = HashMap::new();
        // Each node with everything behind it, which takes in every wire; then the ends.
        let mut nodes: Vec<u64> = g.nodes.iter().map(|n| g.fp_node(n.id, &mut memo)).collect();
        nodes.sort_unstable();
        let mut ends: Vec<(u64, u64)> = self.ends.iter().map(|e| (g.fp_out(&e.channel, &mut memo), g.fp_out(&e.out, &mut memo))).collect();
        ends.sort_unstable();
        let shown = self.shown.as_ref().filter(|_| with_shown).map(|o| g.fp_out(o, &mut memo));
        let mut s = DefaultHasher::new();
        (nodes, ends, shown).hash(&mut s);
        s.finish()
    }

    /// One list copied onto another output (a change of channel that keeps the filters), and
    /// made that channel's end. A side wire from a row of the list, or from what the list started
    /// from, goes to the copy; one from anywhere else stays on what it read.
    pub fn copy_route(&mut self, end: &OutRef, onto: OutRef) -> OutRef {
        let g = &self.graph;
        let route = g.route(end);
        let ids: HashMap<BoxId, BoxId> = route.rows.iter().map(|r| (r.node, BoxId::fresh())).collect();
        let out = |o: &OutRef| match ids.get(&o.node) {
            Some(id) => OutRef { node: *id, output: o.output.clone() },
            None if route.start.as_ref() == Some(o) => onto.clone(),
            None => o.clone(),
        };
        let mut nodes = Vec::new();
        let mut wires = Vec::new();
        for r in &route.rows {
            let Some(n) = g.node(r.node) else { continue };
            nodes.push(Node { id: ids[&r.node], pos: [n.pos[0], n.pos[1] + COPY_STEP], ..n.clone() });
            wires.extend(g.wires.iter().filter(|w| w.to.node == r.node).map(|w| Wire { from: out(&w.from), to: InRef { node: ids[&r.node], input: w.to.input }, v: w.v.clone() }));
        }
        // A list that started from nothing starts from the output all the same.
        if let (None, Some((main, _))) = (&route.start, route.rows.first().and_then(|r| g.main_of(r.node))) {
            let v = g.input_of(main).map_or_else(Vec::new, |i| defaults(&i.per_wire));
            wires.push(Wire { from: onto.clone(), to: InRef { node: ids[&main.node], input: main.input }, v });
        }
        let new_end = route.rows.last().map_or_else(|| onto.clone(), |r| OutRef { node: ids[&r.node], output: r.leaves_by.clone() });
        self.graph.nodes.extend(nodes);
        self.graph.wires.extend(wires);
        self.set_end(onto, new_end.clone());
        new_end
    }

    /// Pastes boxes copied with [`Graph::copy_of`], new numbers for each, the top left of them at
    /// `at` on the canvas. A wire between two of them is remade between the new two. A wire that
    /// came in from outside is remade if what it read is in this graph (the same box, or the same
    /// file box), or, if it read a channel of a file, from the channel of that name (one of
    /// `channels`) of this graph's following file; otherwise it is dropped. Gives the new
    /// numbers, in the order the boxes were copied.
    pub fn paste(&mut self, clip: &Clip, at: [f32; 2], channels: &[String]) -> Vec<BoxId> {
        if clip.nodes.is_empty() {
            return Vec::new();
        }
        self.touch();
        let corner = clip.corner();
        let ids: HashMap<BoxId, BoxId> = clip.nodes.iter().map(|n| (n.id, BoxId::fresh())).collect();
        let follow = self.graph.nodes.iter().find(|n| matches!(n.what, What::File(FileSpec::Follow))).map(|n| n.id);
        for n in &clip.nodes {
            self.graph.nodes.push(Node { id: ids[&n.id], pos: [n.pos[0] - corner[0] + at[0], n.pos[1] - corner[1] + at[1]], size: n.size.min(1), ..n.clone() });
        }
        for w in &clip.inside {
            self.graph.wires.push(Wire { from: OutRef { node: ids[&w.from.node], output: w.from.output.clone() }, to: InRef { node: ids[&w.to.node], input: w.to.input }, v: w.v.clone() });
        }
        for i in &clip.incoming {
            let from = if self.graph.node(i.wire.from.node).is_some() {
                Some(i.wire.from.clone())
            } else if i.from_file && channels.contains(&i.wire.from.output) {
                follow.map(|f| OutRef { node: f, output: i.wire.from.output.clone() })
            } else {
                None
            };
            if let Some(from) = from {
                self.graph.wires.push(Wire { from, to: InRef { node: ids[&i.wire.to.node], input: i.wire.to.input }, v: i.wire.v.clone() });
            }
        }
        clip.nodes.iter().map(|n| ids[&n.id]).collect()
    }

    /// On a new file. A wire or an end on a channel the new file has under the same name stays;
    /// otherwise it goes to the channel in the same place; if there is none it is left broken
    /// (a wire) or dropped (an end). Gives the wires left broken. Nothing that changes nothing
    /// is a change to the recipe.
    ///
    /// A channel's place is its place in the file the recipe was fitted to before, so a recipe
    /// is fitted to its first file too. Two ends brought to one channel: the one there by name
    /// stays. A file whose outputs aren't known yet changes nothing.
    pub fn refit(&mut self, files: &dyn Files, following: Option<&FileId>) -> Vec<Wire> {
        let state = |r: &Recipe| (r.graph.wires.iter().map(|w| w.from.clone()).collect::<Vec<_>>(), r.ends.iter().map(|e| (e.channel.clone(), e.out.clone())).collect::<Vec<_>>(), r.shown.clone(), r.fitted.clone());
        let before = state(self);
        let mut broken = Vec::new();
        let boxes: Vec<(BoxId, FileSpec)> = self.graph.nodes.iter().filter_map(|n| if let What::File(f) = &n.what { Some((n.id, f.clone())) } else { None }).collect();
        for (id, spec) in boxes {
            let file = match &spec {
                FileSpec::Follow => following,
                FileSpec::Fixed(f) => Some(f),
            };
            let new: Vec<String> = file.map_or_else(Vec::new, |f| files.outputs(f).into_iter().map(|o| o.0.key).collect());
            if new.is_empty() {
                continue;
            }
            let old = self.fitted.iter().find(|f| f.0 == id).map_or_else(Vec::new, |f| f.1.clone());
            let named = |o: &OutRef| o.node != id || new.contains(&o.output);
            let fit = |o: &OutRef| -> Option<OutRef> {
                if named(o) {
                    return Some(o.clone());
                }
                let place = old.iter().position(|k| *k == o.output)?;
                Some(OutRef { node: id, output: new.get(place)?.clone() })
            };
            for w in self.graph.wires.iter_mut().filter(|w| w.from.node == id) {
                match fit(&w.from) {
                    Some(from) => w.from = from,
                    None => broken.push(w.clone()),
                }
            }
            let mut taken: HashSet<OutRef> = self.ends.iter().filter(|e| named(&e.channel)).map(|e| e.channel.clone()).collect();
            let mut ends = Vec::new();
            for e in &self.ends {
                let (Some(channel), Some(out)) = (fit(&e.channel), fit(&e.out)) else { continue };
                if named(&e.channel) || taken.insert(channel.clone()) {
                    ends.push(End { channel, out });
                }
            }
            self.ends = ends;
            self.shown = self.shown.take().and_then(|o| fit(&o));
            self.fitted.retain(|f| f.0 != id);
            self.fitted.push((id, new));
        }
        if state(self) != before {
            self.touch();
        }
        broken
    }
}
