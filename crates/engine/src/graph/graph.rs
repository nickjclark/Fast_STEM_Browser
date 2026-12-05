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

mod edit;
mod recipe;
