//! What the window asks of a graph, and what comes back.

use std::sync::Arc;
use std::time::Instant;

use super::data::{Data, Image};
use super::graph::{BoxId, FileId, Files, Graph, OutRef};

/// The part of the image on screen, in image pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnScreen {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Asked {
    Output(OutRef),
    /// The first minus the second: the Residual over several rows of a list.
    Difference(OutRef, OutRef),
}

/// One picture on screen and what it needs: a quick result first, then full size, with the
/// numbers the contrast needs. Everything asked for in one picture comes back at the same level of
/// detail and over the same part, so Before, After and their difference line up.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// The first leads: when it is already worked out the picture comes at full size at once,
    /// and when it can have no quick result the picture has none.
    pub asks: Vec<Asked>,
    /// Which frame of a series.
    pub frame: usize,
    pub on_screen: Option<OnScreen>,
}

/// What the window asks for. A newer request replaces an older one.
pub struct Request {
    pub graph: Arc<Graph>,
    pub files: Arc<dyn Files>,
    /// The file the browser was on when this was asked: what a `FileSpec::Follow` box reads.
    pub following: Option<FileId>,
    /// The pictures on screen, most wanted first.
    pub pictures: Vec<Picture>,
    /// Small pictures for boxes on the canvas, made last: each output, the frame, and how many
    /// pixels across at most.
    pub small: Vec<(OutRef, usize, u32)>,
    /// The settings have stopped changing: go on to full size.
    pub settled: bool,
}

/// Why an output isn't there.
#[derive(Clone, Debug, PartialEq)]
pub enum Absent {
    Failed(String),
    /// It runs only on Run, and hasn't been.
    NotRun,
    /// An input has no wire (`because` is the box itself), or what is wired in is absent
    /// (`because` is the box that failed or hasn't run). An optional input counts once it is wired.
    NoInput { because: BoxId },
    /// It is being worked out in the background, with no earlier result to show meanwhile.
    Working,
}

/// For an image's contrast: a sorted sample, a histogram and its range, and a 4 x 4 shrunk copy.
#[derive(Clone)]
pub struct Stats {
    pub sorted: Vec<f32>,
    pub hist: Vec<u32>,
    pub hist_range: (f32, f32),
    pub small: (Vec<f32>, (usize, usize)),
}

/// One thing asked for, ready to show.
#[derive(Clone)]
pub struct Shown {
    /// Which picture of the request, and which of its asks.
    pub picture: usize,
    pub ask: usize,
    /// The same number means the same data: it names the finished result at full size, and
    /// `full` says whether this is it.
    pub key: u64,
    /// False for a quick result.
    pub full: bool,
    pub data: Result<Data, Absent>,
    pub stats: Option<Stats>,
    /// Taken from the cache; and the time spent working it out.
    pub cached: bool,
    pub work_ms: f64,
}

/// How one box stands in a result. Only boxes with something to say are listed.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxState {
    pub node: BoxId,
    pub error: Option<String>,
    pub note: Option<String>,
    /// It failed or hasn't been run, and passed its main input through.
    pub passed: bool,
}

/// A file's scan or spectrum image being read for the request.
#[derive(Clone)]
pub struct Reading {
    /// The file's box, the file and the output being read.
    pub node: BoxId,
    pub file: FileId,
    pub output: String,
    /// How far it has got, 0 to 1, and what to say it is doing.
    pub frac: f32,
    pub what: String,
    /// For a scan, each pattern's total so far as an image of the scan, made every 250 ms.
    pub totals: Option<Image>,
}

/// Results for a request. They come in parts: the pictures' quick results, their full ones, then
/// the small pictures. Each carries the latest for every ask so far, so the newest is all the
/// window needs.
pub struct Results {
    /// Identifies the request: the graph's boxes that matter and what was wanted.
    pub content: u64,
    pub shown: Vec<Shown>,
    /// Each with the name of the result it is of (the one the same output has at full size), so
    /// that a caller keeps a picture until the name changes.
    pub small: Vec<(OutRef, u64, Image)>,
    pub boxes: Vec<BoxState>,
    /// The files' scans and spectrum images that the request needs and that are being read.
    pub reading: Vec<Reading>,
    /// From the request to this result, and when.
    pub ms: f64,
    pub at: Instant,
}

/// How a box that runs on Run stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunStatus {
    pub running: bool,
    /// Waiting for its turn (`running` is true too).
    pub queued: bool,
    /// How many results it has handed over.
    pub iterations: u64,
    /// Its result still goes with its settings and what is wired into it.
    pub current: bool,
    /// The latest result is its finished one, not a quick one.
    pub complete: bool,
}
