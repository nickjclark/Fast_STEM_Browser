//! Works out what is asked of a graph, in the background.
//!
//! The window hands over a [`Request`] ([`Engine::submit`], which never waits for image work) and
//! collects [`Results`] with [`Engine::poll`]. A newer request stops older work. Each picture
//! gets a quick result first (the part on screen at full size, or the whole image reduced), then
//! the full-size one once the settings have stopped changing.
//!
//! Each result is kept under a name made from what produced it: the file, or the box with its
//! settings and the names of what is wired into it. So changing a box works out again only what
//! reads it, two boxes with the same settings on the same input share one result, and switching
//! a box off and on is instant. What is kept has a size limit, and the results unused longest go
//! first.
//!
//! Not here yet: boxes that run in the background ([`Runs::Background`]) and boxes that work on
//! a whole series ([`Frames::Picked`], [`Frames::Series`]). An output of one is absent, with the
//! reason.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::ask::{Absent, Asked, BoxState, Picture, Request, Results, RunStatus, Shown, Stats};
use super::data::{Data, Feed, Image, Part, Shape, Values};
use super::def::{BoxDef, Frames, In, Job, Made, OutputDef, Pass, Runs, Wired};
use super::graph::{BoxId, FileId, FileSpec, Files, Graph, InRef, Node, OutRef, REMOVED, What};
use crate::layers::engine::display_stats;
use crate::layers::{Cancelled, Channels, FilterError, ImageInfo, NoChannels, Params, Plane, Quality, SlowReport, Stop, WeakData, dsp, guarded, hash_params};

/// Images up to this many pixels skip the quick result: the full one is about as quick.
const PREVIEW_ABOVE: usize = 1_300_000;
/// Reduced copies aim for about this many pixels.
const PREVIEW_PIXELS: f64 = 1_050_000.0;
/// A part on screen up to this size is worked out at full size as the quick result.
const REGION_MAX: f64 = 1_600_000.0;
/// The most pixels around the part on screen that a quick result of it may need.
const MARGIN_MAX: usize = 256;
/// Start the full-size result this long after the last change, even during a drag.
const SETTLE: Duration = Duration::from_millis(150);
/// Default limit on results kept.
pub const DEFAULT_BUDGET: usize = 4 << 30;
/// What every ask of a request is absent with after a crash outside any one box.
pub const CRASHED: &str = "Filters crashed";
/// Finished results of boxes that run on Run, kept for images other than the one shown.
const OTHER_IMAGES_KEPT: usize = 4;

/// How much of an image a pass works on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Level {
    Full,
    /// The whole image, one pixel for every so many each way.
    Reduced(u32),
    /// A part of it at full size, in full-size pixels.
    Crop { x0: u32, y0: u32, w: u32, h: u32 },
}

fn h(x: impl Hash) -> u64 {
    let mut s = DefaultHasher::new();
    x.hash(&mut s);
    s.finish()
}

/// The name of a file's output: the file, its version, the output and, if it has more than one,
/// the frame.
fn file_name(file: &FileId, output: &str, frame: Option<usize>) -> u64 {
    h(("file", file.key, file.version, output, frame))
}

/// A full-size result's name at a level.
fn level_name(full: u64, lv: Level) -> u64 {
    if lv == Level::Full { full } else { h((full, lv)) }
}

/// Something at full size brought to a level. Only an image has levels.
fn derive(d: &Data, lv: Level) -> Data {
    let Data::Image(i) = d else { return d.clone() };
    match lv {
        Level::Full => d.clone(),
        Level::Reduced(k) => {
            let (data, w, h) = dsp::box_down(&i.data, i.w, i.h, k as usize);
            Data::Image(Image { data: data.into(), w, h, part: Part { rect: i.part.rect, step: i.part.step * k as usize }, ..i.clone() })
        }
        Level::Crop { x0, y0, w, h } => {
            let (x0, y0, w, h) = (x0 as usize, y0 as usize, w as usize, h as usize);
            let data = dsp::crop(&i.data, i.w, x0, y0, w, h);
            Data::Image(Image { data: data.into(), w, h, part: Part { rect: [x0, y0, x0 + w, y0 + h], step: 1 }, ..i.clone() })
        }
    }
}

/// An image with pixels of its own: itself when they are, or its frame copied out of its series.
fn own(d: Data) -> Data {
    match d {
        Data::Image(i) if !i.data.is_whole() => Data::Image(Image { data: i.data.to_vec().into(), ..i }),
        d => d,
    }
}

fn bytes_of(d: &Data) -> usize {
    match d {
        Data::Image(i) => i.data.len() * 4,
        Data::Colour(c) => c.px.len(),
        _ => 0,
    }
}

/// The same data, not a copy of it.
fn same_data(a: &Data, b: &Data) -> bool {
    match (a, b) {
        (Data::Image(a), Data::Image(b)) => a.data.same(&b.data),
        (Data::Colour(a), Data::Colour(b)) => Arc::ptr_eq(a, b),
        (Data::SpectrumImage(a), Data::SpectrumImage(b)) => Arc::ptr_eq(a, b),
        (Data::FourD(a), Data::FourD(b)) => Arc::ptr_eq(&a.held, &b.held),
        (Data::Spectrum(a), Data::Spectrum(b)) => Arc::ptr_eq(a, b),
        (Data::Model(a), Data::Model(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

/// What some data is, as a box is told of what is wired into it.
fn shape_of(d: &Data) -> Shape {
    match d {
        Data::Image(i) => Shape::Image { info: (*i.info).clone(), frames: i.frames, values: i.values.clone() },
        Data::Colour(c) => Shape::Colour { w: c.w, h: c.h },
        d => Shape::Unknown(d.kind()),
    }
}

/// The first minus the second, for two images of one size and pixel size: across a crop, bin or
/// rotation the same pixel is not the same place.
fn difference(a: &Data, b: &Data) -> Result<Data, String> {
    let (Data::Image(a), Data::Image(b)) = (a, b) else { return Err("not two images".into()) };
    if (a.info.w, a.info.h, a.info.scale) != (b.info.w, b.info.h, b.info.scale) || (a.w, a.h) != (b.w, b.h) {
        return Err("sizes differ".into());
    }
    let diff: Vec<f32> = a.data.par_iter().zip(b.data.par_iter()).map(|(x, y)| x - y).collect();
    Ok(Data::Image(Image { data: diff.into(), w: a.w, h: a.h, frames: 1, part: b.part, info: b.info.clone(), values: a.values.clone() }))
}

/// Why something isn't there, while it is looked for.
#[derive(Clone)]
enum Miss {
    /// No such box, or no such output of it.
    Gone,
    Absent(Absent),
}

impl Miss {
    /// As the box `reader` sees it, wired in from `from`.
    fn read_by(self, reader: BoxId, from: BoxId) -> Absent {
        match self {
            Miss::Gone => Absent::NoInput { because: reader },
            Miss::Absent(Absent::NoInput { because }) => Absent::NoInput { because },
            Miss::Absent(_) => Absent::NoInput { because: from },
        }
    }
    /// As the window sees it, having asked for an output of `node`.
    fn asked(self, node: BoxId) -> Absent {
        match self {
            Miss::Gone => Absent::NoInput { because: node },
            Miss::Absent(a) => a,
        }
    }
}

type Got = Result<Data, Miss>;

struct Req {
    graph: Arc<Graph>,
    files: Arc<dyn Files>,
    pictures: Vec<Picture>,
    small: Vec<(OutRef, usize, u32)>,
    /// Each file box's file and what it gives.
    filed: HashMap<BoxId, (FileId, Vec<(OutputDef, Shape)>)>,
    /// What every output will be, worked out when first needed.
    shapes: OnceLock<Vec<(OutRef, OutputDef, Shape)>>,
    following: Option<FileId>,
    /// What [`Results::content`] carries.
    content: u64,
    /// Everything behind what is asked. While it stays the same, work in hand is still wanted.
    work: u64,
    at: Instant,
}

impl Req {
    fn new(r: Request) -> Req {
        let mut filed = HashMap::new();
        for n in r.graph.nodes() {
            let file = match &n.what {
                What::File(FileSpec::Follow) => r.following.clone(),
                What::File(FileSpec::Fixed(f)) => Some(f.clone()),
                What::Box(_) => None,
            };
            if let Some(f) = file {
                let outs = r.files.outputs(&f);
                filed.insert(n.id, (f, outs));
            }
        }
        let mut req = Req { graph: r.graph, files: r.files, pictures: r.pictures, small: r.small, filed, shapes: OnceLock::new(), following: r.following, content: 0, work: 0, at: Instant::now() };
        // Both from names as they are before anything has been run, so neither changes as a
        // box that runs on Run gets on.
        let (mut content, mut behind) = (Vec::new(), Vec::new());
        for p in &req.pictures {
            let mut names = Names::new(&req, p.frame, None);
            content.push((0u8, p.frame as u64, p.asks.len() as u64));
            for a in &p.asks {
                let (tag, outs) = match a {
                    Asked::Output(o) => (1u8, vec![o]),
                    Asked::Difference(a, b) => (2u8, vec![a, b]),
                };
                for o in outs {
                    content.push((tag, names.name(o, Level::Full), 0));
                    let mut seen = Vec::new();
                    req.behind(o, &mut seen);
                    behind.extend(seen.iter().map(|o| names.name(o, Level::Full)));
                }
            }
        }
        for (o, frame, px) in &req.small {
            let mut names = Names::new(&req, *frame, None);
            content.push((3u8, names.name(o, Level::Full), *px as u64));
            let mut seen = Vec::new();
            req.behind(o, &mut seen);
            behind.extend(seen.iter().map(|o| names.name(o, Level::Full)));
        }
        behind.sort_unstable();
        behind.dedup();
        (req.content, req.work) = (h(content), h(behind));
        req
    }

    fn boxed(&self, id: BoxId) -> Option<(&Node, &Arc<dyn BoxDef>)> {
        let node = self.graph.node(id)?;
        match &node.what {
            What::Box(def) => Some((node, def)),
            What::File(_) => None,
        }
    }

    /// What the first wire into the `input`-th input of a box comes from.
    fn wired(&self, node: &Node, def: &Arc<dyn BoxDef>, input: usize) -> Option<OutRef> {
        let key = def.inputs().get(input)?.key;
        self.graph.wires_into(InRef { node: node.id, input: key }).first().map(|w| w.from.clone())
    }

    /// What a box switched off passes on: what its main input reads, if that has a wire. None
    /// for a box that is on, or has no main input.
    fn passed(&self, node: &Node, def: &Arc<dyn BoxDef>) -> Option<Option<OutRef>> {
        if node.on {
            return None;
        }
        def.main_input().map(|m| self.wired(node, def, m))
    }

    /// What each wire into each input of a box brings, as far as `shape` knows.
    fn feeds(&self, node: &Node, def: &Arc<dyn BoxDef>, shape: &dyn Fn(&OutRef) -> Option<Shape>) -> Vec<Vec<Feed>> {
        def.inputs().iter().map(|i| self.graph.wires_into(InRef { node: node.id, input: i.key }).into_iter().map(|w| Feed { shape: shape(&w.from).unwrap_or(Shape::Unknown(i.kind)), v: w.v.clone() }).collect()).collect()
    }

    /// What a box's Removed is made from: what its `removed_from` input reads, and its first
    /// output. None for a box that has no Removed.
    fn removed(&self, node: &Node, def: &Arc<dyn BoxDef>) -> Option<(Option<OutRef>, OutRef)> {
        let feeds = self.feeds(node, def, &|_| None);
        let from = def.removed_from(&node.v, &feeds)?;
        let first = def.outputs(&node.v, &feeds).into_iter().next()?;
        Some((self.wired(node, def, from), OutRef { node: node.id, output: first.key }))
    }

    /// Every output behind `start` into `seen`, itself first: what would be looked at to work
    /// it out.
    fn behind(&self, start: &OutRef, seen: &mut Vec<OutRef>) {
        if seen.contains(start) {
            return;
        }
        seen.push(start.clone());
        let Some((node, def)) = self.boxed(start.node) else { return };
        if let Some(main) = self.passed(node, def) {
            if let Some(from) = main {
                self.behind(&from, seen);
            }
        } else if start.output == REMOVED {
            if let Some((input, first)) = self.removed(node, def) {
                if let Some(from) = input {
                    self.behind(&from, seen);
                }
                self.behind(&first, seen);
            }
        } else {
            for i in def.inputs() {
                for w in self.graph.wires_into(InRef { node: node.id, input: i.key }) {
                    self.behind(&w.from, seen);
                }
            }
        }
    }

    fn shapes(&self) -> &[(OutRef, OutputDef, Shape)] {
        self.shapes.get_or_init(|| self.graph.shapes(&*self.files, self.following.as_ref()))
    }
    fn shape(&self, o: &OutRef) -> Option<&Shape> {
        self.shapes().iter().find(|s| s.0 == *o).map(|s| &s.2)
    }

    /// A file's output: the file, what the output will be, and which frame of it `frame` is.
    fn file_output(&self, o: &OutRef, frame: usize) -> Option<(&FileId, &Shape, Option<usize>)> {
        let (file, outs) = self.filed.get(&o.node)?;
        let shape = &outs.iter().find(|d| d.0.key == o.output)?.1;
        let frames = match shape {
            Shape::Image { frames, .. } => *frames,
            _ => 1,
        };
        Some((file, shape, (frames > 1).then(|| frame.min(frames - 1))))
    }

    /// The file outputs among `outs`, as the file's number, the output and the frame.
    fn homes(&self, outs: &[OutRef], frame: usize) -> Vec<(u64, String, usize)> {
        outs.iter().filter_map(|o| self.file_output(o, frame).map(|(f, _, k)| (f.key, o.output.clone(), k.unwrap_or(0)))).collect()
    }

    /// The file output a box's image comes from, back along main inputs: the file whose other
    /// channels the box may read.
    fn root(&self, id: BoxId) -> Option<OutRef> {
        let (mut node, mut def) = self.boxed(id)?;
        loop {
            let from = self.wired(node, def, def.main_input()?)?;
            match self.boxed(from.node) {
                Some(up) => (node, def) = up,
                None => return self.filed.contains_key(&from.node).then_some(from),
            }
        }
    }

    /// The frame a box is run on by Run: that of the first picture it is behind.
    fn frame_of(&self, id: BoxId) -> usize {
        let behind = |p: &&Picture| {
            let mut seen = Vec::new();
            for a in &p.asks {
                match a {
                    Asked::Output(o) => self.behind(o, &mut seen),
                    Asked::Difference(a, b) => {
                        self.behind(a, &mut seen);
                        self.behind(b, &mut seen);
                    }
                }
            }
            seen.iter().any(|o| o.node == id)
        };
        self.pictures.iter().find(behind).or(self.pictures.first()).map_or(0, |p| p.frame)
    }
}

/// How far a box that runs on Run had got when a pass began.
#[derive(Clone, Copy)]
struct Ran {
    key: u64,
    revision: u64,
    complete: bool,
}

fn snapshot(jobs: &HashMap<BoxId, RunJob>) -> HashMap<BoxId, Ran> {
    jobs.iter().filter(|(_, j)| !j.latest.is_empty()).map(|(id, j)| (*id, Ran { key: j.key, revision: j.revision, complete: j.complete })).collect()
}

/// The names of results: numbers made from what produces them.
///
/// A file's output is named by the file, its version, the output and, if it has more than one,
/// the frame. An output of a box by the box's kind, what it holds that isn't a setting, its
/// settings, the output, and for each input its key with the names of what is wired in and each
/// wire's settings. A box that runs on Run adds its own number and its run's. A box switched off
/// has the name of what its main input reads. A name at a level other than full size is made
/// from the files' names at that level.
struct Names<'a> {
    req: &'a Req,
    frame: usize,
    /// How far the boxes that run on Run have got; None names things as before any run.
    runs: Option<&'a HashMap<BoxId, Ran>>,
    /// Each box's name without its output or its run.
    memo: HashMap<(BoxId, Level), u64>,
}

impl<'a> Names<'a> {
    fn new(req: &'a Req, frame: usize, runs: Option<&'a HashMap<BoxId, Ran>>) -> Self {
        Names { req, frame, runs, memo: HashMap::new() }
    }

    fn name(&mut self, o: &OutRef, lv: Level) -> u64 {
        let req = self.req;
        let Some((node, def)) = req.boxed(o.node) else {
            return match req.file_output(o, self.frame) {
                Some((file, _, frame)) => level_name(file_name(file, &o.output, frame), lv),
                None => h(("nothing", o)),
            };
        };
        if let Some(main) = req.passed(node, def) {
            return main.map_or_else(|| h(("nothing", o.node)), |from| self.name(&from, lv));
        }
        if o.output == REMOVED {
            return match req.removed(node, def) {
                Some((Some(input), first)) => h((self.name(&input, lv), self.name(&first, lv), "removed")),
                _ => h(("nothing", o)),
            };
        }
        let mut k = self.base(node, def, lv);
        if def.runs(&node.v) == Runs::OnRun {
            k = h((k, node.id.0, self.run_of(node, def).map_or(0, |r| r.revision)));
        }
        h((k, &o.output))
    }

    /// A box's name without its output or its run: its kind, settings and what is wired in.
    fn base(&mut self, node: &Node, def: &Arc<dyn BoxDef>, lv: Level) -> u64 {
        if let Some(k) = self.memo.get(&(node.id, lv)) {
            return *k;
        }
        let mut s = DefaultHasher::new();
        (def.id(), def.state_key(), def.quick_differs() && lv != Level::Full).hash(&mut s);
        hash_params(&node.v, &mut s);
        for input in def.inputs() {
            let wires = self.req.graph.wires_into(InRef { node: node.id, input: input.key });
            (input.key, wires.len()).hash(&mut s);
            for w in wires {
                self.name(&w.from, lv).hash(&mut s);
                hash_params(&w.v, &mut s);
            }
        }
        let k = s.finish();
        self.memo.insert((node.id, lv), k);
        k
    }

    /// The run of a box that goes with its settings and what is wired into it now, if it has
    /// handed over anything.
    fn run_of(&mut self, node: &Node, def: &Arc<dyn BoxDef>) -> Option<Ran> {
        let key = self.base(node, def, Level::Full);
        self.runs?.get(&node.id).filter(|r| r.key == key).copied()
    }
}

struct Cached {
    data: Data,
    used: u64,
}

#[derive(Default)]
struct Cache {
    map: HashMap<u64, Cached>,
    bytes: usize,
    tick: u64,
    budget: usize,
}

impl Cache {
    fn get(&mut self, k: u64) -> Option<Data> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(&k).map(|e| {
            e.used = t;
            e.data.clone()
        })
    }
    fn put(&mut self, k: u64, data: Data) {
        self.tick += 1;
        let b = bytes_of(&data);
        if let Some(old) = self.map.insert(k, Cached { data, used: self.tick }) {
            self.bytes -= bytes_of(&old.data);
        }
        self.bytes += b;
        while self.bytes > self.budget {
            let Some(v) = self.map.iter().filter(|(q, _)| **q != k).min_by_key(|(_, e)| e.used).map(|(q, _)| *q) else { break };
            if let Some(e) = self.map.remove(&v) {
                self.bytes -= bytes_of(&e.data);
            }
        }
    }
}

/// A run of a box that runs on Run.
struct RunJob {
    /// The file outputs behind the box when it was started: file, output and frame.
    home: Vec<(u64, String, usize)>,
    /// The box's name without its run when it was started ([`Names::base`]): its settings and
    /// what was wired into it.
    key: u64,
    stop: Arc<AtomicBool>,
    running: bool,
    iterations: u64,
    /// The latest of each output it has made, by the output's key.
    latest: Vec<(String, Data)>,
    /// `latest` is the finished result, not a quick one.
    complete: bool,
    /// Identifies `latest`: never the same for two results, even from different runs.
    revision: u64,
    report: Arc<Mutex<SlowReport>>,
    progress: Arc<AtomicU32>,
    /// What it is doing now, in a few words, as the box says.
    stage: Arc<Mutex<Option<String>>>,
    error: Option<String>,
    /// When it started, so the oldest results for other images go first.
    started: Instant,
}

#[derive(Default)]
struct St {
    req: Option<Arc<Req>>,
    dirty: bool,
    settled: bool,
    quit: bool,
    start: Vec<BoxId>,
}

struct Shared {
    m: Mutex<St>,
    cv: Condvar,
    generation: Arc<AtomicU64>,
    cache: Mutex<Cache>,
    out: Mutex<Option<Results>>,
    /// Why a box could not run, and what a box said of its result, by the result's full-size name.
    errs: Mutex<HashMap<u64, String>>,
    notes: Mutex<HashMap<u64, String>>,
    /// Why a box with nothing to pass on could not run, by its result's name at the level.
    failed: Mutex<HashMap<u64, String>>,
    jobs: Mutex<HashMap<BoxId, RunJob>>,
    /// Progress of the box running at full size, 0 to 1000, and whether one is.
    progress: AtomicU32,
    /// Which of the boxes a pass runs is running (from 0), and how many it runs: the bar is for
    /// all of them, not each in turn from 0.
    stack_at: AtomicU32,
    stack_of: AtomicU32,
    busy_full: AtomicBool,
    /// Seconds a megapixel each kind of box took at full size, from its runs so far, and when
    /// the one running now started and how long it should take: for a box that reports no
    /// progress of its own, which left the bar at 0 % until it finished.
    rates: Mutex<HashMap<&'static str, f64>>,
    timing: Mutex<Option<(Instant, Option<f64>)>>,
    pool: rayon::ThreadPool,
    wake: Box<dyn Fn() + Send + Sync>,
    /// The display statistics and shrunk copy last made for a few images (`stats_of`).
    sides: Mutex<Vec<Arc<SideStats>>>,
}

/// An image's display statistics and, at full size, its 4 x 4 shrunk copy, kept for the image
/// itself: during a drag in a comparison the side that doesn't change, and the result shown when
/// it is also a side, were worked out again for every result (the shrunk copy 60-120 ms a side
/// at 16k).
struct SideStats {
    data: WeakData,
    full: bool,
    stats: Stats,
}

/// How many images' statistics are kept, at least, of quick results and of full ones: a
/// comparison's three sides and the result shown.
const SIDES_KEPT: usize = 4;

/// Statistics for an image: kept from before, or made and kept. `keep` is how many are kept of
/// quick results and of full ones, each counted apart and the latest used first: a picture's
/// quick results are still held when its full ones are made, and must not push out the full
/// statistics of a side that hasn't changed.
fn stats_of(sides: &Mutex<Vec<Arc<SideStats>>>, i: &Image, full: bool, keep: usize) -> Arc<SideStats> {
    let latest = |kept: &mut Vec<Arc<SideStats>>, k: Arc<SideStats>| {
        kept.insert(0, k);
        let (mut fulls, mut quicks) = (0, 0);
        kept.retain(|k| {
            let n = if k.full { &mut fulls } else { &mut quicks };
            *n += 1;
            *n <= keep.max(SIDES_KEPT)
        });
    };
    {
        let mut kept = sides.lock().unwrap();
        kept.retain(|k| k.data.alive());
        if let Some(at) = kept.iter().position(|k| k.full == full && k.data.is(&i.data)) {
            let k = kept.remove(at);
            latest(&mut kept, k.clone());
            return k;
        }
    }
    let (sorted, hist, hist_range) = display_stats(&i.data, if full { 1 << 18 } else { 1 << 16 });
    let small = if full { crate::loader::shrink4(&i.data, i.w, i.h, 1) } else { (Vec::new(), (0, 0)) };
    let k = Arc::new(SideStats { data: i.data.downgrade(), full, stats: Stats { sorted, hist, hist_range, small } });
    latest(&mut sides.lock().unwrap(), k.clone());
    k
}

/// Works out what is asked of a graph on threads of its own.
pub struct Engine {
    sh: Arc<Shared>,
}

/// Numbers the results of boxes that run on Run.
static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);

/// What a request's results will be identified by ([`Results::content`]): the same for the same
/// boxes, settings, wires and files behind the same asks, whatever the part on screen.
pub fn content_of(r: Request) -> u64 {
    Req::new(r).content
}

impl Engine {
    /// `wake` is called whenever new results are ready (it should ask for a repaint).
    pub fn new(budget: usize, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        Self::with_threads(budget, None, wake)
    }

    /// As [`Engine::new`], using at most `threads` threads for image work.
    pub fn with_threads(budget: usize, threads: Option<usize>, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let threads = threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(2)).max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("layers{i}"))
            .start_handler(|_| crate::background_priority(1))
            .build()
            .expect("thread pool");
        let sh = Arc::new(Shared {
            m: Mutex::new(St::default()),
            cv: Condvar::new(),
            generation: Arc::new(AtomicU64::new(0)),
            cache: Mutex::new(Cache { budget, ..Default::default() }),
            out: Mutex::new(None),
            errs: Mutex::new(HashMap::new()),
            notes: Mutex::new(HashMap::new()),
            failed: Mutex::new(HashMap::new()),
            jobs: Mutex::new(HashMap::new()),
            progress: AtomicU32::new(0),
            stack_at: AtomicU32::new(0),
            stack_of: AtomicU32::new(1),
            busy_full: AtomicBool::new(false),
            rates: Mutex::new(HashMap::new()),
            timing: Mutex::new(None),
            pool,
            wake,
            sides: Mutex::new(Vec::new()),
        });
        let s2 = sh.clone();
        std::thread::Builder::new().name("layers".into()).spawn(move || worker(s2)).unwrap();
        Engine { sh }
    }

    /// Ask for this. Returns straight away. Work for an older request goes on only if the new
    /// one has the same boxes, settings and files behind what it asks for: then only the part on
    /// screen, what is asked for or the settled state changed, and what is asked for anew is
    /// answered from what is kept where it can be. Gives what its results will be identified by
    /// ([`Results::content`]).
    pub fn submit(&self, r: Request) -> u64 {
        let settled = r.settled;
        let req = Req::new(r);
        let content = req.content;
        let mut st = self.sh.m.lock().unwrap();
        // With the same work behind it: whether what is asked for changed, or the part on screen.
        let same = st.req.as_ref().filter(|old| old.work == req.work).map(|old| (old.content != req.content, old.pictures.iter().map(|p| p.on_screen).ne(req.pictures.iter().map(|p| p.on_screen))));
        match same {
            Some((asks, moved)) => {
                if asks || moved {
                    st.req = Some(Arc::new(req));
                }
                st.dirty |= asks;
                st.settled |= settled;
            }
            None => {
                self.sh.generation.fetch_add(1, Ordering::Relaxed);
                // Results for the old settings not yet collected would be taken as these (and as
                // finished, so the new run's progress and Stop wouldn't show).
                *self.sh.out.lock().unwrap() = None;
                st.req = Some(Arc::new(req));
                st.settled = settled;
                st.dirty = true;
            }
        }
        drop(st);
        self.sh.cv.notify_all();
        content
    }

    /// The newest results since the last call, if any.
    pub fn poll(&self) -> Option<Results> {
        self.sh.out.lock().unwrap().take()
    }

    /// The name a full-size result of this output carries right now ([`Shown::key`]), counting
    /// how far the boxes behind it that run on Run have got.
    pub fn name_of(&self, graph: &Arc<Graph>, files: &Arc<dyn Files>, following: Option<&FileId>, out: &OutRef, frame: usize) -> u64 {
        self.names_of(graph, files, following, std::slice::from_ref(out), frame)[0]
    }

    /// As [`Engine::name_of`], for several outputs at once.
    pub fn names_of(&self, graph: &Arc<Graph>, files: &Arc<dyn Files>, following: Option<&FileId>, outs: &[OutRef], frame: usize) -> Vec<u64> {
        let req = Req::new(Request { graph: graph.clone(), files: files.clone(), following: following.cloned(), pictures: Vec::new(), small: Vec::new(), settled: false });
        let runs = snapshot(&self.sh.jobs.lock().unwrap());
        let mut names = Names::new(&req, frame, Some(&runs));
        outs.iter().map(|o| names.name(o, Level::Full)).collect()
    }

    /// The result kept under a name, if it is still kept.
    pub fn kept(&self, name: u64) -> Option<Data> {
        self.sh.cache.lock().unwrap().get(name)
    }

    /// Forget the request and abandon its work.
    pub fn clear(&self) {
        let mut st = self.sh.m.lock().unwrap();
        self.sh.generation.fetch_add(1, Ordering::Relaxed);
        st.req = None;
        st.dirty = false;
        drop(st);
        *self.sh.out.lock().unwrap() = None;
    }

    /// Abandon the full-size work in hand. The quick result stays on screen; changing any
    /// setting starts again.
    pub fn stop_current(&self) {
        self.sh.generation.fetch_add(1, Ordering::Relaxed);
        self.sh.cv.notify_all();
    }

    /// How far the full-size work has got, 0 to 1, while there is some.
    pub fn progress(&self) -> Option<f32> {
        let of = self.sh.stack_of.load(Ordering::Relaxed).max(1) as f32;
        let at = self.sh.stack_at.load(Ordering::Relaxed) as f32;
        let timing = *self.sh.timing.lock().unwrap();
        let this = guessed(self.sh.progress.load(Ordering::Relaxed) as f32 / 1000.0, timing.map(|(t, e)| (t.elapsed().as_secs_f64(), e)));
        self.sh.busy_full.load(Ordering::Relaxed).then(|| ((at + this) / of).min(1.0))
    }

    /// Bytes of results kept.
    pub fn cache_bytes(&self) -> usize {
        self.sh.cache.lock().unwrap().bytes
    }

    /// Forget every result kept, so the next ones are worked out again (for timing them).
    pub fn forget_results(&self) {
        let mut c = self.sh.cache.lock().unwrap();
        c.map.clear();
        c.bytes = 0;
    }

    pub fn cache_entries(&self) -> usize {
        self.sh.cache.lock().unwrap().map.len()
    }

    /// Runs `work` on the engine's threads, at their low priority.
    pub fn spawn(&self, work: impl FnOnce() + Send + 'static) {
        self.sh.pool.spawn(work);
    }

    /// What says that something is ready, as the engine was given it: for work handed to
    /// [`Engine::spawn`].
    pub fn waker(&self) -> impl Fn() + Send + 'static {
        let sh = self.sh.clone();
        move || (sh.wake)()
    }

    /// Start a box of the current request that runs on Run, in the background.
    pub fn run(&self, node: BoxId) {
        let mut st = self.sh.m.lock().unwrap();
        st.start.push(node);
        st.dirty = true;
        drop(st);
        self.sh.cv.notify_all();
    }

    /// Stop a box's run. Its latest result stays in use.
    pub fn stop_run(&self, node: BoxId) {
        if let Some(j) = self.sh.jobs.lock().unwrap().get(&node) {
            j.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Stop the runs that have this output of this file behind them, on any frame. Their latest
    /// results stay in use if their boxes come back.
    pub fn stop_runs_of(&self, file: u64, output: &str) {
        for j in self.sh.jobs.lock().unwrap().values() {
            if j.home.iter().any(|(k, o, _)| *k == file && o == output) {
                j.stop.store(true, Ordering::Relaxed);
            }
        }
    }

    /// What a box's run is doing, how far it has got (0 to 1) and how long it has run, while it
    /// runs.
    pub fn run_stage(&self, node: BoxId) -> Option<(Option<String>, f32, Duration)> {
        let jobs = self.sh.jobs.lock().unwrap();
        let j = jobs.get(&node).filter(|j| j.running)?;
        let stage = j.stage.lock().unwrap().clone();
        Some((stage, j.progress.load(Ordering::Relaxed) as f32 / 1000.0, j.started.elapsed()))
    }

    /// What a box's run found, how far it has got (0 to 1) and any error.
    pub fn run_detail(&self, node: BoxId) -> Option<(SlowReport, f32, Option<String>)> {
        let jobs = self.sh.jobs.lock().unwrap();
        let j = jobs.get(&node)?;
        let r = j.report.lock().unwrap().clone();
        Some((r, j.progress.load(Ordering::Relaxed) as f32 / 1000.0, j.error.clone()))
    }

    /// A box that runs on Run is working, on any image.
    pub fn running(&self) -> bool {
        self.sh.jobs.lock().unwrap().values().any(|j| j.running)
    }

    pub fn run_status(&self, node: BoxId) -> Option<RunStatus> {
        let req = self.sh.m.lock().unwrap().req.clone();
        let jobs = self.sh.jobs.lock().unwrap();
        let j = jobs.get(&node)?;
        let current = req.as_ref().is_some_and(|r| run_matches(r, node, j, &snapshot(&jobs)));
        Some(RunStatus { running: j.running, iterations: j.iterations, current, complete: !j.latest.is_empty() && j.complete })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.sh.generation.fetch_add(1, Ordering::Relaxed);
        for j in self.sh.jobs.lock().unwrap().values() {
            j.stop.store(true, Ordering::Relaxed);
        }
        self.sh.m.lock().unwrap().quit = true;
        self.sh.cv.notify_all();
    }
}

/// Whether a run still goes with its box's settings and what is wired into it in this request.
fn run_matches(req: &Req, id: BoxId, j: &RunJob, runs: &HashMap<BoxId, Ran>) -> bool {
    let Some((node, def)) = req.boxed(id) else { return false };
    node.on && def.runs(&node.v) == Runs::OnRun && Names::new(req, req.frame_of(id), Some(runs)).base(node, def, Level::Full) == j.key
}

/// A file's output at full size: kept from before, or read and kept.
fn file_full(sh: &Shared, req: &Req, o: &OutRef, frame: usize) -> Got {
    let Some((file, shape, at)) = req.file_output(o, frame) else { return Err(Miss::Gone) };
    let name = file_name(file, &o.output, at);
    if let Some(d) = sh.cache.lock().unwrap().get(name) {
        return Ok(d);
    }
    let p = req.files.image(file, &o.output, at.unwrap_or(0)).map_err(|m| Miss::Absent(Absent::Failed(m)))?;
    let (info, values) = match shape {
        Shape::Image { info, values, .. } => (info.clone(), values.clone()),
        _ => (ImageInfo { w: p.w, h: p.h, ..Default::default() }, Values::counts()),
    };
    let d = Data::Image(Image { part: Part::whole(p.w, p.h, 1), w: p.w, h: p.h, data: p.data, frames: 1, info: Arc::new(info), values });
    sh.cache.lock().unwrap().put(name, d.clone());
    Ok(d)
}

/// The other channels of the file a box's image came from, read once and kept, at the level
/// being worked out.
struct FileChannels {
    sh: Arc<Shared>,
    req: Arc<Req>,
    /// The file output the box's image came from.
    root: OutRef,
    frame: usize,
    lv: Level,
}

impl Channels for FileChannels {
    fn get(&self, ch: usize) -> Result<Plane, String> {
        let Some(def) = self.req.filed.get(&self.root.node).and_then(|f| f.1.get(ch)) else { return Err(format!("the file has no channel {}", ch + 1)) };
        let o = OutRef { node: self.root.node, output: def.0.key.clone() };
        let plane = |d: Data| match d {
            Data::Image(i) => Ok(i.frame(0)),
            _ => Err("not an image".to_string()),
        };
        let said = |m: Miss| match m {
            Miss::Absent(Absent::Failed(m)) => m,
            _ => "no such channel".to_string(),
        };
        let at = Names::new(&self.req, self.frame, None).name(&o, self.lv);
        if self.lv != Level::Full {
            if let Some(d) = self.sh.cache.lock().unwrap().get(at) {
                return plane(d);
            }
        }
        let full = file_full(&self.sh, &self.req, &o, self.frame).map_err(said)?;
        let size = |d: &Data| match d {
            Data::Image(i) => (i.w, i.h),
            _ => (0, 0),
        };
        // An image of another size goes as it is: the box says so.
        if self.lv == Level::Full || file_full(&self.sh, &self.req, &self.root, self.frame).is_ok_and(|r| size(&r) != size(&full)) {
            return plane(full);
        }
        let d = derive(&full, self.lv);
        self.sh.cache.lock().unwrap().put(at, d.clone());
        plane(d)
    }
}

/// One walk back from what is wanted, at one level, through what is kept.
struct Walk<'a> {
    sh: &'a Arc<Shared>,
    req: &'a Arc<Req>,
    frame: usize,
    lv: Level,
    stop: &'a Stop,
    names: Names<'a>,
    runs: &'a HashMap<BoxId, Ran>,
    /// Every output behind what this walk is for: a box is asked for all of its outputs among
    /// them in one run.
    wanted: &'a [OutRef],
    /// For the bar: how many boxes the walk runs, and how many it has.
    to_run: u32,
    ran: u32,
    /// What the walk has in hand, by name at its level.
    got: HashMap<u64, Got>,
}

impl<'a> Walk<'a> {
    fn new(sh: &'a Arc<Shared>, req: &'a Arc<Req>, frame: usize, lv: Level, stop: &'a Stop, runs: &'a HashMap<BoxId, Ran>, wanted: &'a [OutRef]) -> Self {
        Walk { sh, req, frame, lv, stop, names: Names::new(req, frame, Some(runs)), runs, wanted, to_run: 0, ran: 0, got: HashMap::new() }
    }

    fn get(&mut self, o: &OutRef) -> Result<Got, Cancelled> {
        let at = self.names.name(o, self.lv);
        if let Some(g) = self.got.get(&at) {
            return Ok(g.clone());
        }
        let g = self.find(o, at)?;
        self.got.insert(at, g.clone());
        Ok(g)
    }

    /// What is kept under a name at this level, or at full size, which is then brought to it.
    fn kept(&self, at: u64, full: u64) -> Option<Data> {
        let mut c = self.sh.cache.lock().unwrap();
        if let Some(d) = c.get(at) {
            return Some(d);
        }
        if self.lv == Level::Full {
            return None;
        }
        let d = c.get(full)?;
        drop(c);
        let d = derive(&d, self.lv);
        self.sh.cache.lock().unwrap().put(at, d.clone());
        Some(d)
    }

    fn is_kept(&mut self, o: &OutRef) -> bool {
        let (at, full) = (self.names.name(o, self.lv), self.names.name(o, Level::Full));
        let c = self.sh.cache.lock().unwrap();
        c.map.contains_key(&at) || c.map.contains_key(&full)
    }

    fn find(&mut self, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
        let req = self.req;
        let Some((node, def)) = req.boxed(o.node) else {
            // A file's output, read at full size and brought to the level.
            let full = self.names.name(o, Level::Full);
            if let Some(d) = self.kept(at, full) {
                return Ok(Ok(d));
            }
            return Ok(file_full(self.sh, req, o, self.frame).map(|d| {
                if self.lv == Level::Full {
                    return d;
                }
                let d = derive(&d, self.lv);
                self.sh.cache.lock().unwrap().put(at, d.clone());
                d
            }));
        };
        // Switched off: what its main input brings.
        if let Some(main) = req.passed(node, def) {
            let Some(from) = main else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
            return Ok(self.get(&from)?.map_err(|m| Miss::Absent(m.read_by(node.id, from.node))));
        }
        let full = self.names.name(o, Level::Full);
        if let Some(d) = self.kept(at, full) {
            return Ok(Ok(d));
        }
        if let Some(m) = self.sh.failed.lock().unwrap().get(&at) {
            return Ok(Err(Miss::Absent(Absent::Failed(m.clone()))));
        }
        if o.output == REMOVED {
            return self.removed(node, def, at);
        }
        match def.runs(&node.v) {
            Runs::WithRequest => self.work(node, def, o, at),
            Runs::OnRun => self.ran(node, def, o, at),
            Runs::Background => Ok(Err(Miss::Absent(Absent::Failed("Boxes that run in the background can't be run yet".into())))),
        }
    }

    /// What a box removed: one of its inputs minus its first output.
    fn removed(&mut self, node: &Node, def: &Arc<dyn BoxDef>, at: u64) -> Result<Got, Cancelled> {
        let Some((input, first)) = self.req.removed(node, def) else { return Ok(Err(Miss::Gone)) };
        let Some(input) = input else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
        let a = match self.get(&input)? {
            Ok(d) => d,
            Err(m) => return Ok(Err(Miss::Absent(m.read_by(node.id, input.node)))),
        };
        let b = match self.get(&first)? {
            Ok(d) => d,
            Err(m) => return Ok(Err(m)),
        };
        Ok(match difference(&a, &b) {
            Ok(d) => {
                self.sh.cache.lock().unwrap().put(at, d.clone());
                Ok(d)
            }
            Err(m) => Err(Miss::Absent(Absent::Failed(m))),
        })
    }

    /// The latest result of a box that runs on Run, if it is for these settings and inputs;
    /// otherwise what its main input brings.
    fn ran(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
        let key = self.names.base(node, def, Level::Full);
        let (latest, revision) = {
            let jobs = self.sh.jobs.lock().unwrap();
            let job = jobs.get(&node.id).filter(|j| j.key == key && !j.latest.is_empty());
            (job.and_then(|j| j.latest.iter().find(|l| l.0 == o.output).map(|l| l.1.clone())), job.map_or(0, |j| j.revision))
        };
        // A newer result arrived after the names were worked out. Keeping it under them could
        // show a quick result as a finished one; its arrival starts a new pass.
        if revision != self.runs.get(&node.id).filter(|r| r.key == key).map_or(0, |r| r.revision) {
            return Err(Cancelled);
        }
        let d = match latest {
            Some(d) => derive(&d, self.lv),
            None => {
                let Some(main) = def.main_input() else { return Ok(Err(Miss::Absent(Absent::NotRun))) };
                let Some(from) = self.req.wired(node, def, main) else { return Ok(Err(Miss::Absent(Absent::NoInput { because: node.id }))) };
                match self.get(&from)? {
                    Ok(d) => d,
                    Err(m) => return Ok(Err(Miss::Absent(m.read_by(node.id, from.node)))),
                }
            }
        };
        self.sh.cache.lock().unwrap().put(at, d.clone());
        Ok(Ok(d))
    }

    /// What each wire into each input of a box brings, or why the box has nothing to work on.
    fn inputs(&mut self, node: &Node, def: &Arc<dyn BoxDef>) -> Result<Result<Vec<Vec<(Data, Params)>>, Absent>, Cancelled> {
        let mut brought = Vec::new();
        for input in def.inputs() {
            let wires = self.req.graph.wires_into(InRef { node: node.id, input: input.key });
            if wires.is_empty() && !input.optional {
                return Ok(Err(Absent::NoInput { because: node.id }));
            }
            let mut each = Vec::new();
            for w in wires {
                match self.get(&w.from)? {
                    Ok(d) => each.push((d, w.v.clone())),
                    Err(m) => return Ok(Err(m.read_by(node.id, w.from.node))),
                }
            }
            brought.push(each);
        }
        Ok(Ok(brought))
    }

    /// The other channels of the file a box's image came from.
    fn channels(&self, id: BoxId) -> Option<FileChannels> {
        Some(FileChannels { sh: self.sh.clone(), req: self.req.clone(), root: self.req.root(id)?, frame: self.frame, lv: self.lv })
    }

    /// Runs a box on what is wired into it. If it fails it passes its main input on, with the
    /// reason kept for it; with no main input its outputs are absent.
    fn work(&mut self, node: &Node, def: &Arc<dyn BoxDef>, o: &OutRef, at: u64) -> Result<Got, Cancelled> {
        let brought = match self.inputs(node, def)? {
            Ok(b) => b,
            Err(a) => return Ok(Err(Miss::Absent(a))),
        };
        self.stop.check()?;
        let feeds: Vec<Vec<Feed>> = brought.iter().map(|wires| wires.iter().map(|(d, v)| Feed { shape: shape_of(d), v: v.clone() }).collect()).collect();
        let outs = def.outputs(&node.v, &feeds);
        let Some(asked) = outs.iter().position(|d| d.key == o.output) else { return Ok(Err(Miss::Gone)) };
        if def.frames(&node.v, &feeds) != Frames::Each {
            return Ok(Err(Miss::Absent(Absent::Failed("Boxes that work on a whole series can't be run yet".into()))));
        }
        // The outputs to make: the one asked for, and any other that is wanted and not kept.
        let refs: Vec<OutRef> = outs.iter().map(|d| OutRef { node: node.id, output: d.key.clone() }).collect();
        let wanted: Vec<bool> = refs.iter().enumerate().map(|(i, r)| i == asked || (self.wanted.contains(r) && !self.is_kept(r))).collect();
        let named: Vec<(usize, u64, u64)> = refs.iter().enumerate().filter(|(i, _)| wanted[*i]).map(|(i, r)| (i, self.names.name(r, self.lv), self.names.name(r, Level::Full))).collect();
        let full = self.lv == Level::Full;
        self.sh.progress.store(0, Ordering::Relaxed);
        if full {
            self.sh.stack_at.store(self.ran, Ordering::Relaxed);
            self.sh.stack_of.store(self.to_run.max(1), Ordering::Relaxed);
        }
        self.ran += 1;
        let main = def.main_input().and_then(|m| brought.get(m)?.first()).map(|w| w.0.clone());
        let image_sizes: Vec<(usize, usize)> = brought.iter().flatten().filter_map(|(d, _)| if let Data::Image(i) = d { Some((i.info.w, i.info.h)) } else { None }).collect();
        let megapixels = brought.iter().flatten().find_map(|(d, _)| if let Data::Image(i) = d { Some((i.w * i.h) as f64 / 1e6) } else { None }).unwrap_or(0.0);
        let started = Instant::now();
        if full {
            let expected = self.sh.rates.lock().unwrap().get(def.id()).map(|r| r * megapixels);
            *self.sh.timing.lock().unwrap() = Some((started, expected));
        }
        let note = Mutex::new(None);
        let result = {
            let wired: Vec<Vec<Wired>> = brought.iter().map(|wires| wires.iter().map(|(d, v)| Wired { data: In::One(d.clone()), v }).collect()).collect();
            let channels = self.channels(node.id);
            let channels: &dyn Channels = channels.as_ref().map_or(&NoChannels, |c| c);
            let job = Job { inputs: &wired, v: &node.v, wanted: &wanted, pass: if full { Pass::Full } else { Pass::Quick }, frame: 0, stop: self.stop, progress: &self.sh.progress, note: &note, slow: None, channels };
            guarded(|| def.run(&job, &mut |_, _| {})).and_then(|made| {
                // A box that says its result is another size must give that size. Only at full
                // size: a reduced copy's size depends on rounding.
                let shapes = if full { def.shapes(&node.v, &feeds) } else { Vec::new() };
                for (d, shape) in made.iter().zip(&shapes) {
                    if let (Some(Data::Image(i)), Shape::Image { info, .. }) = (d, shape) {
                        if (i.w, i.h) != (info.w, info.h) && !image_sizes.contains(&(info.w, info.h)) {
                            return Err(FilterError::Msg(format!("it gave a {} x {} image, not {} x {}", i.w, i.h, info.w, info.h)));
                        }
                    }
                }
                match made.get(asked) {
                    Some(Some(_)) => Ok(made),
                    _ => Err(FilterError::Msg("it gave no result".into())),
                }
            })
        };
        if full {
            *self.sh.timing.lock().unwrap() = None;
            if result.is_ok() && megapixels > 0.0 {
                let rate = started.elapsed().as_secs_f64() / megapixels;
                let mut rates = self.sh.rates.lock().unwrap();
                let r = rates.entry(def.id()).or_insert(rate);
                *r = 0.5 * *r + 0.5 * rate;
            }
        }
        match result {
            Ok(mut made) => {
                let note = note.into_inner().unwrap();
                for (_, _, full_name) in &named {
                    self.sh.errs.lock().unwrap().remove(full_name);
                    if let Some(n) = &note {
                        self.sh.notes.lock().unwrap().insert(*full_name, n.clone());
                    }
                }
                self.stop.check()?;
                let mut result = Err(Miss::Gone);
                for (i, at_i, _) in &named {
                    let Some(d) = made.get_mut(*i).and_then(Option::take) else { continue };
                    self.sh.cache.lock().unwrap().put(*at_i, d.clone());
                    if *i == asked {
                        result = Ok(d);
                    } else {
                        self.got.insert(*at_i, Ok(d));
                    }
                }
                Ok(result)
            }
            Err(FilterError::Cancelled) => Err(Cancelled),
            Err(FilterError::Msg(m)) => {
                for (_, _, full_name) in &named {
                    self.sh.errs.lock().unwrap().insert(*full_name, m.clone());
                }
                self.stop.check()?;
                match main {
                    Some(d) => {
                        for (i, at_i, _) in &named {
                            self.sh.cache.lock().unwrap().put(*at_i, d.clone());
                            if *i != asked {
                                self.got.insert(*at_i, Ok(d.clone()));
                            }
                        }
                        Ok(Ok(d))
                    }
                    None => {
                        self.sh.failed.lock().unwrap().insert(at, m.clone());
                        Ok(Err(Miss::Absent(Absent::Failed(m))))
                    }
                }
            }
        }
    }

    /// How many boxes getting `o` would run, for the bar: those between it and what is kept.
    fn count(&mut self, o: &OutRef, seen: &mut Vec<BoxId>) {
        let req = self.req;
        let Some((node, def)) = req.boxed(o.node) else { return };
        if let Some(main) = req.passed(node, def) {
            if let Some(from) = main {
                self.count(&from, seen);
            }
            return;
        }
        if self.is_kept(o) {
            return;
        }
        if o.output == REMOVED {
            if let Some((input, first)) = req.removed(node, def) {
                if let Some(from) = input {
                    self.count(&from, seen);
                }
                self.count(&first, seen);
            }
            return;
        }
        let runs = def.runs(&node.v) == Runs::WithRequest;
        if runs {
            if seen.contains(&node.id) {
                return;
            }
            seen.push(node.id);
        }
        for (k, i) in def.inputs().iter().enumerate() {
            // A box that runs on Run is not run here: only its main input is looked at.
            if runs || def.main_input() == Some(k) {
                for w in req.graph.wires_into(InRef { node: node.id, input: i.key }) {
                    self.count(&w.from, seen);
                }
            }
        }
    }

    /// Gets `o` with the bar counting the boxes it runs.
    fn get_counted(&mut self, o: &OutRef) -> Result<Got, Cancelled> {
        if self.lv == Level::Full {
            let mut seen = Vec::new();
            self.count(o, &mut seen);
            (self.to_run, self.ran) = (seen.len() as u32, 0);
        }
        self.get(o)
    }

    /// The boxes among `outs` that are on, each once, with its outputs there.
    fn boxes(&self, outs: &[OutRef]) -> Vec<(&'a Node, &'a Arc<dyn BoxDef>, Vec<OutRef>)> {
        let req: &'a Req = self.req;
        let mut found: Vec<(&Node, &Arc<dyn BoxDef>, Vec<OutRef>)> = Vec::new();
        for o in outs {
            let Some((node, def)) = req.boxed(o.node) else { continue };
            if req.passed(node, def).is_some() || o.output == REMOVED {
                continue;
            }
            match found.iter_mut().find(|f| f.0.id == node.id) {
                Some(f) => f.2.push(o.clone()),
                None => found.push((node, def, vec![o.clone()])),
            }
        }
        found
    }

    /// A box among `outs` can't work from a reduced image and has no full-size result yet: what
    /// reads it has no quick result until it does.
    fn waits(&mut self, outs: &[OutRef]) -> bool {
        self.boxes(outs).into_iter().any(|(node, def, its)| {
            def.full_only(&node.v) && its.iter().any(|o| {
                let full = self.names.name(o, Level::Full);
                !self.sh.cache.lock().unwrap().map.contains_key(&full)
            })
        })
    }

    /// A box among `outs` that runs on Run has only a quick result so far.
    fn interim(&mut self, outs: &[OutRef]) -> bool {
        self.boxes(outs).into_iter().any(|(node, def, _)| def.runs(&node.v) == Runs::OnRun && self.names.run_of(node, def).is_some_and(|r| !r.complete))
    }

    /// How many pixels around a pixel of `o` affect it, through everything behind it: the
    /// largest sum along any way back. None if the whole image does somewhere.
    fn margin(&mut self, o: &OutRef) -> Option<usize> {
        let req = self.req;
        let Some((node, def)) = req.boxed(o.node) else { return Some(0) };
        if let Some(main) = req.passed(node, def) {
            return main.map_or(Some(0), |from| self.margin(&from));
        }
        if o.output == REMOVED {
            let (input, first) = req.removed(node, def)?;
            let a = input.map_or(Some(0), |from| self.margin(&from))?;
            return Some(a.max(self.margin(&first)?));
        }
        let own = def.reach(&node.v, &req.feeds(node, def, &|o| req.shape(o).cloned()))?;
        let mut most = 0;
        for i in def.inputs() {
            for w in req.graph.wires_into(InRef { node: node.id, input: i.key }) {
                most = most.max(self.margin(&w.from)?);
            }
        }
        Some(own + most)
    }

    /// How the boxes among `outs` stand: those that failed, have something to say, or passed
    /// their input on.
    fn states(&mut self, outs: &[OutRef]) -> Vec<BoxState> {
        let mut out = Vec::new();
        for (node, def, its) in self.boxes(outs) {
            let state = if def.runs(&node.v) == Runs::OnRun {
                let error = self.sh.jobs.lock().unwrap().get(&node.id).and_then(|j| j.error.clone());
                BoxState { node: node.id, error, note: None, passed: self.names.run_of(node, def).is_none() }
            } else {
                let names: Vec<u64> = its.iter().map(|o| self.names.name(o, Level::Full)).collect();
                let error = {
                    let errs = self.sh.errs.lock().unwrap();
                    names.iter().find_map(|n| errs.get(n).cloned())
                };
                let note = {
                    let notes = self.sh.notes.lock().unwrap();
                    names.iter().find_map(|n| notes.get(n).cloned())
                };
                BoxState { node: node.id, passed: error.is_some() && def.main_input().is_some(), error, note }
            };
            if state.error.is_some() || state.note.is_some() || state.passed {
                out.push(state);
            }
        }
        out
    }
}

/// How far a box has got: what it reports, or for one that reports nothing, its time so far
/// against what its last runs at this size took (`timing`: seconds so far and expected), short
/// of the end until it is done.
fn guessed(reported: f32, timing: Option<(f64, Option<f64>)>) -> f32 {
    match timing {
        Some((so_far, Some(expected))) if reported <= 0.0 && expected > 0.0 => (so_far / expected).min(0.95) as f32,
        _ => reported,
    }
}

/// One picture's walk back: every output behind each of its asks, and behind any of them.
struct Plan {
    per_ask: Vec<Vec<OutRef>>,
    all: Vec<OutRef>,
}

impl Plan {
    fn of(req: &Req, p: &Picture) -> Plan {
        let mut per_ask = Vec::new();
        let mut all = Vec::new();
        for a in &p.asks {
            let mut seen = Vec::new();
            match a {
                Asked::Output(o) => req.behind(o, &mut seen),
                Asked::Difference(a, b) => {
                    req.behind(a, &mut seen);
                    req.behind(b, &mut seen);
                }
            }
            for o in &seen {
                if !all.contains(o) {
                    all.push(o.clone());
                }
            }
            per_ask.push(seen);
        }
        Plan { per_ask, all }
    }
}

/// What to work out first so that something appears at once; None if the full result is about
/// as quick. With it, the pixels to cut off around a part on screen, and the full size it is a
/// part of.
fn preview_level(req: &Req, p: &Picture, plan: &Plan, walk: &mut Walk) -> (Option<Level>, usize, (usize, usize)) {
    let none = (None, 0, (0, 0));
    let sizes: Vec<(usize, usize)> = plan.all.iter().filter_map(|o| req.file_output(o, p.frame)).filter_map(|f| if let Shape::Image { info, .. } = f.1 { Some((info.w, info.h)) } else { None }).collect();
    let Some(&(w, h)) = sizes.iter().max_by_key(|s| s.0 * s.1) else { return none };
    if w * h <= PREVIEW_ABOVE {
        return none;
    }
    // A box that needs the full image can only be previewed once its result exists.
    if plan.per_ask.first().is_none_or(|outs| walk.waits(outs)) {
        return none;
    }
    // The part on screen is the same part of everything behind the picture only if that is all
    // one size, with no crop, bin or rotation on the way.
    let one_size = || {
        let mut first: Option<(usize, usize, Option<f64>)> = None;
        plan.all.iter().all(|o| match req.shape(o) {
            Some(Shape::Image { info, .. }) => *first.get_or_insert((info.w, info.h, info.scale)) == (info.w, info.h, info.scale),
            _ => false,
        })
    };
    // How many pixels around the part on screen are needed: the most for any ask.
    let margin = |walk: &mut Walk| {
        let mut most = 0;
        for a in &p.asks {
            let (a, b) = match a {
                Asked::Output(o) => (o, None),
                Asked::Difference(a, b) => (a, Some(b)),
            };
            most = most.max(walk.margin(a)?);
            if let Some(b) = b {
                most = most.max(walk.margin(b)?);
            }
        }
        Some(most)
    };
    if let Some(v) = p.on_screen {
        if let Some(m) = one_size().then(|| margin(walk)).flatten() {
            let x0 = v.x0.max(0.0).floor() as usize;
            let y0 = v.y0.max(0.0).floor() as usize;
            let x1 = (v.x1.ceil().max(0.0) as usize).min(w);
            let y1 = (v.y1.ceil().max(0.0) as usize).min(h);
            if x1 > x0 && y1 > y0 && m <= MARGIN_MAX && ((x1 - x0) * (y1 - y0)) as f64 <= REGION_MAX {
                // Snap to a grid, so small pans can reuse results.
                let gx0 = x0.saturating_sub(m) & !15;
                let gy0 = y0.saturating_sub(m) & !15;
                let gx1 = ((x1 + m + 15) & !15).min(w);
                let gy1 = ((y1 + m + 15) & !15).min(h);
                return (Some(Level::Crop { x0: gx0 as u32, y0: gy0 as u32, w: (gx1 - gx0) as u32, h: (gy1 - gy0) as u32 }), m, (w, h));
            }
        }
    }
    let k = ((w * h) as f64 / PREVIEW_PIXELS).sqrt().ceil().max(2.0) as u32;
    (Some(Level::Reduced(k)), 0, (w, h))
}

/// One thing ready to show, with its statistics as they are kept: they are copied once, into the
/// results that go out.
struct Ready {
    shown: Shown,
    stats: Option<Arc<SideStats>>,
}

/// One picture's asks worked out at a level, ready to show, with how its boxes stand. None for a
/// part on screen that is all margin. `from_cache`: the picture's first ask was kept already.
#[allow(clippy::too_many_arguments)]
fn show(sh: &Arc<Shared>, req: &Arc<Req>, pi: usize, plan: &Plan, (lv, margin, whole): (Level, usize, (usize, usize)), runs: &HashMap<BoxId, Ran>, stop: &Stop, from_cache: bool) -> Result<Option<(Vec<Ready>, Vec<BoxState>)>, Cancelled> {
    let p = &req.pictures[pi];
    // The margin of a part on screen is cut off: its pixels did not see all their neighbours.
    // x, y, width and height within the part.
    let trim = match lv {
        Level::Crop { x0, y0, w: cw, h: ch } => {
            let (x0, y0, cw, ch) = (x0 as usize, y0 as usize, cw as usize, ch as usize);
            let tx0 = if x0 == 0 { 0 } else { margin };
            let ty0 = if y0 == 0 { 0 } else { margin };
            let tx1 = if x0 + cw == whole.0 { cw } else { cw.saturating_sub(margin) };
            let ty1 = if y0 + ch == whole.1 { ch } else { ch.saturating_sub(margin) };
            if tx1 <= tx0 || ty1 <= ty0 {
                return Ok(None);
            }
            Some([tx0, ty0, tx1 - tx0, ty1 - ty0])
        }
        _ => None,
    };
    let cut = |d: Data| match (d, trim) {
        (Data::Image(i), Some([x, y, w, h])) if x + w <= i.w && y + h <= i.h => {
            let data = dsp::crop(&i.data, i.w, x, y, w, h);
            let (px, py) = (i.part.rect[0] + x, i.part.rect[1] + y);
            Data::Image(Image { data: data.into(), w, h, part: Part { rect: [px, py, px + w, py + h], step: 1 }, ..i })
        }
        (d, _) => d,
    };
    let full_level = lv == Level::Full;
    let keep = req.pictures.iter().map(|p| p.asks.len()).sum();
    let mut walk = Walk::new(sh, req, p.frame, lv, stop, runs, &plan.all);
    let mut shown = Vec::new();
    for (ai, ask) in p.asks.iter().enumerate() {
        // Another branch than the first ask's, with a box that needs the full image: left out.
        if !full_level && ai > 0 && walk.waits(&plan.per_ask[ai]) {
            continue;
        }
        let t = Instant::now();
        let (key, got) = match ask {
            Asked::Output(o) => (walk.names.name(o, Level::Full), walk.get_counted(o)?.map_err(|m| m.asked(o.node))),
            Asked::Difference(a, b) => {
                let key = h((walk.names.name(a, Level::Full), walk.names.name(b, Level::Full), "difference"));
                let x = walk.get_counted(a)?.map_err(|m| m.asked(a.node));
                let y = walk.get_counted(b)?.map_err(|m| m.asked(b.node));
                stop.check()?;
                (key, x.and_then(|x| y.and_then(|y| difference(&x, &y).map_err(Absent::Failed))))
            }
        };
        let work = t.elapsed();
        let interim = walk.interim(&plan.per_ask[ai]);
        let full = full_level && !interim;
        let data = got.map(|d| cut(d));
        // The first ask has its full statistics only when it is finished: a box's quick results
        // come one after another, and each would cost a shrunk copy.
        let stats = match &data {
            Ok(Data::Image(i)) => Some(stats_of(&sh.sides, i, if ai == 0 { full } else { full_level }, keep)),
            _ => None,
        };
        // The first ask is what the window keeps as an image of its own: a result no box changed
        // is a frame of the file's series, copied here, off the window's thread.
        let data = if ai == 0 { data.map(own) } else { data };
        shown.push(Ready { shown: Shown { picture: pi, ask: ai, key, full, data, stats: None, cached: from_cache, work_ms: if from_cache { 0.0 } else { work.as_secs_f64() * 1e3 } }, stats });
    }
    let boxes = walk.states(&plan.all);
    Ok(Some((shown, boxes)))
}

/// What has gone out for a request so far: the latest for each ask, and how each box stands.
#[derive(Default)]
struct Sent {
    shown: Vec<Ready>,
    boxes: Vec<BoxState>,
    small: Vec<(OutRef, Image)>,
}

impl Sent {
    /// Takes one picture's part in, in place of what it had before.
    fn take(&mut self, pi: usize, plan: &Plan, (shown, boxes): (Vec<Ready>, Vec<BoxState>)) {
        self.shown.retain(|s| s.shown.picture != pi || !shown.iter().any(|n| n.shown.ask == s.shown.ask));
        self.shown.extend(shown);
        self.shown.sort_by_key(|s| (s.shown.picture, s.shown.ask));
        self.boxes.retain(|b| !plan.all.iter().any(|o| o.node == b.node));
        self.boxes.extend(boxes);
    }
}

fn publish(sh: &Shared, req: &Req, sent: &Sent, gen_id: u64) {
    if sh.generation.load(Ordering::Relaxed) != gen_id {
        return;
    }
    let ms = req.at.elapsed().as_secs_f64() * 1e3;
    let shown = sent.shown.iter().map(|r| Shown { stats: r.stats.as_ref().map(|k| k.stats.clone()), ..r.shown.clone() }).collect();
    let results = Results { content: req.content, shown, small: sent.small.clone(), boxes: sent.boxes.clone(), ms, at: Instant::now() };
    // Checked again where it is written: new settings clear `out` after changing the generation.
    let mut out = sh.out.lock().unwrap();
    if sh.generation.load(Ordering::Relaxed) != gen_id {
        return;
    }
    *out = Some(results);
    drop(out);
    (sh.wake)();
}

/// Stop runs on this request's images whose settings or inputs no longer match, and forget
/// finished ones that are no longer wanted.
fn sync_runs(sh: &Shared, req: &Req) {
    let mut here: Vec<(u64, String, usize)> = Vec::new();
    for p in &req.pictures {
        here.extend(req.homes(&Plan::of(req, p).all, p.frame));
    }
    let on_these = |j: &RunJob| j.home.iter().any(|x| here.contains(x));
    let mut jobs = sh.jobs.lock().unwrap();
    let runs = snapshot(&jobs);
    for (id, j) in jobs.iter() {
        if j.running && on_these(j) && !run_matches(req, *id, j, &runs) {
            j.stop.store(true, Ordering::Relaxed);
        }
    }
    jobs.retain(|id, j| j.running || !on_these(j) || req.graph.node(*id).is_some());
    // Finished results for other images, the most recent few: going back to one shows it at once.
    // Each holds a full-size image (64 MB at 4k) outside the limit on results kept, and with Keep
    // filters every image's box has a new number, so without this they built up all session.
    let mut images: Vec<(Instant, Vec<(u64, String, usize)>)> = Vec::new();
    for j in jobs.values().filter(|j| !j.running && !on_these(j)) {
        match images.iter_mut().find(|(_, s)| *s == j.home) {
            Some((t, _)) => *t = (*t).max(j.started),
            None => images.push((j.started, j.home.clone())),
        }
    }
    if images.len() > OTHER_IMAGES_KEPT {
        images.sort_unstable_by_key(|(t, _)| *t);
        let dropped: Vec<_> = images[..images.len() - OTHER_IMAGES_KEPT].iter().map(|(_, s)| s.clone()).collect();
        jobs.retain(|_, j| j.running || !dropped.contains(&j.home));
    }
}

/// Start a box that runs on Run: work out what is wired into it at full size, then run it on a
/// thread of its own.
fn start_run(sh: &Arc<Shared>, req: &Arc<Req>, id: BoxId, stop: &Stop) -> Result<(), Cancelled> {
    let Some((node, def)) = req.boxed(id) else { return Ok(()) };
    if !node.on || def.runs(&node.v) != Runs::OnRun {
        return Ok(());
    }
    let frame = req.frame_of(id);
    let runs = snapshot(&sh.jobs.lock().unwrap());
    // Every output of the box that anything asked for has behind it.
    let mut behind = Vec::new();
    for p in &req.pictures {
        behind.extend(Plan::of(req, p).all);
    }
    for (o, _, _) in &req.small {
        req.behind(o, &mut behind);
    }
    let mut walk = Walk::new(sh, req, frame, Level::Full, stop, &runs, &behind);
    let Ok(brought) = walk.inputs(node, def)? else { return Ok(()) };
    let key = walk.names.base(node, def, Level::Full);
    let feeds: Vec<Vec<Feed>> = brought.iter().map(|wires| wires.iter().map(|(d, v)| Feed { shape: shape_of(d), v: v.clone() }).collect()).collect();
    let outs: Vec<String> = def.outputs(&node.v, &feeds).into_iter().map(|d| d.key).collect();
    let mut wanted: Vec<bool> = outs.iter().map(|k| behind.iter().any(|o| o.node == id && o.output == *k)).collect();
    if !wanted.contains(&true) {
        match wanted.get_mut(def.default_output(&node.v)) {
            Some(w) => *w = true,
            None => return Ok(()),
        }
    }
    let mut home = Vec::new();
    for i in def.inputs() {
        for w in req.graph.wires_into(InRef { node: id, input: i.key }) {
            req.behind(&w.from, &mut home);
        }
    }
    let home = req.homes(&home, frame);
    let channels = walk.channels(id);
    let flag = Arc::new(AtomicBool::new(false));
    let (report, progress, stage) = {
        let mut jobs = sh.jobs.lock().unwrap();
        if let Some(old) = jobs.get(&id) {
            old.stop.store(true, Ordering::Relaxed);
        }
        // Keep the last plots on show until the new run has its own.
        let report = Arc::new(Mutex::new(jobs.get(&id).map_or_else(Default::default, |o| o.report.lock().unwrap().clone())));
        let (progress, stage) = (Arc::new(AtomicU32::new(0)), Arc::new(Mutex::new(None)));
        jobs.insert(id, RunJob {
            home,
            key,
            stop: flag.clone(),
            running: true,
            iterations: 0,
            latest: Vec::new(),
            complete: false,
            revision: 0,
            report: report.clone(),
            progress: progress.clone(),
            stage: stage.clone(),
            error: None,
            started: Instant::now(),
        });
        (report, progress, stage)
    };
    let (sh2, def, v) = (sh.clone(), def.clone(), node.v.clone());
    std::thread::Builder::new()
        .name("slow layer".into())
        .spawn(move || {
            crate::background_priority(1);
            let st = Stop::flag(flag.clone());
            let wired: Vec<Vec<Wired>> = brought.iter().map(|wires| wires.iter().map(|(d, v)| Wired { data: In::One(d.clone()), v }).collect()).collect();
            let channels: &dyn Channels = channels.as_ref().map_or(&NoChannels, |c| c);
            let job = Job { inputs: &wired, v: &v, wanted: &wanted, pass: Pass::Full, frame: 0, stop: &st, progress: &progress, note: &stage, slow: Some(&report), channels };
            // What the box hands over, into its run: unless a newer run of the box has replaced it.
            let take = |made: Made, complete: bool, only_new: bool| {
                if let Some(j) = sh2.jobs.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                    let mut any = false;
                    for (k, d) in outs.iter().zip(made) {
                        let Some(d) = d else { continue };
                        match j.latest.iter_mut().find(|l| l.0 == *k) {
                            Some(l) if only_new && same_data(&l.1, &d) => continue,
                            Some(l) => l.1 = d,
                            None => j.latest.push((k.clone(), d)),
                        }
                        any = true;
                    }
                    if any {
                        j.iterations += 1;
                        j.complete = complete;
                        j.revision = NEXT_REVISION.fetch_add(1, Ordering::Relaxed);
                    }
                }
                sh2.m.lock().unwrap().dirty = true;
                sh2.cv.notify_all();
            };
            let res = guarded(|| sh2.pool.install(|| def.run(&job, &mut |made, quality| take(made, quality == Quality::Complete, false))));
            // What it returns is its result, if that is not what it last handed over.
            let res = res.map(|made| take(made, true, true));
            if let Some(j) = sh2.jobs.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                j.running = false;
                // Stopped before it had anything to hand over is not an error.
                if let (Err(FilterError::Msg(m)), false) = (res, st.stale() && j.latest.is_empty()) {
                    j.error = Some(m);
                }
            }
            sh2.m.lock().unwrap().dirty = true;
            sh2.cv.notify_all();
            (sh2.wake)();
        })
        .unwrap();
    Ok(())
}

/// The small pictures of a request: each from a reduced copy where it can be.
fn small_pictures(sh: &Arc<Shared>, req: &Arc<Req>, runs: &HashMap<BoxId, Ran>, stop: &Stop) -> Result<Vec<(OutRef, Image)>, Cancelled> {
    let mut made = Vec::new();
    for (o, frame, px) in &req.small {
        stop.check()?;
        let px = (*px).max(1) as usize;
        let mut behind = Vec::new();
        req.behind(o, &mut behind);
        let across = behind.iter().filter_map(|o| req.file_output(o, *frame)).filter_map(|f| if let Shape::Image { info, .. } = f.1 { Some(info.w.max(info.h)) } else { None }).max().unwrap_or(0);
        let k = across.div_ceil(px);
        let reduced = k >= 2 && !Walk::new(sh, req, *frame, Level::Full, stop, runs, &behind).waits(&behind);
        let lv = if reduced { Level::Reduced(k as u32) } else { Level::Full };
        let Ok(Data::Image(i)) = Walk::new(sh, req, *frame, lv, stop, runs, &behind).get(o)? else { continue };
        let k = i.w.max(i.h).div_ceil(px);
        let Data::Image(i) = (if k >= 2 { derive(&Data::Image(i), Level::Reduced(k as u32)) } else { own(Data::Image(i)) }) else { continue };
        made.push((o.clone(), i));
    }
    Ok(made)
}

fn run(sh: &Arc<Shared>, req: &Arc<Req>, gen_id: u64, starts: Vec<BoxId>) -> Result<(), Cancelled> {
    let stop = Stop::generation(sh.generation.clone(), gen_id);
    sync_runs(sh, req);
    for (n, id) in starts.iter().enumerate() {
        if start_run(sh, req, *id, &stop).is_err() {
            // Overtaken by a newer request: start it from that one.
            let mut st = sh.m.lock().unwrap();
            st.start.extend_from_slice(&starts[n..]);
            st.dirty = true;
            return Err(Cancelled);
        }
    }
    let runs = snapshot(&sh.jobs.lock().unwrap());
    let plans: Vec<Plan> = req.pictures.iter().map(|p| Plan::of(req, p)).collect();
    let mut sent = Sent::default();
    // The pictures still to work out at full size, and whether any had a quick result first.
    let mut left = Vec::new();
    let mut quick = false;
    for (pi, plan) in plans.iter().enumerate() {
        let p = &req.pictures[pi];
        let mut walk = Walk::new(sh, req, p.frame, Level::Full, &stop, &runs, &plan.all);
        // Already worked out: show it at once.
        let lead = match p.asks.first() {
            Some(Asked::Output(o)) | Some(Asked::Difference(o, _)) => o,
            None => continue,
        };
        let top = walk.names.name(lead, Level::Full);
        if sh.cache.lock().unwrap().map.contains_key(&top) {
            if let Some(part) = show(sh, req, pi, plan, (Level::Full, 0, (0, 0)), &runs, &stop, true)? {
                sent.take(pi, plan, part);
                publish(sh, req, &sent, gen_id);
            }
            continue;
        }
        left.push(pi);
        let (level, margin, whole) = preview_level(req, p, plan, &mut walk);
        if let Some(level) = level {
            quick = true;
            if let Some(part) = show(sh, req, pi, plan, (level, margin, whole), &runs, &stop, false)? {
                sent.take(pi, plan, part);
                publish(sh, req, &sent, gen_id);
            }
        }
    }
    if quick {
        // Wait for the settings to stop changing before the full-size work.
        let t = Instant::now();
        let mut st = sh.m.lock().unwrap();
        while !st.settled && !st.quit && t.elapsed() < SETTLE && !stop.stale() {
            let left = SETTLE.saturating_sub(t.elapsed());
            st = sh.cv.wait_timeout(st, left).unwrap().0;
        }
        drop(st);
        stop.check()?;
    }
    if !left.is_empty() {
        sh.progress.store(0, Ordering::Relaxed);
        for pi in left {
            sh.busy_full.store(true, Ordering::Relaxed);
            // A quick result from a box that runs on Run goes out as a quick one, however much
            // of the image it covers.
            let part = show(sh, req, pi, &plans[pi], (Level::Full, 0, (0, 0)), &runs, &stop, false);
            sh.busy_full.store(false, Ordering::Relaxed);
            if let Some(part) = part? {
                sent.take(pi, &plans[pi], part);
                publish(sh, req, &sent, gen_id);
            }
        }
    }
    if !req.small.is_empty() {
        sent.small = small_pictures(sh, req, &runs, &stop)?;
        publish(sh, req, &sent, gen_id);
    }
    Ok(())
}

/// After a crash outside any one box: every ask is absent, with [`CRASHED`] as the reason, so
/// that the view doesn't stay on "working".
fn show_after_crash(sh: &Arc<Shared>, req: &Arc<Req>, gen_id: u64) {
    sh.busy_full.store(false, Ordering::Relaxed);
    let runs = snapshot(&sh.jobs.lock().unwrap());
    let mut sent = Sent::default();
    for (pi, p) in req.pictures.iter().enumerate() {
        let mut names = Names::new(req, p.frame, Some(&runs));
        for (ai, a) in p.asks.iter().enumerate() {
            let key = match a {
                Asked::Output(o) => names.name(o, Level::Full),
                Asked::Difference(a, b) => h((names.name(a, Level::Full), names.name(b, Level::Full), "difference")),
            };
            sent.shown.push(Ready { shown: Shown { picture: pi, ask: ai, key, full: true, data: Err(Absent::Failed(CRASHED.into())), stats: None, cached: false, work_ms: 0.0 }, stats: None });
        }
    }
    publish(sh, req, &sent, gen_id);
}

fn worker(sh: Arc<Shared>) {
    crate::background_priority(1);
    loop {
        let (req, gen_id, starts) = {
            let mut st = sh.m.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if st.dirty {
                    st.dirty = false;
                    break (st.req.clone(), sh.generation.load(Ordering::Relaxed), std::mem::take(&mut st.start));
                }
                st = sh.cv.wait(st).unwrap();
            }
        };
        let Some(req) = req else { continue };
        let (s2, r2) = (sh.clone(), req.clone());
        let work = std::panic::AssertUnwindSafe(|| {
            let _ = sh.pool.install(move || run(&s2, &r2, gen_id, starts));
        });
        if std::panic::catch_unwind(work).is_err() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| show_after_crash(&sh, &req, gen_id)));
        }
    }
}

#[cfg(test)]
mod stats_tests {
    use super::*;

    fn image(v: f32) -> Image {
        Image { data: vec![v; 16].into(), w: 4, h: 4, frames: 1, part: Part::whole(4, 4, 1), info: Arc::new(ImageInfo::default()), values: Values::counts() }
    }

    #[test]
    fn quick_results_still_held_do_not_push_out_a_side_s_full_statistics() {
        let sides = Mutex::new(Vec::new());
        // A comparison's unchanged side at full size, then a new result's four quick images,
        // all still held, then its full ones.
        let before = image(1.0);
        let first = stats_of(&sides, &before, true, 4);
        let quick: Vec<Image> = (0..4).map(|k| image(10.0 + k as f32)).collect();
        for i in &quick {
            stats_of(&sides, i, false, 4);
        }
        let full: Vec<Image> = (0..3).map(|k| image(20.0 + k as f32)).collect();
        stats_of(&sides, &full[0], true, 4);
        assert!(Arc::ptr_eq(&first, &stats_of(&sides, &before, true, 4)), "the unchanged side's statistics were made again");
        // Used each time, it stays however many others come and go.
        for round in 0..6 {
            let new = image(30.0 + round as f32);
            stats_of(&sides, &new, true, 4);
            assert!(Arc::ptr_eq(&first, &stats_of(&sides, &before, true, 4)));
            stats_of(&sides, &full[round % 3], true, 4);
        }
        // Statistics of an image that is gone are let go.
        drop(quick);
        stats_of(&sides, &before, true, 4);
        assert!(sides.lock().unwrap().iter().all(|k| k.full));
    }
}

#[cfg(test)]
mod progress_tests {
    use super::guessed;

    #[test]
    fn a_box_that_reports_nothing_moves_on_from_its_last_time() {
        // It reports: that is what shows.
        assert_eq!(guessed(0.3, Some((5.0, Some(10.0)))), 0.3);
        // It doesn't: half its last time gone, half way; never the end until it is done.
        assert_eq!(guessed(0.0, Some((5.0, Some(10.0)))), 0.5);
        assert_eq!(guessed(0.0, Some((50.0, Some(10.0)))), 0.95);
        // Never run before: nothing to go on.
        assert_eq!(guessed(0.0, Some((5.0, None))), 0.0);
        assert_eq!(guessed(0.0, None), 0.0);
    }
}
