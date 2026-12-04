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
//! A box that picks frames ([`Frames::Picked`]) is not run: its output is the frame it picks of
//! what it reads, under that frame's name. A box that works on a whole series
//! ([`Frames::Series`]) is given each image wired into it as its frames, each worked out when
//! the box asks for it.
//!
//! [`work_out`] works out one output on the caller's thread, with the same walk.
//!
//! A box that runs in the background ([`Runs::Background`]) is started where a walk meets it with
//! no result for its name, and goes on until its box leaves the graph or its name changes. Until
//! its result is there the last it finished stands in. It takes its turn in the queue that runs
//! on Run use, one heavy job at a time.
//!
//! Not here yet: a box that works on a whole series and runs on Run or in the background. An
//! output of one is absent, with the reason.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::ask::{Absent, Asked, BoxState, Picture, Reading, Request, Results, RunStatus, Shown, SmallRequest, Stats};
use super::data::{Data, DataKind, Feed, Image, Part, Rgba, Shape, Values};
use super::def::{BoxDef, Frames, In, Job, Made, OutputDef, Pass, Runs, Series, Wired};
use super::graph::{BoxId, FileId, FileSpec, Files, Graph, InRef, Node, OutRef, REMOVED, What};
use super::read::Read;
use crate::contrast::display_stats;
use crate::filters::{Cancelled, Channels, FilterError, ImageInfo, NoChannels, Params, Plane, Quality, SlowReport, Stop, WeakData, dsp, guarded, hash_params};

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
/// As [`SETTLE`], where a box behind the picture makes a rougher result on the quick pass.
const SETTLE_DIFFERING: Duration = Duration::from_millis(250);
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
    /// The whole image at full size, on the quick pass: only a box that makes a rougher result
    /// there (`quick_differs`) tells it from `Full`.
    Quick,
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
    if matches!(lv, Level::Full | Level::Quick) { full } else { h((full, lv)) }
}

/// Something at full size brought to a level. Only an image and a colour picture have levels.
fn derive(d: &Data, lv: Level) -> Data {
    if let Data::Colour(c) = d {
        return match lv {
            Level::Full | Level::Quick => d.clone(),
            Level::Reduced(k) => Data::Colour(Arc::new(c.reduced(k as usize))),
            Level::Crop { x0, y0, w, h } => Data::Colour(Arc::new(c.cropped(x0 as usize, y0 as usize, w as usize, h as usize))),
        };
    }
    let Data::Image(i) = d else { return d.clone() };
    match lv {
        Level::Full | Level::Quick => d.clone(),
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

/// One frame of an image that has several, as a part of it and not a copy. Past its last frame,
/// the last.
fn framed(d: Data, k: usize) -> Data {
    match d {
        Data::Image(i) if i.frames > 1 => Data::Image(Image { data: i.frame(k.min(i.frames - 1)).data, frames: 1, ..i }),
        d => d,
    }
}

/// What the image cache counts: images and colour pictures. Scans and spectrum images are
/// counted by the second store (`Big`).
fn bytes_of(d: &Data) -> usize {
    match d {
        Data::Image(i) => i.data.len() * 4,
        Data::Colour(c) => c.px.len() + c.bright.len() * 4,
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
        Data::Colour(c) => Shape::Colour { info: (*c.info).clone() },
        d => Shape::Unknown(d.kind()),
    }
}

/// The first minus the second, for two images of one size and pixel size: across a crop, bin or
/// rotation the same pixel is not the same place.
pub(crate) fn difference(a: &Data, b: &Data) -> Result<Data, String> {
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

mod req;
mod store;
mod walk;
mod work;

use req::*;
pub use store::Kept;
use store::*;
use walk::*;
use work::*;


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

/// What identifies one output of a graph on a file, whatever frame: the content number of a
/// request for that output alone, named at the first frame. The background video run goes by it,
/// and so does whatever hands it a frame worked out elsewhere.
pub fn output_content(graph: &Arc<Graph>, files: &Arc<dyn Files>, following: Option<&FileId>, out: &OutRef) -> u64 {
    let picture = Picture { asks: vec![Asked::Output(out.clone())], frame: 0, on_screen: None };
    content_of(Request { graph: graph.clone(), files: files.clone(), following: following.cloned(), pictures: vec![picture], settled: true })
}

impl Engine {
    /// `wake` is called whenever new results are ready (it should ask for a repaint).
    pub fn new(budget: usize, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        Self::with_threads(budget, None, wake)
    }

    /// As [`Engine::new`]; with `Some(n)` the engine has a pool of `n` threads of its own, else it
    /// works in the picture lane.
    pub fn with_threads(budget: usize, threads: Option<usize>, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        Self::with_queue(budget, threads, crate::lanes::Queue::new(), wake)
    }

    /// As [`Engine::with_threads`], with the queue that gives heavy jobs their turns: given, so that
    /// other heavy work of the program shares it.
    pub fn with_queue(budget: usize, threads: Option<usize>, queue: Arc<crate::lanes::Queue>, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let pool = threads.map(|n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n.max(1))
                .thread_name(|i| format!("layers{i}"))
                .start_handler(|_| crate::background_priority(1))
                .build()
                .expect("thread pool")
        });
        let sh = Arc::new(Shared {
            m: Mutex::new(St::default()),
            cv: Condvar::new(),
            generation: Arc::new(AtomicU64::new(0)),
            kept: Arc::new(Store::new(budget)),
            out: Mutex::new(None),
            last: Mutex::new(None),
            busy_full: AtomicBool::new(false),
            picture_busy: AtomicBool::new(false),
            small: Mutex::new(SmallSt::default()),
            small_cv: Condvar::new(),
            small_gen: Arc::new(AtomicU64::new(0)),
            small_out: Mutex::new(None),
            small_colour_out: Mutex::new(None),
            pool,
            queue,
            wake,
            sides: Mutex::new(Vec::new()),
        });
        let weak = Arc::downgrade(&sh);
        let _ = sh.kept.starter.set(Box::new(move |s| {
            if let Some(sh) = weak.upgrade() {
                start_bg(&sh, s);
            }
        }));
        let weak = Arc::downgrade(&sh);
        let _ = sh.kept.read_starter.set(Box::new(move |s| {
            if let Some(sh) = weak.upgrade() {
                start_read(&sh, s);
            }
        }));
        let s2 = sh.clone();
        std::thread::Builder::new().name("layers".into()).spawn(move || worker(s2)).unwrap();
        let s3 = sh.clone();
        std::thread::Builder::new().name("small".into()).spawn(move || small_worker(s3)).unwrap();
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
        // A box that has left the graph stops, whatever else changed.
        self.sh.kept.sweep_bg(&req);
        self.sh.kept.sweep_reads(&req);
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
                *self.sh.last.lock().unwrap() = None;
                st.req = Some(Arc::new(req));
                st.settled = settled;
                st.dirty = true;
            }
        }
        drop(st);
        self.sh.cv.notify_all();
        content
    }

    /// Ask for small pictures, apart from the pictures: they are made when the picture's worker
    /// has nothing in hand, one by one, in the idle lane. A request with the same outputs, named
    /// the same, changes nothing; another stops the work for the last. An empty list stops it.
    pub fn submit_small(&self, r: SmallRequest) {
        let req = Req::with_small(Request { graph: r.graph, files: r.files, following: r.following, pictures: Vec::new(), settled: true }, r.small);
        let mut st = self.sh.small.lock().unwrap();
        if st.req.as_ref().is_some_and(|old| old.content == req.content) {
            return;
        }
        self.sh.small_gen.fetch_add(1, Ordering::Relaxed);
        *self.sh.small_out.lock().unwrap() = None;
        *self.sh.small_colour_out.lock().unwrap() = None;
        st.dirty = !req.small.is_empty();
        st.req = Some(Arc::new(req));
        drop(st);
        self.sh.small_cv.notify_all();
    }

    /// Stop the small pictures in hand and forget the request for them.
    pub fn stop_small(&self) {
        let mut st = self.sh.small.lock().unwrap();
        self.sh.small_gen.fetch_add(1, Ordering::Relaxed);
        *st = SmallSt::default();
        *self.sh.small_out.lock().unwrap() = None;
        *self.sh.small_colour_out.lock().unwrap() = None;
    }

    /// The small pictures made so far for the newest small request, if there are more than at the
    /// last call.
    pub fn poll_small(&self) -> Option<Vec<(OutRef, u64, Image)>> {
        self.sh.small_out.lock().unwrap().take()
    }

    /// The small pictures of the outputs that are colour pictures, made so far, as
    /// [`Engine::poll_small`] gives the others.
    pub fn poll_small_colour(&self) -> Option<Vec<(OutRef, u64, Arc<Rgba>)>> {
        self.sh.small_colour_out.lock().unwrap().take()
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
        let req = Req::new(Request { graph: graph.clone(), files: files.clone(), following: following.cloned(), pictures: Vec::new(), settled: false });
        let runs = self.sh.kept.ran();
        let mut names = Names::new(&req, frame, Some(&runs));
        outs.iter().map(|o| names.name(o, Level::Full)).collect()
    }

    /// The result kept under a name, if it is still kept.
    pub fn kept(&self, name: u64) -> Option<Data> {
        self.sh.kept.cache.lock().unwrap().get(name)
    }

    /// Forget the request and abandon its work.
    pub fn clear(&self) {
        let mut st = self.sh.m.lock().unwrap();
        self.sh.generation.fetch_add(1, Ordering::Relaxed);
        st.req = None;
        st.dirty = false;
        drop(st);
        *self.sh.out.lock().unwrap() = None;
        *self.sh.last.lock().unwrap() = None;
        self.stop_small();
    }

    /// Abandon the full-size work in hand. The quick result stays on screen; changing any
    /// setting starts again.
    pub fn stop_current(&self) {
        self.sh.generation.fetch_add(1, Ordering::Relaxed);
        self.sh.cv.notify_all();
    }

    /// How far the full-size work has got, 0 to 1, while there is some.
    pub fn progress(&self) -> Option<f32> {
        let of = self.sh.kept.stack_of.load(Ordering::Relaxed).max(1) as f32;
        let at = self.sh.kept.stack_at.load(Ordering::Relaxed) as f32;
        let timing = *self.sh.kept.timing.lock().unwrap();
        let this = guessed(self.sh.kept.progress.load(Ordering::Relaxed) as f32 / 1000.0, timing.map(|(t, e)| (t.elapsed().as_secs_f64(), e)));
        self.sh.busy_full.load(Ordering::Relaxed).then(|| ((at + this) / of).min(1.0))
    }

    /// Bytes of results kept.
    pub fn cache_bytes(&self) -> usize {
        self.sh.kept.cache.lock().unwrap().bytes
    }

    /// Forget every result kept, so the next ones are worked out again (for timing them).
    pub fn forget_results(&self) {
        let mut c = self.sh.kept.cache.lock().unwrap();
        c.map.clear();
        c.bytes = 0;
        drop(c);
        self.sh.kept.forget_big();
    }

    /// Forgets the results held and what this box keeps for itself, so that its next run does all
    /// its work again. The scans and spectrum images read are kept: for timing a run.
    pub fn forget_run(&self, node: BoxId) {
        let mut c = self.sh.kept.cache.lock().unwrap();
        c.map.clear();
        c.bytes = 0;
        drop(c);
        self.sh.kept.forget_slot(node);
    }

    /// Bytes of 4D scans and spectrum images kept, and of what boxes keep for themselves.
    pub fn big_bytes(&self) -> u64 {
        self.sh.kept.big_bytes()
    }

    pub fn cache_entries(&self) -> usize {
        self.sh.kept.cache.lock().unwrap().map.len()
    }

    /// Runs `work` on the engine's threads.
    pub fn spawn(&self, work: impl FnOnce() + Send + 'static) {
        self.sh.spawn(work);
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
        if let Some(j) = self.sh.kept.jobs.lock().unwrap().get(&node) {
            j.stop.store(true, Ordering::Relaxed);
        }
        if let Some(j) = self.sh.kept.bg.lock().unwrap().get(&node) {
            j.stop.store(true, Ordering::Relaxed);
        }
        for j in self.sh.kept.reads.lock().unwrap().values().filter(|j| j.owner == node) {
            j.read.flag().store(true, Ordering::Relaxed);
        }
    }

    /// What is working, in the order it started: runs on Run and in the background, each with how
    /// far it has got (below 0: no fraction) and its Stop.
    pub fn work(&self) -> Vec<crate::task::Bar> {
        let mut rows: Vec<(Instant, crate::task::Bar)> = Vec::new();
        for j in self.sh.kept.jobs.lock().unwrap().values().filter(|j| j.running) {
            rows.push((j.started, bar_of(&j.label, j.queued, &j.progress, &j.stage, &j.stop)));
        }
        for j in self.sh.kept.bg.lock().unwrap().values().filter(|j| j.running) {
            rows.push((j.started, bar_of(&j.label, j.queued, &j.progress, &j.stage, &j.stop)));
        }
        for j in self.sh.kept.reads.lock().unwrap().values().filter(|j| j.running) {
            let (frac, what) = j.read.state();
            rows.push((j.started, crate::task::Bar { frac, what: if what.is_empty() { "Reading".to_string() } else { what }, stop: Some(j.read.flag().clone()) }));
        }
        rows.sort_by_key(|r| r.0);
        rows.into_iter().map(|r| r.1).collect()
    }

    /// Stop the runs that have this output of this file behind them, on any frame. Their latest
    /// results stay in use if their boxes come back.
    pub fn stop_runs_of(&self, file: u64, output: &str) {
        for j in self.sh.kept.jobs.lock().unwrap().values() {
            if j.home.iter().any(|(k, o, _)| *k == file && o == output) {
                j.stop.store(true, Ordering::Relaxed);
            }
        }
    }

    /// What a box's run is doing, how far it has got (0 to 1) and how long it has run, while it
    /// runs.
    pub fn run_stage(&self, node: BoxId) -> Option<(Option<String>, f32, Duration)> {
        let jobs = self.sh.kept.jobs.lock().unwrap();
        let j = jobs.get(&node).filter(|j| j.running)?;
        let stage = j.stage.lock().unwrap().clone();
        Some((stage, j.progress.load(Ordering::Relaxed) as f32 / 1000.0, j.started.elapsed()))
    }

    /// What a box's run found, how far it has got (0 to 1) and any error.
    pub fn run_detail(&self, node: BoxId) -> Option<(SlowReport, f32, Option<String>)> {
        if let Some(j) = self.sh.kept.bg.lock().unwrap().get(&node) {
            let r = j.report.lock().unwrap().clone();
            return Some((r, j.progress.load(Ordering::Relaxed) as f32 / 1000.0, j.error.clone()));
        }
        let jobs = self.sh.kept.jobs.lock().unwrap();
        let j = jobs.get(&node)?;
        let r = j.report.lock().unwrap().clone();
        Some((r, j.progress.load(Ordering::Relaxed) as f32 / 1000.0, j.error.clone()))
    }

    /// A box that runs on Run has its turn and is working, on any image.
    pub fn holding(&self) -> bool {
        self.sh.kept.jobs.lock().unwrap().values().any(|j| j.running && !j.queued)
    }

    /// Stop the box that has its turn, on any image. Runs waiting for theirs go on to start.
    pub fn stop_holding(&self) {
        for j in self.sh.kept.jobs.lock().unwrap().values().filter(|j| j.running && !j.queued) {
            j.stop.store(true, Ordering::Relaxed);
        }
    }

    /// A box that runs on Run is working, on any image.
    pub fn running(&self) -> bool {
        self.sh.kept.jobs.lock().unwrap().values().any(|j| j.running)
    }

    /// A box that runs in the background: whether it is working now, and whether its latest result
    /// is a finished one. None before it has started.
    pub fn background_status(&self, node: BoxId) -> Option<(bool, bool)> {
        let bg = self.sh.kept.bg.lock().unwrap();
        let j = bg.get(&node)?;
        Some((j.running, !j.latest.is_empty() && j.complete))
    }

    pub fn run_status(&self, node: BoxId) -> Option<RunStatus> {
        let req = self.sh.m.lock().unwrap().req.clone();
        let jobs = self.sh.kept.jobs.lock().unwrap();
        let j = jobs.get(&node)?;
        let current = req.as_ref().is_some_and(|r| run_matches(r, node, j, &snapshot(&jobs)));
        Some(RunStatus { running: j.running, queued: j.running && j.queued, iterations: j.iterations, current, complete: !j.latest.is_empty() && j.complete })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.sh.generation.fetch_add(1, Ordering::Relaxed);
        for j in self.sh.kept.jobs.lock().unwrap().values() {
            j.stop.store(true, Ordering::Relaxed);
        }
        for j in self.sh.kept.bg.lock().unwrap().values() {
            j.stop.store(true, Ordering::Relaxed);
        }
        for j in self.sh.kept.reads.lock().unwrap().values() {
            j.read.flag().store(true, Ordering::Relaxed);
        }
        self.sh.small_gen.fetch_add(1, Ordering::Relaxed);
        self.sh.small.lock().unwrap().quit = true;
        self.sh.small_cv.notify_all();
        self.sh.m.lock().unwrap().quit = true;
        self.sh.cv.notify_all();
    }
}

/// How [`work_out`] goes about it.
pub struct Now<'a> {
    /// Boxes that run on Run are run, to their end. Otherwise they pass their main input on.
    pub run_slow: bool,
    /// End at the first box that fails: the result will not be used.
    pub stop_at_failure: bool,
    pub stop: &'a Stop,
    /// The other channels of the file at the frame asked for, where the caller holds them.
    /// Otherwise a box that reads them gets them through the files.
    pub channels: Option<&'a dyn Channels>,
}

/// What [`work_out`] made.
pub struct Worked {
    /// The result's name: the one the engine in the background gives the same result, where no
    /// box that runs on Run is behind it.
    pub name: u64,
    pub data: Result<Data, Absent>,
    /// The first box that failed, with the reason. It passed its main input on.
    pub failed: Option<(BoxId, String)>,
}

/// One frame of one output of a graph, worked out now, at full size, on the caller's thread: for
/// saving, and for the frames of a video. Boxes are run, guarded against a crash and named as the
/// engine in the background does it, by the same walk; there is no quick result first. What is
/// worked out on the way stays in `kept`.
pub fn work_out(kept: &Kept, graph: &Arc<Graph>, files: &Arc<dyn Files>, following: Option<&FileId>, out: &OutRef, frame: usize, how: &Now) -> Result<Worked, Cancelled> {
    let req = Arc::new(Req::new(Request { graph: graph.clone(), files: files.clone(), following: following.cloned(), pictures: Vec::new(), settled: true }));
    let runs = HashMap::new();
    let mut behind = Vec::new();
    req.behind(out, &mut behind);
    let told = Told { first: Mutex::new(None), end_there: how.stop_at_failure, ended: AtomicBool::new(false) };
    let mut walk = Walk::new(&kept.0, &req, frame, Level::Full, how.stop, &runs, &behind).now(how.run_slow, Some(&told), how.channels);
    let name = walk.names.name(out, Level::Full);
    let got = walk.get(out);
    drop(walk);
    let first = told.first.lock().unwrap().take();
    match (got, first) {
        // Ended at the box that failed: what it would have passed on.
        (Err(Cancelled), Some((node, m, passed))) if told.ended.load(Ordering::Relaxed) => Ok(Worked { name, data: passed.ok_or_else(|| Absent::Failed(m.clone())), failed: Some((node, m)) }),
        (Err(c), _) => Err(c),
        (Ok(got), first) => Ok(Worked { name, data: got.map_err(|m| m.asked(out.node)), failed: first.map(|(node, m, _)| (node, m)) }),
    }
}

/// For each output, whether its name on the quick pass at full size differs from its full one.
#[cfg(test)]
pub(super) fn quick_names_differ(r: Request, outs: &[OutRef]) -> Vec<bool> {
    let req = Req::new(r);
    let mut names = Names::new(&req, 0, None);
    outs.iter().map(|o| names.name(o, Level::Quick) != names.name(o, Level::Full)).collect()
}
