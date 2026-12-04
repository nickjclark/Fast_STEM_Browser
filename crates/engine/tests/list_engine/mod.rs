//! For the tests and timing programs that work with a list of layers: asks the graph engine
//! ([`fsb_engine::graph::Engine`]) for a list on one image, and hands back what comes as one
//! result with an optional comparison.
//!
//! A list is run as a line of boxes: the image's file, then a box for each layer, each with its
//! layer's number.
#![allow(dead_code, unused_imports)]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fsb_engine::graph::{self, Absent, Asked, BoxId, Data, DataKind, FileId, FileSpec, Files, Graph, Image, OnScreen, OutRef, OutputDef, Picture, Request, Results, Shape, Shown, Values};
use fsb_engine::contrast::display_stats;
use fsb_engine::filters::{self, ImageInfo, Layer, Plane, SlowReport};

pub use fsb_engine::graph::DEFAULT_BUDGET;

/// An ordered list of layers. Index 0 is applied first.
#[derive(Clone, Default)]
pub struct Stack {
    pub layers: Vec<Layer>,
}

impl Stack {
    pub fn add(&mut self, l: Layer) -> u64 {
        let id = l.id;
        self.layers.push(l);
        id
    }
    pub fn index(&self, id: u64) -> Option<usize> {
        self.layers.iter().position(|l| l.id == id)
    }
    pub fn remove(&mut self, id: u64) {
        self.layers.retain(|l| l.id != id);
    }
    pub fn set_on(&mut self, id: u64, on: bool) {
        if let Some(i) = self.index(id) {
            self.layers[i].on = on;
        }
    }
    /// Move a layer so that it ends up at index `to`.
    pub fn move_to(&mut self, id: u64, to: usize) {
        if let Some(i) = self.index(id) {
            let l = self.layers.remove(i);
            let to = to.min(self.layers.len());
            self.layers.insert(to, l);
        }
    }
    pub fn active(&self) -> usize {
        self.layers.iter().filter(|l| l.on).count()
    }
}

/// The image a stack works on.
#[derive(Clone)]
pub struct Source {
    /// File key, channel, frame.
    pub id: (u64, usize, usize),
    /// What else the image depends on, 0 for a file's own pixels: a pixel size set by hand, or a
    /// 4D-STEM file's detector. Results follow it; the frame stays the frame.
    pub version: u64,
    pub info: ImageInfo,
    pub plane: Plane,
    /// The file, to read its other channels.
    pub path: PathBuf,
}

/// The part of the image on screen, in image pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewHint {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// Two points of the chain to compare: after this many enabled layers. 0 is the source.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Probe {
    pub before: usize,
    pub after: usize,
}

/// One version of the image in a comparison, with its display statistics.
pub struct CompareSide {
    /// Identifies these pixels at full resolution.
    pub key: u64,
    pub plane: Plane,
    /// The whole image at this point of the stack, at full size: its size and pixel size.
    pub info: ImageInfo,
    pub sorted: Vec<f32>,
    pub hist: Vec<u32>,
    pub hist_range: (f32, f32),
    /// A full-resolution side's 4 x 4 shrunk copy (`loader::shrink4`), made off the window's
    /// thread: there it took 60-120 ms a side at 16k.
    pub small: (Vec<f32>, (usize, usize)),
}

/// A comparison, at the same resolution and over the same region as the result it came with.
pub struct Compared {
    pub probe: Probe,
    pub before: CompareSide,
    pub after: CompareSide,
    /// Before minus after; none when a crop, bin or rotate between them changes the size.
    pub residual: Option<CompareSide>,
}

/// A result ready to show.
pub struct Published {
    /// The source it belongs to, and its version.
    pub source: (u64, usize, usize),
    pub version: u64,
    /// Identifies the content (same value = same pixels).
    pub key: u64,
    /// Identifies the request: the source and its enabled layers.
    pub content: u64,
    /// False for a preview.
    pub full: bool,
    pub plane: Plane,
    /// The whole result at full size: its size and pixel size, which crop, bin and rotate change.
    pub info: ImageInfo,
    /// Region of the result it covers: x0, y0, x1, y1 in the result's pixels at full size.
    pub rect: [usize; 4],
    /// Full-size pixels per pixel of `plane`.
    pub step: usize,
    /// Sorted sample of the values, for percentile contrast.
    pub sorted: Vec<f32>,
    pub hist: Vec<u32>,
    pub hist_range: (f32, f32),
    /// A full result's 4 x 4 shrunk copy (as `CompareSide::small`).
    pub small: (Vec<f32>, (usize, usize)),
    /// From the request to this result being ready.
    pub ms: f64,
    /// When it was published.
    pub at: Instant,
    /// Taken from the cache, not worked out.
    pub cached: bool,
    /// Time spent working it out (0 for a cache hit).
    pub work_ms: f64,
    /// A slow layer in the stack has no result for these settings yet, so it passed its input
    /// through: this is not that layer's result.
    pub passed_through: bool,
    /// Layers that could not run (they pass their input through), with the reason.
    pub errors: Vec<(u64, String)>,
    /// Messages from layers about this result.
    pub notes: Vec<(u64, String)>,
    /// The two points asked for with [`Engine::submit_compare`].
    pub compare: Option<Compared>,
}

/// State of a slow layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlowStatus {
    pub running: bool,
    /// Waiting for its turn.
    pub queued: bool,
    pub iterations: u64,
    /// The result still matches the layers below and the layer's settings.
    pub current: bool,
    /// The latest result is the layer's finished one, not a quick preview.
    pub complete: bool,
}

/// The file a stack is on, for the graph: its own channel is the image the window holds, and
/// any other is read from the file. A channel's key is its number.
struct ListFile(Arc<Source>);

impl Files for ListFile {
    fn outputs(&self, _: &FileId) -> Vec<(OutputDef, Shape)> {
        let src = &self.0;
        // Only the frame it is on is known of a list's file: at least that many frames, so that
        // each frame of a series has results of its own.
        let frames = src.id.2 + 1;
        (0..src.info.channels.len().max(src.id.1 + 1))
            .map(|ch| {
                let key = ch.to_string();
                let name = src.info.channels.get(ch).cloned().unwrap_or_else(|| key.clone());
                (OutputDef { key, name, kind: DataKind::Image }, Shape::Image { info: src.info.clone(), frames, values: Values::counts() })
            })
            .collect()
    }
    fn image(&self, _: &FileId, output: &str, frame: usize) -> Result<Plane, String> {
        let src = &self.0;
        let ch: usize = output.parse().map_err(|_| format!("no channel {output}"))?;
        if ch == src.id.1 {
            return Ok(src.plane.clone());
        }
        let im = fsb_engine::reader::open(&src.path, ch)?;
        let data = im.frames_range(fsb_engine::reader::channel_frame(im.frames, frame)?, 1)?;
        Ok(Plane::new(im.w, im.h, data))
    }
}

/// A stack as a graph: the image's file, then a box for each layer, each with its layer's
/// number.
struct Line {
    graph: Arc<Graph>,
    files: Arc<dyn Files>,
    /// The image after each switched-on layer, the file's own first.
    points: Vec<OutRef>,
    frame: usize,
}

impl Line {
    fn of(src: &Arc<Source>, layers: &[Layer]) -> Line {
        let (mut graph, file) = Graph::of_file(FileSpec::Fixed(FileId { key: src.id.0, path: src.path.clone(), version: src.version }));
        let start = OutRef::new(file, &src.id.1.to_string());
        let end = graph.add_chain(start.clone(), layers);
        let mut points = vec![start];
        points.extend(graph.route(&end).rows.into_iter().filter(|r| graph.node(r.node).is_some_and(|n| n.on)).map(|r| OutRef { node: r.node, output: r.leaves_by }));
        Line { graph: Arc::new(graph), files: Arc::new(ListFile(src.clone())), points, frame: src.id.2 }
    }

    /// A request for the stack's result and, with `probe`, the image at its two points and
    /// their difference.
    fn request(&self, view: Option<ViewHint>, settled: bool, probe: Option<Probe>) -> Request {
        let n = self.points.len() - 1;
        let mut asks = vec![Asked::Output(self.points[n].clone())];
        if let Some(p) = probe {
            let (before, after) = (&self.points[p.before.min(n)], &self.points[p.after.min(n)]);
            asks.extend([Asked::Output(before.clone()), Asked::Output(after.clone()), Asked::Difference(before.clone(), after.clone())]);
        }
        let on_screen = view.map(|v| OnScreen { x0: v.x0, y0: v.y0, x1: v.x1, y1: v.y1 });
        Request { graph: self.graph.clone(), files: self.files.clone(), following: None, pictures: vec![Picture { asks, frame: self.frame, on_screen }], settled }
    }
}

/// A request sent, kept to turn its results back into what a stack's are.
struct Sent {
    /// What its results carry ([`Results::content`]), and what [`Published::content`] is.
    content: u64,
    plain: u64,
    src: Arc<Source>,
    layers: Vec<Layer>,
    probe: Option<Probe>,
}

/// How many requests are kept: those not yet answered differ only in what they compare.
const SENT_KEPT: usize = 8;

/// A file at `path` whose channel `info.channel` the caller holds: `frames` frames one after
/// another in `data`, each like `info`. Any other channel is read from the file.
pub fn held_file(path: &std::path::Path, info: &ImageInfo, frames: usize, data: Arc<Vec<f32>>) -> (FileId, String, Arc<dyn Files>) {
    let file = FileId { key: 1, path: path.to_path_buf(), version: 0 };
    let keys = graph::keys_for(&info.channels, info.channel + 1);
    let mut disk = graph::OnDisk::new().reading_ahead();
    disk.tell_like(&file, &keys, info, frames);
    disk.hold_series(&file, &keys[info.channel], info.w, info.h, data);
    (file, keys[info.channel].clone(), Arc::new(disk))
}

/// A list of layers on every frame of a series held in `data`, as a job for the background video
/// run.
pub fn video_job(path: &std::path::Path, info: &ImageInfo, frames: usize, data: Arc<Vec<f32>>, layers: &[Layer]) -> fsb_engine::filters::video::VideoJob {
    let (file, key, files) = held_file(path, info, frames, data);
    let (graph, out) = Graph::of_list(FileSpec::Follow, &key, layers);
    fsb_engine::filters::video::VideoJob { graph: Arc::new(graph), files, file, out, frames }
}

/// A list of layers on one image, worked out now: the result and the first layer that failed.
/// With `stop_at_failure` nothing runs after a failure.
/// The size and pixel size of the image after each switched-on layer of a list on an image like
/// `info`, the image itself first, as the graph the list is a line of says; and how a point
/// moves from one of those levels to another.
pub struct Levels {
    graph: Graph,
    shapes: Vec<(OutRef, OutputDef, Shape)>,
    points: Vec<OutRef>,
}

impl Levels {
    pub fn of(layers: &[Layer], info: &ImageInfo) -> Levels {
        let file = FileId { key: 1, path: PathBuf::new(), version: 0 };
        let mut disk = graph::OnDisk::new();
        disk.tell_like(&file, &["image".to_string()], info, 1);
        let (graph, end) = Graph::of_list(FileSpec::Fixed(file), "image", layers);
        let shapes = graph.shapes(&disk, None);
        let route = graph.route(&end);
        let on = route.rows.into_iter().filter(|r| graph.node(r.node).is_some_and(|n| n.on)).map(|r| OutRef { node: r.node, output: r.leaves_by });
        let points = route.start.into_iter().chain(on).collect();
        Levels { graph, shapes, points }
    }

    pub fn infos(&self) -> Vec<ImageInfo> {
        self.points.iter().map(|o| match &self.shapes.iter().find(|s| s.0 == *o).unwrap().2 {
            Shape::Image { info, .. } => info.clone(),
            s => panic!("not an image: {s:?}"),
        }).collect()
    }

    pub fn map(&self, from: usize, to: usize, p: [f64; 2]) -> [f64; 2] {
        self.graph.map_point(&self.shapes, &self.points[from], &self.points[to], p).unwrap()
    }
}

pub fn run_list(plane: Plane, info: &ImageInfo, layers: &[Layer], run_slow: bool, stop_at_failure: bool) -> (Vec<f32>, Option<fsb_engine::filters::video::LayerFailure>) {
    let info = ImageInfo { w: plane.w, h: plane.h, channels: if info.channels.is_empty() { vec!["image".into()] } else { info.channels.clone() }, ..info.clone() };
    let (file, key, files) = held_file(std::path::Path::new(""), &info, 1, Arc::new(plane.data.to_vec()));
    let (graph, out) = Graph::of_list(FileSpec::Fixed(file), &key, layers);
    let (result, failure) = fsb_engine::filters::video::process_output(&Arc::new(graph), &files, None, &out, 0, None, &fsb_engine::filters::Stop::never(), run_slow, stop_at_failure).unwrap();
    match result {
        Ok(image) => (image.data.to_vec(), failure),
        Err(absent) => (plane.data.to_vec(), failure.or(Some(fsb_engine::filters::video::LayerFailure { layer: "Filters".into(), message: format!("{absent:?}") }))),
    }
}

pub struct Engine {
    graph: graph::Engine,
    sent: Mutex<Vec<Arc<Sent>>>,
}

impl Engine {
    /// `wake` is called whenever a new result is ready (it should request a repaint).
    pub fn new(budget: usize, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        Self::with_threads(budget, None, wake)
    }

    /// As [`Engine::new`], using at most `threads` threads for image work.
    pub fn with_threads(budget: usize, threads: Option<usize>, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        Engine { graph: graph::Engine::with_threads(budget, threads, wake), sent: Mutex::new(Vec::new()) }
    }

    /// As [`Engine::with_threads`], taking its turns from `queue`.
    pub fn with_queue(budget: usize, queue: Arc<fsb_engine::lanes::Queue>, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        Engine { graph: graph::Engine::with_queue(budget, None, queue, wake), sent: Mutex::new(Vec::new()) }
    }

    /// Ask for this stack on this image. `settled` means the settings have stopped changing
    /// (a slider was released), so the full-resolution result can start at once. Returns
    /// straight away; work for any older request is abandoned.
    pub fn submit(&self, src: Arc<Source>, layers: &[Layer], view: Option<ViewHint>, settled: bool) {
        self.submit_compare(src, layers, view, settled, None);
    }

    /// As [`Engine::submit`], and each result also carries the image at the two points of `probe`.
    pub fn submit_compare(&self, src: Arc<Source>, layers: &[Layer], view: Option<ViewHint>, settled: bool, probe: Option<Probe>) {
        let line = Line::of(&src, layers);
        // Held while it is sent, so that its first result finds it kept.
        let mut sent = self.sent.lock().unwrap();
        let content = self.graph.submit(line.request(view, settled, probe));
        let plain = if probe.is_none() { content } else { graph::content_of(line.request(None, false, None)) };
        sent.retain(|s| s.content != content);
        sent.insert(0, Arc::new(Sent { content, plain, src, layers: layers.to_vec(), probe }));
        sent.truncate(SENT_KEPT);
    }

    /// The key a full-resolution result of this stack carries right now, counting how far its
    /// slow layers have got.
    pub fn result_key(&self, src: &Arc<Source>, layers: &[Layer]) -> u64 {
        let line = Line::of(src, layers);
        self.graph.name_of(&line.graph, &line.files, None, line.points.last().unwrap(), line.frame)
    }

    /// What a request for this source and these layers would be identified by.
    pub fn content_of(src: &Source, layers: &[Layer]) -> u64 {
        graph::content_of(Line::of(&Arc::new(src.clone()), layers).request(None, false, None))
    }

    /// Forget the current request and abandon its work (nothing to compute for this image).
    pub fn clear(&self) {
        self.graph.clear();
    }

    /// Abandon the full-resolution work in progress. The preview stays on screen; changing any
    /// setting starts again.
    pub fn stop_current(&self) {
        self.graph.stop_current();
    }

    /// Fraction done of a full-resolution filter that reports progress, while one runs.
    pub fn progress(&self) -> Option<f32> {
        self.graph.progress()
    }

    /// The newest result since the last call, if any.
    pub fn poll(&self) -> Option<Published> {
        let results = self.graph.poll()?;
        let sent = self.sent.lock().unwrap().iter().find(|s| s.content == results.content).cloned()?;
        published(&sent, results)
    }

    /// Bytes of results held in the cache.
    pub fn cache_bytes(&self) -> usize {
        self.graph.cache_bytes()
    }

    /// Forget every result held, so the next ones are worked out again (for timing them).
    pub fn forget_results(&self) {
        self.graph.forget_results();
    }

    pub fn cache_entries(&self) -> usize {
        self.graph.cache_entries()
    }

    /// Start a slow layer of the current stack, in the background.
    pub fn run_slow(&self, layer: u64) {
        self.graph.run(BoxId(layer));
    }

    /// Stop a slow layer. Its latest result stays in use.
    pub fn stop_slow(&self, layer: u64) {
        self.graph.stop_run(BoxId(layer));
    }

    /// Stop the slow layers running on any frame of this file and channel. Their latest results
    /// stay in use if the layers come back.
    pub fn stop_slow_of(&self, file: (u64, usize)) {
        self.graph.stop_runs_of(file.0, &file.1.to_string());
    }

    /// What a slow layer's run is doing, how far it has got (0 to 1) and how long it has run: for
    /// its row while it runs.
    pub fn slow_stage(&self, layer: u64) -> Option<(Option<String>, f32, std::time::Duration)> {
        self.graph.run_stage(BoxId(layer))
    }

    /// What a slow layer found, how far it has got (0 to 1) and any error.
    pub fn slow_detail(&self, layer: u64) -> Option<(SlowReport, f32, Option<String>)> {
        self.graph.run_detail(BoxId(layer))
    }

    /// A slow layer (Patch-PCA, Noise2Void) is working on any image.
    pub fn slow_running(&self) -> bool {
        self.graph.running()
    }

    pub fn slow_status(&self, layer: u64) -> Option<SlowStatus> {
        self.graph.run_status(BoxId(layer)).map(|s| SlowStatus { running: s.running, queued: s.queued, iterations: s.iterations, current: s.current, complete: s.complete })
    }
}

/// A graph's results as a stack's: the first thing shown is the stack's result, and with a
/// comparison the next three are its two points and their difference.
fn published(sent: &Sent, r: Results) -> Option<Published> {
    let src = &sent.src;
    let mut shown: [Option<Shown>; 4] = Default::default();
    for s in r.shown {
        if let Some(place) = shown.get_mut(s.ask).filter(|_| s.picture == 0) {
            *place = Some(s);
        }
    }
    let [lead, before, after, residual] = shown;
    let lead = lead?;
    let (key, full, cached, work_ms) = (lead.key, lead.full, lead.cached, lead.work_ms);
    let on: Vec<&Layer> = sent.layers.iter().filter(|l| l.on).collect();
    let state = |l: &Layer| r.boxes.iter().find(|b| b.node == BoxId(l.id));
    let of = |plane: Plane, info: ImageInfo, rect: [usize; 4], step: usize, stats: graph::Stats, errors: Vec<(u64, String)>, compare: Option<Compared>| Published {
        source: src.id,
        version: src.version,
        key,
        content: sent.plain,
        full,
        plane,
        info,
        rect,
        step,
        sorted: stats.sorted,
        hist: stats.hist,
        hist_range: stats.hist_range,
        small: stats.small,
        ms: r.ms,
        at: r.at,
        cached,
        work_ms,
        passed_through: on.iter().any(|l| l.filter.slow() && state(l).is_some_and(|b| b.passed)),
        errors,
        notes: on.iter().filter_map(|l| state(l)?.note.clone().map(|m| (l.id, m))).collect(),
        compare,
    };
    let i = match lead.data {
        Ok(Data::Image(i)) => i,
        // After a crash outside any one layer: the image without its layers, and the reason.
        Err(Absent::Failed(m)) if m == graph::CRASHED => {
            let plane = src.plane.clone().owned();
            let (sorted, hist, hist_range) = display_stats(&plane.data, 1 << 18);
            let stats = graph::Stats { sorted, hist, hist_range, small: fsb_engine::loader::shrink4(&plane.data, plane.w, plane.h, 1) };
            let errors = on.first().map(|l| (l.id, m)).into_iter().collect();
            return Some(of(plane, src.info.clone(), [0, 0, src.info.w, src.info.h], 1, stats, errors, None));
        }
        _ => return None,
    };
    // Each image carries its own size and pixel size.
    let side = |s: Option<Shown>| {
        let s = s?;
        let (Ok(Data::Image(i)), Some(stats)) = (s.data, s.stats) else { return None };
        let plane = i.frame(0);
        Some(CompareSide { key: s.key, info: (*i.info).clone(), plane, sorted: stats.sorted, hist: stats.hist, hist_range: stats.hist_range, small: stats.small })
    };
    let compare = sent.probe.and_then(|probe| {
        Some(Compared { probe, before: side(before)?, after: side(after)?, residual: side(residual) })
    });
    let plane = i.frame(0);
    let errors = on.iter().filter(|l| !l.filter.slow()).filter_map(|l| state(l)?.error.clone().map(|m| (l.id, m))).collect();
    Some(of(plane, (*i.info).clone(), i.part.rect, i.part.step, lead.stats?, errors, compare))
}
