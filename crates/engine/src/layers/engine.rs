//! Runs a layer stack in the background.
//!
//! The window calls [`Engine::submit`] (which never waits for image work) and collects results
//! with [`Engine::poll`]. A newer request cancels older work. Each request gets a quick preview
//! (the visible region at full resolution, or the whole image at reduced resolution), then the
//! full-resolution result once the settings have stopped changing.
//!
//! A stack is run as a line of boxes in a graph ([`crate::graph::Engine`]): the image's file,
//! then a box for each layer. Results are kept by what produced them, so changing a layer
//! recomputes only from that layer upward and switching a layer back on is usually instant.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rayon::prelude::*;

use super::{ImageInfo, Layer, Plane, SlowReport};
use crate::graph::{self, Absent, Asked, BoxId, Data, DataKind, FileId, FileSpec, Files, Graph, Image, OnScreen, OutRef, OutputDef, Picture, Request, Results, Shape, Shown, Values};

pub use crate::graph::DEFAULT_BUDGET;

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

/// Rotationally averaged power spectrum of a layer's input.
pub struct Profile {
    /// Identifies the input it was made from.
    pub key: u64,
    /// Spatial frequency, cycles per pixel.
    pub freq: Vec<f32>,
    /// log10 of the mean power.
    pub power: Vec<f32>,
}

/// State of a slow layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlowStatus {
    pub running: bool,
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
        let im = crate::reader::open(&src.path, ch)?;
        let data = im.frames_range(crate::reader::channel_frame(im.frames, frame)?, 1)?;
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
        Request { graph: self.graph.clone(), files: self.files.clone(), following: None, pictures: vec![Picture { asks, frame: self.frame, on_screen }], small: Vec::new(), settled }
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

#[derive(Default)]
struct Profiles {
    latest: Mutex<Option<Arc<Profile>>>,
    busy: AtomicBool,
}

pub struct Engine {
    graph: graph::Engine,
    sent: Mutex<Vec<Arc<Sent>>>,
    profiles: Arc<Profiles>,
}

impl Engine {
    /// `wake` is called whenever a new result is ready (it should request a repaint).
    pub fn new(budget: usize, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        Self::with_threads(budget, None, wake)
    }

    /// As [`Engine::new`], using at most `threads` threads for image work.
    pub fn with_threads(budget: usize, threads: Option<usize>, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        Engine { graph: graph::Engine::with_threads(budget, threads, wake), sent: Mutex::new(Vec::new()), profiles: Arc::default() }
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

    /// The image at a point of a stack, if it is held.
    fn held(&self, src: &Source, at: usize, key: u64) -> Option<Plane> {
        if at == 0 {
            return Some(src.plane.clone());
        }
        match self.graph.kept(key)? {
            Data::Image(i) => Some(i.frame(0)),
            _ => None,
        }
    }

    /// The radial FFT of the input of `layer`, for its plot. Returns the latest one straight away
    /// and, if the input has changed, works out the new one in the background.
    pub fn profile_for(&self, src: &Arc<Source>, layers: &[Layer], layer: u64) -> Option<Arc<Profile>> {
        let have = self.profiles.latest.lock().unwrap().clone();
        let Some(i) = layers.iter().filter(|l| l.on).position(|l| l.id == layer) else { return have };
        let line = Line::of(src, layers);
        let key = self.graph.name_of(&line.graph, &line.files, None, &line.points[i], line.frame);
        if have.as_ref().is_none_or(|p| p.key != key) {
            if let Some(plane) = self.held(src, i, key) {
                if !self.profiles.busy.swap(true, Ordering::AcqRel) {
                    let (profiles, woken) = (self.profiles.clone(), self.graph.waker());
                    self.graph.spawn(move || {
                        let (freq, power) = super::spectral::radial_power(&plane.data, plane.w, plane.h);
                        *profiles.latest.lock().unwrap() = Some(Arc::new(Profile { key, freq, power }));
                        profiles.busy.store(false, Ordering::Release);
                        woken();
                    });
                }
            }
        }
        have
    }

    /// A layer's input and, if it has been worked out at full resolution, its output. `None` if
    /// the layer is switched off or its input isn't available yet.
    pub fn layer_planes(&self, src: &Arc<Source>, layers: &[Layer], layer: u64) -> Option<(Plane, Option<Plane>)> {
        let i = layers.iter().filter(|l| l.on).position(|l| l.id == layer)?;
        let line = Line::of(src, layers);
        let keys = self.graph.names_of(&line.graph, &line.files, None, &line.points[i..i + 2], line.frame);
        let input = self.held(src, i, keys[0])?;
        Some((input, self.held(src, i + 1, keys[1])))
    }

    /// The radial FFT most recently worked out.
    pub fn last_profile(&self) -> Option<Arc<Profile>> {
        self.profiles.latest.lock().unwrap().clone()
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
        self.graph.run_status(BoxId(layer)).map(|s| SlowStatus { running: s.running, iterations: s.iterations, current: s.current, complete: s.complete })
    }
}

/// `info` with the size of a full-size `plane`, if a layer that should have changed the size
/// failed and passed its input on. A preview's size depends on rounding.
fn own_size(info: ImageInfo, plane: &Plane, full: bool) -> ImageInfo {
    if full && (plane.w, plane.h) != (info.w, info.h) { ImageInfo { w: plane.w, h: plane.h, ..info } } else { info }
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
    let infos = super::infos(&sent.layers, &src.info);
    // Whether an image is a whole one at full size, not a region of it: a region is only worked
    // on where no layer changes the size, and is then smaller than the source.
    let resized = infos.iter().any(|i| (i.w, i.h, i.scale) != (src.info.w, src.info.h, src.info.scale));
    let at_full = |i: &Image| i.part.step == 1 && (resized || (i.w, i.h) == (src.plane.w, src.plane.h));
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
            let stats = graph::Stats { sorted, hist, hist_range, small: crate::loader::shrink4(&plane.data, plane.w, plane.h, 1) };
            let errors = on.first().map(|l| (l.id, m)).into_iter().collect();
            return Some(of(plane, src.info.clone(), [0, 0, src.info.w, src.info.h], 1, stats, errors, None));
        }
        _ => return None,
    };
    let side = |s: Option<Shown>, info: &ImageInfo| {
        let s = s?;
        let (Ok(Data::Image(i)), Some(stats)) = (s.data, s.stats) else { return None };
        let plane = i.frame(0);
        Some(CompareSide { key: s.key, info: own_size(info.clone(), &plane, at_full(&i)), plane, sorted: stats.sorted, hist: stats.hist, hist_range: stats.hist_range, small: stats.small })
    };
    let compare = sent.probe.and_then(|probe| {
        let (b, a) = (probe.before.min(on.len()), probe.after.min(on.len()));
        Some(Compared { probe, before: side(before, &infos[b])?, after: side(after, &infos[a])?, residual: side(residual, &infos[a]) })
    });
    let plane = i.frame(0);
    // The result's own size and pixel size, and the whole of it in its own pixels. A region is
    // in the source's pixels, which are then the result's.
    let info = own_size(infos.last().cloned().unwrap_or_else(|| src.info.clone()), &plane, at_full(&i));
    let whole = i.part.step != 1 || at_full(&i);
    let rect = if whole { [0, 0, info.w, info.h] } else { i.part.rect };
    let errors = on.iter().filter(|l| !l.filter.slow()).filter_map(|l| state(l)?.error.clone().map(|m| (l.id, m))).collect();
    Some(of(plane, info, rect, i.part.step, lead.stats?, errors, compare))
}

/// Sorted sample and histogram of the values, for the contrast limits and the display.
pub(crate) fn display_stats(data: &[f32], max: usize) -> (Vec<f32>, Vec<u32>, (f32, f32)) {
    let step = (data.len() / max.max(1)).max(1);
    let mut sorted: Vec<f32> = data.iter().step_by(step).copied().filter(|v| v.is_finite()).collect();
    sorted.par_sort_unstable_by(f32::total_cmp);
    let pick = |p: f64| if sorted.is_empty() { 0.0 } else { sorted[((sorted.len() - 1) as f64 * p) as usize] };
    let (lo, hi) = (pick(0.0005), pick(0.9995));
    let hi = if hi > lo { hi } else { flat_top(lo) };
    let mut hist = vec![0u32; 256];
    for v in &sorted {
        let b = ((v - lo) / (hi - lo) * 256.0) as isize;
        if (0..256).contains(&b) {
            hist[b as usize] += 1;
        }
    }
    (sorted, hist, (lo, hi))
}

/// The value `p` per cent of the way through `sorted` (nearest sample); 0 when there are none.
pub fn percentile(sorted: &[f32], p: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * (p / 100.0).clamp(0.0, 1.0)).round() as usize]
}

/// The top of the range for an image of one value, `lo`: a step above it that f32 can hold
/// (`lo + 1` is `lo` again above 2^24, which left an empty range to divide by).
pub fn flat_top(lo: f32) -> f32 {
    lo + (lo.abs() * 1e-6).max(1.0)
}
