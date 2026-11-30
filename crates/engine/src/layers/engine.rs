//! Runs a layer stack in the background.
//!
//! The window calls [`Engine::submit`] (which never waits for image work) and collects results
//! with [`Engine::poll`]. A newer request cancels older work. Each request gets a quick preview
//! (the visible region at full resolution, or the whole image at reduced resolution), then the
//! full-resolution result once the settings have stopped changing.
//!
//! Results are cached by what produced them (the source and the chain of enabled layers up to
//! that point), so changing a layer recomputes only from that layer upward and switching a
//! layer back on is usually instant. The cache has a size limit and drops the least recently
//! used results first.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::{Cancelled, Channels, Cx, FilterError, ImageInfo, Layer, Plane, Quality, SlowReport, Stop, dsp};

/// Images up to this many pixels skip the preview: the full result is about as quick.
const PREVIEW_ABOVE: usize = 1_300_000;
/// Reduced previews aim for about this many pixels.
const PREVIEW_PIXELS: f64 = 1_050_000.0;
/// A visible region up to this size is previewed at full resolution.
const REGION_MAX: f64 = 1_600_000.0;
/// Start the full-resolution result this long after the last change, even during a drag.
const SETTLE: Duration = Duration::from_millis(150);
/// Default limit on cached results.
pub const DEFAULT_BUDGET: usize = 4 << 30;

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

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Level {
    Full,
    Reduced(u32),
    Crop { x0: u32, y0: u32, w: u32, h: u32 },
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
    /// A full-resolution side's 4 x 4 shrunk copy (`loader::shrink4`), made here: on the window's
    /// thread it took 60-120 ms a side at 16k.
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

struct Req {
    src: Arc<Source>,
    layers: Vec<Layer>,
    content: u64,
    view: Option<ViewHint>,
    at: Instant,
    probe: Option<Probe>,
}

struct Cached {
    plane: Plane,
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
    fn get(&mut self, k: u64) -> Option<Plane> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(&k).map(|e| {
            e.used = t;
            e.plane.clone()
        })
    }
    fn put(&mut self, k: u64, plane: Plane) {
        self.tick += 1;
        let b = plane.bytes();
        if let Some(old) = self.map.insert(k, Cached { plane, used: self.tick }) {
            self.bytes -= old.plane.bytes();
        }
        self.bytes += b;
        while self.bytes > self.budget {
            let Some(v) = self.map.iter().filter(|(q, _)| **q != k).min_by_key(|(_, e)| e.used).map(|(q, _)| *q) else { break };
            if let Some(e) = self.map.remove(&v) {
                self.bytes -= e.plane.bytes();
            }
        }
    }
}

struct SlowJob {
    source: (u64, usize, usize),
    /// Chain key below the layer, and a hash of the layer's settings, when it was started.
    input: u64,
    settings: u64,
    stop: Arc<AtomicBool>,
    running: bool,
    iterations: u64,
    latest: Option<Plane>,
    /// `latest` is the finished result, not a quick one.
    complete: bool,
    /// Identifies `latest`: never the same for two results, even from different runs.
    revision: u64,
    report: Arc<Mutex<SlowReport>>,
    progress: Arc<AtomicU32>,
    /// What it is doing now, in a few words, as the filter says (`Cx::say`).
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
    start_slow: Vec<u64>,
}

struct Shared {
    m: Mutex<St>,
    cv: Condvar,
    generation: Arc<AtomicU64>,
    cache: Mutex<Cache>,
    out: Mutex<Option<Published>>,
    errs: Mutex<HashMap<u64, String>>,
    notes: Mutex<HashMap<u64, String>>,
    profile: Mutex<Option<Arc<Profile>>>,
    profile_busy: AtomicBool,
    slow: Mutex<HashMap<u64, SlowJob>>,
    /// Progress of the filter running at full resolution, 0 to 1000, and whether one is.
    progress: AtomicU32,
    /// Which of the stack's filters is running (from 0), and how many run: the bar is for the
    /// whole stack, not each filter in turn from 0.
    stack_at: AtomicU32,
    stack_of: AtomicU32,
    busy_full: AtomicBool,
    /// Seconds a megapixel each filter took at full resolution, from its runs so far, and when
    /// the one running now started and how long it should take: for a filter that reports no
    /// progress of its own, which left the bar at 0 % until it finished.
    rates: Mutex<HashMap<&'static str, f64>>,
    timing: Mutex<Option<(Instant, Option<f64>)>>,
    pool: rayon::ThreadPool,
    wake: Box<dyn Fn() + Send + Sync>,
    /// The display statistics and shrunk copy last made for a few planes (`side_stats`).
    sides: Mutex<Vec<Arc<SideStats>>>,
}

/// A plane's display statistics and, at full resolution, its 4 x 4 shrunk copy, kept for the
/// plane itself: during a drag in a comparison the side that doesn't change, and the result shown
/// when it is also a side, were worked out again for every result (the shrunk copy 60-120 ms a
/// side at 16k).
struct SideStats {
    data: super::WeakData,
    full: bool,
    sorted: Vec<f32>,
    hist: Vec<u32>,
    hist_range: (f32, f32),
    small: (Vec<f32>, (usize, usize)),
}

/// How many planes' statistics are kept: a comparison's three sides and the result shown.
const SIDES_KEPT: usize = 4;

/// [`SideStats`] for `plane`: kept from before, or made and kept.
fn side_stats(sh: &Shared, plane: &Plane, full: bool) -> Arc<SideStats> {
    {
        let mut kept = sh.sides.lock().unwrap();
        kept.retain(|k| k.data.alive());
        if let Some(k) = kept.iter().find(|k| k.full == full && k.data.is(&plane.data)) {
            return k.clone();
        }
    }
    let (sorted, hist, hist_range) = display_stats(&plane.data, if full { 1 << 18 } else { 1 << 16 });
    let small = if full { crate::loader::shrink4(&plane.data, plane.w, plane.h, 1) } else { (Vec::new(), (0, 0)) };
    let k = Arc::new(SideStats { data: plane.data.downgrade(), full, sorted, hist, hist_range, small });
    let mut kept = sh.sides.lock().unwrap();
    kept.insert(0, k.clone());
    kept.truncate(SIDES_KEPT);
    k
}

pub struct Engine {
    sh: Arc<Shared>,
}

/// Numbers the results of slow layers.
static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);

fn hash2(a: u64, b: impl Hash) -> u64 {
    let mut s = DefaultHasher::new();
    a.hash(&mut s);
    b.hash(&mut s);
    s.finish()
}

fn settings_hash(l: &Layer) -> u64 {
    let mut s = DefaultHasher::new();
    l.hash_settings(&mut s);
    s.finish()
}

fn root_key(id: (u64, usize, usize)) -> u64 {
    hash2(0x51a7, id)
}

/// The key of the image itself: its file, channel and frame, and its version.
fn source_key(src: &Source) -> u64 {
    if src.version == 0 { root_key(src.id) } else { hash2(root_key(src.id), src.version) }
}

/// Identifies what a request asks for. A layer that is off does not count, so switching it
/// leaves the results of the others valid.
fn content_key(src: &Source, layers: &[Layer]) -> u64 {
    let mut k = source_key(src);
    for l in layers.iter().filter(|l| l.on) {
        k = hash2(k, (settings_hash(l), l.id * l.filter.slow() as u64));
    }
    k
}

impl Engine {
    /// `wake` is called whenever a new result is ready (it should request a repaint).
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
            profile: Mutex::new(None),
            profile_busy: AtomicBool::new(false),
            slow: Mutex::new(HashMap::new()),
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

    /// Ask for this stack on this image. `settled` means the settings have stopped changing
    /// (a slider was released), so the full-resolution result can start at once. Returns
    /// straight away; work for any older request is abandoned.
    pub fn submit(&self, src: Arc<Source>, layers: &[Layer], view: Option<ViewHint>, settled: bool) {
        self.submit_compare(src, layers, view, settled, None);
    }

    /// As [`Engine::submit`], and each result also carries the image at the two points of `probe`.
    pub fn submit_compare(&self, src: Arc<Source>, layers: &[Layer], view: Option<ViewHint>, settled: bool, probe: Option<Probe>) {
        let content = content_key(&src, layers);
        let mut st = self.sh.m.lock().unwrap();
        if st.req.as_ref().is_some_and(|r| r.content == content) {
            // Only the view, the comparison or the settled state changed: don't disturb work in
            // progress. A new comparison is answered from the cache where it can be.
            let new_probe = st.req.as_ref().is_some_and(|r| r.probe != probe);
            if new_probe || st.req.as_ref().is_some_and(|r| r.view != view) {
                st.req = Some(Arc::new(Req { src, layers: layers.to_vec(), content, view, at: Instant::now(), probe }));
            }
            st.dirty |= new_probe;
            st.settled |= settled;
        } else {
            self.sh.generation.fetch_add(1, Ordering::Relaxed);
            // A result for the old settings not yet collected would be taken as this one's
            // (and as finished, so the new run's progress and Stop wouldn't show).
            *self.sh.out.lock().unwrap() = None;
            st.req = Some(Arc::new(Req { src, layers: layers.to_vec(), content, view, at: Instant::now(), probe }));
            st.settled = settled;
            st.dirty = true;
        }
        drop(st);
        self.sh.cv.notify_all();
    }

    /// The key a full-resolution result of this stack carries right now, counting how far its
    /// slow layers have got.
    pub fn result_key(&self, src: &Arc<Source>, layers: &[Layer]) -> u64 {
        let req = Req { src: src.clone(), layers: layers.to_vec(), content: 0, view: None, at: Instant::now(), probe: None };
        *chain(&req, &self.sh.slow.lock().unwrap()).last().unwrap()
    }

    /// What a request for this source and these layers would be identified by.
    pub fn content_of(src: &Source, layers: &[Layer]) -> u64 {
        content_key(src, layers)
    }

    /// Forget the current request and abandon its work (nothing to compute for this image).
    pub fn clear(&self) {
        let mut st = self.sh.m.lock().unwrap();
        self.sh.generation.fetch_add(1, Ordering::Relaxed);
        st.req = None;
        st.dirty = false;
        drop(st);
        *self.sh.out.lock().unwrap() = None;
    }

    /// Abandon the full-resolution work in progress. The preview stays on screen; changing any
    /// setting starts again.
    pub fn stop_current(&self) {
        self.sh.generation.fetch_add(1, Ordering::Relaxed);
        self.sh.cv.notify_all();
    }

    /// Fraction done of a full-resolution filter that reports progress, while one runs.
    pub fn progress(&self) -> Option<f32> {
        let of = self.sh.stack_of.load(Ordering::Relaxed).max(1) as f32;
        let at = self.sh.stack_at.load(Ordering::Relaxed) as f32;
        let timing = *self.sh.timing.lock().unwrap();
        let this = guessed(self.sh.progress.load(Ordering::Relaxed) as f32 / 1000.0, timing.map(|(t, e)| (t.elapsed().as_secs_f64(), e)));
        self.sh.busy_full.load(Ordering::Relaxed).then(|| ((at + this) / of).min(1.0))
    }

    /// The newest result since the last call, if any.
    pub fn poll(&self) -> Option<Published> {
        self.sh.out.lock().unwrap().take()
    }

    /// Bytes of results held in the cache.
    pub fn cache_bytes(&self) -> usize {
        self.sh.cache.lock().unwrap().bytes
    }

    /// Forget every result held, so the next ones are worked out again (for timing them).
    pub fn forget_results(&self) {
        let mut c = self.sh.cache.lock().unwrap();
        c.map.clear();
        c.bytes = 0;
    }

    pub fn cache_entries(&self) -> usize {
        self.sh.cache.lock().unwrap().map.len()
    }

    /// The radial FFT of the input of `layer`, for its plot. Returns the latest one straight away
    /// and, if the input has changed, works out the new one in the background.
    pub fn profile_for(&self, src: &Arc<Source>, layers: &[Layer], layer: u64) -> Option<Arc<Profile>> {
        let req = Req { src: src.clone(), layers: layers.to_vec(), content: 0, view: None, at: Instant::now(), probe: None };
        let keys = chain(&req, &self.sh.slow.lock().unwrap());
        let Some(i) = layers.iter().filter(|l| l.on).position(|l| l.id == layer) else { return self.sh.profile.lock().unwrap().clone() };
        let key = keys[i];
        let have = self.sh.profile.lock().unwrap().clone();
        if have.as_ref().is_none_or(|p| p.key != key) {
            let input = if i == 0 { Some(src.plane.clone()) } else { self.sh.cache.lock().unwrap().get(key) };
            if let Some(plane) = input {
                if !self.sh.profile_busy.swap(true, Ordering::AcqRel) {
                    let sh = self.sh.clone();
                    self.sh.pool.spawn(move || {
                        let (freq, power) = super::spectral::radial_power(&plane.data, plane.w, plane.h);
                        *sh.profile.lock().unwrap() = Some(Arc::new(Profile { key, freq, power }));
                        sh.profile_busy.store(false, Ordering::Release);
                        (sh.wake)();
                    });
                }
            }
        }
        have
    }

    /// A layer's input and, if it has been worked out at full resolution, its output. `None` if
    /// the layer is switched off or its input isn't available yet.
    pub fn layer_planes(&self, src: &Arc<Source>, layers: &[Layer], layer: u64) -> Option<(Plane, Option<Plane>)> {
        let req = Req { src: src.clone(), layers: layers.to_vec(), content: 0, view: None, at: Instant::now(), probe: None };
        let keys = chain(&req, &self.sh.slow.lock().unwrap());
        let i = layers.iter().filter(|l| l.on).position(|l| l.id == layer)?;
        let mut cache = self.sh.cache.lock().unwrap();
        let input = if i == 0 { src.plane.clone() } else { cache.get(keys[i])? };
        let output = cache.get(keys[i + 1]);
        Some((input, output))
    }

    /// The radial FFT most recently worked out.
    pub fn last_profile(&self) -> Option<Arc<Profile>> {
        self.sh.profile.lock().unwrap().clone()
    }

    /// Start a slow layer of the current stack, in the background.
    pub fn run_slow(&self, layer: u64) {
        let mut st = self.sh.m.lock().unwrap();
        st.start_slow.push(layer);
        st.dirty = true;
        drop(st);
        self.sh.cv.notify_all();
    }

    /// Stop a slow layer. Its latest result stays in use.
    pub fn stop_slow(&self, layer: u64) {
        if let Some(j) = self.sh.slow.lock().unwrap().get(&layer) {
            j.stop.store(true, Ordering::Relaxed);
        }
    }

    /// Stop the slow layers running on any frame of this file and channel. Their latest results
    /// stay in use if the layers come back.
    pub fn stop_slow_of(&self, file: (u64, usize)) {
        for j in self.sh.slow.lock().unwrap().values() {
            if (j.source.0, j.source.1) == file {
                j.stop.store(true, Ordering::Relaxed);
            }
        }
    }

    /// What a slow layer found, how far it has got (0 to 1) and any error.
    /// What a slow layer's run is doing, how far it has got (0 to 1) and how long it has run: for
    /// its row while it runs.
    pub fn slow_stage(&self, layer: u64) -> Option<(Option<String>, f32, std::time::Duration)> {
        let slow = self.sh.slow.lock().unwrap();
        let j = slow.get(&layer).filter(|j| j.running)?;
        let stage = j.stage.lock().unwrap().clone();
        Some((stage, j.progress.load(Ordering::Relaxed) as f32 / 1000.0, j.started.elapsed()))
    }

    pub fn slow_detail(&self, layer: u64) -> Option<(SlowReport, f32, Option<String>)> {
        let slow = self.sh.slow.lock().unwrap();
        let j = slow.get(&layer)?;
        let r = j.report.lock().unwrap().clone();
        Some((r, j.progress.load(Ordering::Relaxed) as f32 / 1000.0, j.error.clone()))
    }

    /// A slow layer (Patch-PCA, Noise2Void) is working on any image.
    pub fn slow_running(&self) -> bool {
        self.sh.slow.lock().unwrap().values().any(|j| j.running)
    }

    pub fn slow_status(&self, layer: u64) -> Option<SlowStatus> {
        let req = self.sh.m.lock().unwrap().req.clone();
        let slow = self.sh.slow.lock().unwrap();
        let j = slow.get(&layer)?;
        let current = req.as_ref().is_some_and(|r| slow_matches(r, layer, j, &slow));
        Some(SlowStatus { running: j.running, iterations: j.iterations, current, complete: j.latest.is_some() && j.complete })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.sh.generation.fetch_add(1, Ordering::Relaxed);
        for j in self.sh.slow.lock().unwrap().values() {
            j.stop.store(true, Ordering::Relaxed);
        }
        self.sh.m.lock().unwrap().quit = true;
        self.sh.cv.notify_all();
    }
}

/// Keys after each enabled layer (the source first), identifying exactly which result of each
/// slow layer they include.
fn chain(req: &Req, slow: &HashMap<u64, SlowJob>) -> Vec<u64> {
    chain_state(req, slow).0
}

/// Whether a slow layer in the stack has no result for these settings, and so passes its input.
fn passes_input(req: &Req, slow: &HashMap<u64, SlowJob>) -> bool {
    chain_state(req, slow).2
}

/// The slow layer's result that applies to this input and these settings.
fn applicable<'a>(slow: &'a HashMap<u64, SlowJob>, l: &Layer, source: (u64, usize, usize), input: u64, settings: u64) -> Option<&'a SlowJob> {
    slow.get(&l.id).filter(|j| j.source == source && j.input == input && j.settings == settings && j.latest.is_some())
}

/// The keys, whether they include a quick result, which must not count as final, and whether a
/// slow layer has no result at all (it passes its input through).
fn chain_state(req: &Req, slow: &HashMap<u64, SlowJob>) -> (Vec<u64>, bool, bool) {
    let mut keys = vec![source_key(&req.src)];
    let mut k = keys[0];
    let mut interim = false;
    let mut passes = false;
    for l in req.layers.iter().filter(|l| l.on) {
        let s = settings_hash(l);
        k = if l.filter.slow() {
            let job = applicable(slow, l, req.src.id, k, s);
            interim |= job.is_some_and(|j| !j.complete);
            passes |= job.is_none();
            hash2(k, (s, l.id, job.map_or(0, |j| j.revision)))
        } else {
            hash2(k, s)
        };
        keys.push(k);
    }
    (keys, interim, passes)
}

fn slow_matches(req: &Req, layer: u64, j: &SlowJob, slow: &HashMap<u64, SlowJob>) -> bool {
    if j.source != req.src.id {
        return false;
    }
    let keys = chain(req, slow);
    let active: Vec<&Layer> = req.layers.iter().filter(|l| l.on).collect();
    active.iter().position(|l| l.id == layer).is_some_and(|i| keys[i] == j.input && settings_hash(active[i]) == j.settings)
}

fn level_key(k: u64, level: Level) -> u64 {
    if level == Level::Full { k } else { hash2(k, level) }
}

/// The source or a result, brought to a preview level.
fn derive(p: &Plane, level: Level) -> Plane {
    match level {
        Level::Full => p.clone(),
        Level::Reduced(k) => {
            let (d, w, h) = dsp::box_down(&p.data, p.w, p.h, k as usize);
            Plane::new(w, h, d)
        }
        Level::Crop { x0, y0, w, h } => Plane::new(w as usize, h as usize, dsp::crop(&p.data, p.w, x0 as usize, y0 as usize, w as usize, h as usize)),
    }
}

/// Other channels of the file, read once and cached, at the level being computed.
struct FileChannels {
    sh: Arc<Shared>,
    src: Arc<Source>,
    level: Level,
}

impl Channels for FileChannels {
    fn get(&self, ch: usize) -> Result<Plane, String> {
        let (key, _, frame) = self.src.id;
        let full_key = hash2(root_key((key, ch, frame)), "channel");
        let at_level = level_key(full_key, self.level);
        if let Some(p) = self.sh.cache.lock().unwrap().get(at_level) {
            return Ok(p);
        }
        let cached = self.sh.cache.lock().unwrap().get(full_key);
        let full = match cached {
            Some(p) => p,
            None => {
                let im = crate::reader::open(&self.src.path, ch)?;
                let data = im.frames_range(crate::reader::channel_frame(im.frames, frame)?, 1)?;
                let p = Plane::new(im.w, im.h, data);
                self.sh.cache.lock().unwrap().put(full_key, p.clone());
                p
            }
        };
        if (full.w, full.h) != (self.src.plane.w, self.src.plane.h) || self.level == Level::Full {
            return Ok(full); // a size mismatch is reported by the filter
        }
        let p = derive(&full, self.level);
        self.sh.cache.lock().unwrap().put(at_level, p.clone());
        Ok(p)
    }
}

struct Evaluated {
    plane: Plane,
    errors: Vec<(u64, String)>,
}

fn layer_errors(sh: &Shared, active: &[&Layer], keys: &[u64]) -> Vec<(u64, String)> {
    let errs = sh.errs.lock().unwrap();
    active.iter().enumerate().filter_map(|(j, l)| errs.get(&keys[j + 1]).map(|m| (l.id, m.clone()))).collect()
}

fn layer_notes(sh: &Shared, req: &Req, keys: &[u64]) -> Vec<(u64, String)> {
    let notes = sh.notes.lock().unwrap();
    req.layers.iter().filter(|l| l.on).enumerate().filter_map(|(j, l)| notes.get(&keys[j + 1]).map(|m| (l.id, m.clone()))).collect()
}

/// Run the first `upto` enabled layers at this level, starting from the highest result that
/// is already available.
fn eval(sh: &Arc<Shared>, req: &Arc<Req>, keys: &[u64], level: Level, upto: usize, stop: &Stop) -> Result<Evaluated, Cancelled> {
    let active: Vec<&Layer> = req.layers.iter().filter(|l| l.on).take(upto).collect();
    let mut start = None;
    for j in (0..=active.len()).rev() {
        let at = level_key(keys[j], level);
        let (hit, from_full) = {
            let mut c = sh.cache.lock().unwrap();
            match c.get(at) {
                Some(p) => (Some(p), false),
                None if level != Level::Full => (c.get(keys[j]), true),
                None => (None, false),
            }
        };
        if let Some(p) = hit {
            let p = if from_full {
                let d = derive(&p, level);
                sh.cache.lock().unwrap().put(at, d.clone());
                d
            } else {
                p
            };
            start = Some((j, p));
            break;
        }
    }
    let (first, mut cur) = match start {
        Some(s) => s,
        None => {
            let p = derive(&req.src.plane, level);
            sh.cache.lock().unwrap().put(level_key(keys[0], level), p.clone());
            (0, p)
        }
    };
    stop.check()?;
    let step = match level {
        Level::Reduced(k) => k as f64,
        _ => 1.0,
    };
    let chans = FileChannels { sh: sh.clone(), src: req.src.clone(), level };
    // The image each layer works on: crop, bin and rotate change it for the layers after them.
    let infos = super::infos(&req.layers, &req.src.info);
    // The filters this pass runs, for the bar over the whole stack.
    let running = active.iter().skip(first).filter(|l| !l.filter.slow()).count() as u32;
    let mut ran = 0u32;
    // The image at each level made in this pass, for a layer that also reads one further down
    // (`Filter::second_input`); one below where the pass started is worked out when asked for.
    let mut levels: Vec<Option<Plane>> = vec![None; active.len() + 1];
    levels[first] = Some(cur.clone());
    for (j, l) in active.iter().enumerate().skip(first) {
        stop.check()?;
        let out_key = keys[j + 1];
        if l.filter.slow() {
            // The latest result of a slow layer, if it is for this input; otherwise its input.
            let settings = settings_hash(l);
            let (latest, revision) = {
                let slow = sh.slow.lock().unwrap();
                let job = applicable(&slow, l, req.src.id, keys[j], settings);
                (job.and_then(|s| s.latest.clone()), job.map_or(0, |s| s.revision))
            };
            // A newer result arrived after the keys were worked out. Storing it under them
            // could present a quick result as a final one; its arrival triggers a new run.
            if hash2(keys[j], (settings, l.id, revision)) != out_key {
                return Err(Cancelled);
            }
            if let Some(p) = latest {
                cur = derive(&p, level);
            }
            sh.cache.lock().unwrap().put(level_key(out_key, level), cur.clone());
            levels[j + 1] = Some(cur.clone());
            continue;
        }
        sh.progress.store(0, Ordering::Relaxed);
        if level == Level::Full {
            sh.stack_at.store(ran, Ordering::Relaxed);
            sh.stack_of.store(running.max(1), Ordering::Relaxed);
        }
        ran += 1;
        let note = Mutex::new(None);
        let second = match l.filter.second_input(&l.params) {
            Some(k) if k < j => Some(match levels[k].clone() {
                Some(p) => p,
                None => {
                    let p = eval(sh, req, keys, level, k, stop)?.plane;
                    levels[k] = Some(p.clone());
                    p
                }
            }),
            _ => None,
        };
        let cx = Cx { info: &infos[j], step, stop, channels: &chans, progress: &sh.progress, note: &note, slow: None, second: second.as_ref() };
        let megapixels = (cur.w * cur.h) as f64 / 1e6;
        let started = Instant::now();
        if level == Level::Full {
            let expected = sh.rates.lock().unwrap().get(l.filter.id()).map(|r| r * megapixels);
            *sh.timing.lock().unwrap() = Some((started, expected));
        }
        let result = super::guarded(|| l.filter.apply_plane(&cur, &l.params, &cx)).and_then(|p| super::sized(p, &infos[j + 1], level == Level::Full && l.filter.output_info(&l.params, &infos[j]).is_some()));
        if level == Level::Full {
            *sh.timing.lock().unwrap() = None;
            if result.is_ok() && megapixels > 0.0 {
                let rate = started.elapsed().as_secs_f64() / megapixels;
                let mut rates = sh.rates.lock().unwrap();
                let r = rates.entry(l.filter.id()).or_insert(rate);
                *r = 0.5 * *r + 0.5 * rate;
            }
        }
        match result {
            Ok(p) => {
                cur = p;
                sh.errs.lock().unwrap().remove(&out_key);
                if let Some(n) = note.into_inner().unwrap() {
                    sh.notes.lock().unwrap().insert(out_key, n);
                }
            }
            Err(FilterError::Cancelled) => return Err(Cancelled),
            Err(FilterError::Msg(m)) => {
                sh.errs.lock().unwrap().insert(out_key, m);
            }
        }
        stop.check()?;
        sh.cache.lock().unwrap().put(level_key(out_key, level), cur.clone());
        levels[j + 1] = Some(cur.clone());
    }
    let errors = layer_errors(sh, &active, keys);
    Ok(Evaluated { plane: cur, errors })
}

/// How far a filter has got: what it reports, or for one that reports nothing, its time so far
/// against what its last runs at this size took (`timing`: seconds so far and expected), short
/// of the end until it is done.
fn guessed(reported: f32, timing: Option<(f64, Option<f64>)>) -> f32 {
    match timing {
        Some((so_far, Some(expected))) if reported <= 0.0 && expected > 0.0 => (so_far / expected).min(0.95) as f32,
        _ => reported,
    }
}

/// What to compute first so that something appears at once; `None` if the full result is
/// about as quick. The second value is the margin around a region.
fn preview_level(sh: &Shared, req: &Req, keys: &[u64]) -> (Option<Level>, usize) {
    let (w, h) = (req.src.plane.w, req.src.plane.h);
    if w * h <= PREVIEW_ABOVE {
        return (None, 0);
    }
    // A layer that needs the full image can only be previewed once its result exists.
    let waiting = req.layers.iter().filter(|l| l.on).enumerate().any(|(j, l)| l.filter.full_only(&l.params) && !sh.cache.lock().unwrap().map.contains_key(&keys[j + 1]));
    if waiting {
        return (None, 0);
    }
    let mut margin = Some(0usize);
    for l in req.layers.iter().filter(|l| l.on) {
        // Past a crop, bin or rotate, a region of the image is no longer the same region.
        if l.filter.output_info(&l.params, &req.src.info).is_some() {
            margin = None;
        }
        margin = match (margin, l.filter.reach(&l.params, &req.src.info)) {
            (Some(m), Some(r)) => Some(m + r),
            _ => None,
        };
    }
    if let (Some(v), Some(m)) = (req.view, margin) {
        let x0 = v.x0.max(0.0).floor() as usize;
        let y0 = v.y0.max(0.0).floor() as usize;
        let x1 = (v.x1.ceil().max(0.0) as usize).min(w);
        let y1 = (v.y1.ceil().max(0.0) as usize).min(h);
        if x1 > x0 && y1 > y0 && m <= 256 && ((x1 - x0) * (y1 - y0)) as f64 <= REGION_MAX {
            // Snap to a grid, so small pans can reuse results.
            let gx0 = x0.saturating_sub(m) & !15;
            let gy0 = y0.saturating_sub(m) & !15;
            let gx1 = ((x1 + m + 15) & !15).min(w);
            let gy1 = ((y1 + m + 15) & !15).min(h);
            return (Some(Level::Crop { x0: gx0 as u32, y0: gy0 as u32, w: (gx1 - gx0) as u32, h: (gy1 - gy0) as u32 }), m);
        }
    }
    let k = ((w * h) as f64 / PREVIEW_PIXELS).sqrt().ceil().max(2.0) as u32;
    (Some(Level::Reduced(k)), 0)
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

/// One version of the image for a comparison, with its statistics.
fn compare_side(sh: &Shared, key: u64, plane: Plane, info: ImageInfo, full: bool) -> CompareSide {
    let k = side_stats(sh, &plane, full);
    let info = own_size(info, &plane, full);
    CompareSide { key, plane, info, sorted: k.sorted.clone(), hist: k.hist.clone(), hist_range: k.hist_range, small: k.small.clone() }
}

/// `info` with the size of a full-size `plane`, if a layer that should have changed the size
/// failed and passed its input on. A preview's size depends on rounding.
fn own_size(info: ImageInfo, plane: &Plane, full: bool) -> ImageInfo {
    if full && (plane.w, plane.h) != (info.w, info.h) { ImageInfo { w: plane.w, h: plane.h, ..info } } else { info }
}

/// The image at the two points asked for, at this level. `trim` cuts a region's margin off:
/// x, y, width and height within the level's plane.
fn compared(sh: &Arc<Shared>, req: &Arc<Req>, keys: &[u64], level: Level, trim: Option<[usize; 4]>, stop: &Stop) -> Result<Option<Compared>, Cancelled> {
    let Some(probe) = req.probe else { return Ok(None) };
    let n = keys.len() - 1;
    let (b, a) = (probe.before.min(n), probe.after.min(n));
    let cut = |p: Plane| match trim {
        Some([x, y, w, h]) => Plane::new(w, h, dsp::crop(&p.data, p.w, x, y, w, h)),
        None => p,
    };
    let before = cut(eval(sh, req, keys, level, b, stop)?.plane);
    let after = cut(eval(sh, req, keys, level, a, stop)?.plane);
    stop.check()?;
    let full = level == Level::Full;
    let all = super::infos(&req.layers, &req.src.info);
    let (bi, ai) = (all[b.min(all.len() - 1)].clone(), all[a.min(all.len() - 1)].clone());
    // Only between two images of one size and pixel size: across a crop, bin or rotate the same
    // pixel is not the same place.
    let same = (bi.w, bi.h, bi.scale) == (ai.w, ai.h, ai.scale) && (before.w, before.h) == (after.w, after.h);
    let residual = same.then(|| {
        let diff: Vec<f32> = before.data.par_iter().zip(after.data.par_iter()).map(|(x, y)| x - y).collect();
        compare_side(sh, hash2(keys[b], (keys[a], "residual")), Plane::new(before.w, before.h, diff), ai.clone(), full)
    });
    Ok(Some(Compared { probe, residual, before: compare_side(sh, keys[b], before, bi, full), after: compare_side(sh, keys[a], after, ai, full) }))
}

#[allow(clippy::too_many_arguments)]
/// `work`: how long it took to work out; `None` for a result taken from the cache.
fn publish(sh: &Shared, req: &Req, key: u64, (full, work): (bool, Option<Duration>), plane: Plane, rect: [usize; 4], step: usize, errors: Vec<(u64, String)>, gen_id: u64, compare: Option<Compared>) {
    let k = side_stats(sh, &plane, full);
    // The result's own size and pixel size, and the whole of it in its own pixels. A region
    // (never past a size change) is in the source's pixels, which are then the result's.
    let whole = rect == [0, 0, req.src.plane.w, req.src.plane.h];
    let info = if errors.iter().any(|e| e.1 == CRASHED) {
        req.src.info.clone()
    } else {
        // A whole result as it came, if a layer that should have changed the size failed.
        own_size(super::infos(&req.layers, &req.src.info).pop().unwrap_or_else(|| req.src.info.clone()), &plane, whole && step == 1)
    };
    let rect = if whole { [0, 0, info.w, info.h] } else { rect };
    let (sorted, hist, hist_range, small) = (k.sorted.clone(), k.hist.clone(), k.hist_range, k.small.clone());
    if sh.generation.load(Ordering::Relaxed) != gen_id {
        return;
    }
    // A result no layer changed is a frame of the file's series: copied here, off the window's
    // thread, as the window keeps it as an image of its own.
    let plane = plane.owned();
    let ms = req.at.elapsed().as_secs_f64() * 1e3;
    let (keys, passed_through) = {
        let slow = sh.slow.lock().unwrap();
        (chain(req, &slow), passes_input(req, &slow))
    };
    let notes = layer_notes(sh, req, &keys);
    // Checked again where it is written: new settings clear `out` after changing the generation.
    let mut out = sh.out.lock().unwrap();
    if sh.generation.load(Ordering::Relaxed) != gen_id {
        return;
    }
    let (cached, work_ms) = (work.is_none(), work.map_or(0.0, |d| d.as_secs_f64() * 1e3));
    *out = Some(Published { source: req.src.id, version: req.src.version, key, content: req.content, full, plane, info, rect, step, sorted, hist, hist_range, small, ms, at: Instant::now(), cached, work_ms, passed_through, errors, notes, compare });
    drop(out);
    (sh.wake)();
}

/// Stop slow jobs on this image whose input or settings no longer match.
fn sync_slow(sh: &Shared, req: &Req) {
    let mut slow = sh.slow.lock().unwrap();
    for (id, j) in slow.iter() {
        if j.running && j.source == req.src.id && !slow_matches(req, *id, j, &slow) {
            j.stop.store(true, Ordering::Relaxed);
        }
    }
    slow.retain(|id, j| j.running || j.source != req.src.id || req.layers.iter().any(|l| l.id == *id));
    // Finished results for other images, the most recent few: going back to one shows it at once.
    // Each holds a full-resolution plane (64 MB at 4k) outside the cache's budget, and with Keep
    // filters every image's layer has a new id, so without this they built up all session.
    let mut images: Vec<(Instant, _)> = Vec::new();
    for j in slow.values().filter(|j| !j.running && j.source != req.src.id) {
        match images.iter_mut().find(|(_, s)| *s == j.source) {
            Some((t, _)) => *t = (*t).max(j.started),
            None => images.push((j.started, j.source)),
        }
    }
    if images.len() > OTHER_IMAGES_KEPT {
        images.sort_unstable_by_key(|(t, _)| *t);
        let dropped: Vec<_> = images[..images.len() - OTHER_IMAGES_KEPT].iter().map(|(_, s)| *s).collect();
        slow.retain(|_, j| j.running || !dropped.contains(&j.source));
    }
}

/// Finished slow-layer results kept for images other than the one shown.
const OTHER_IMAGES_KEPT: usize = 4;

/// Start a slow layer: compute its input at full resolution, then iterate on its own thread.
fn start_slow(sh: &Arc<Shared>, req: &Arc<Req>, id: u64, stop: &Stop) -> Result<(), Cancelled> {
    let keys = chain(req, &sh.slow.lock().unwrap());
    let active: Vec<&Layer> = req.layers.iter().filter(|l| l.on).collect();
    let Some(i) = active.iter().position(|l| l.id == id && l.filter.slow()) else { return Ok(()) };
    let input = eval(sh, req, &keys, Level::Full, i, stop)?.plane;
    // A level further down that the layer also reads, such as the image Patch-PCA cuts its
    // patches from. A change to it changes this layer's input key too, so the job follows it.
    let second = match active[i].filter.second_input(&active[i].params) {
        Some(j) if j < i => Some(eval(sh, req, &keys, Level::Full, j, stop)?.plane),
        _ => None,
    };
    let layer = active[i].clone();
    let info = super::infos(&req.layers, &req.src.info).swap_remove(i);
    let flag = Arc::new(AtomicBool::new(false));
    {
        let mut slow = sh.slow.lock().unwrap();
        if let Some(old) = slow.get(&id) {
            old.stop.store(true, Ordering::Relaxed);
        }
        // Keep the last plots on show until the new run has its own.
        let report = slow.get(&id).map_or_else(Default::default, |o| o.report.lock().unwrap().clone());
        slow.insert(id, SlowJob {
            source: req.src.id,
            input: keys[i],
            settings: settings_hash(&layer),
            stop: flag.clone(),
            running: true,
            iterations: 0,
            latest: None,
            complete: false,
            revision: 0,
            report: Arc::new(Mutex::new(report)),
            progress: Arc::new(AtomicU32::new(0)),
            stage: Arc::new(Mutex::new(None)),
            error: None,
            started: Instant::now(),
        });
    }
    let (report, progress, stage) = {
        let slow = sh.slow.lock().unwrap();
        let j = &slow[&id];
        (j.report.clone(), j.progress.clone(), j.stage.clone())
    };
    let (sh2, req2) = (sh.clone(), req.clone());
    std::thread::Builder::new()
        .name("slow layer".into())
        .spawn(move || {
            crate::background_priority(1);
            let st = Stop::flag(flag.clone());
            let chans = FileChannels { sh: sh2.clone(), src: req2.src.clone(), level: Level::Full };
            let cx = Cx { info: &info, step: 1.0, stop: &st, channels: &chans, progress: &progress, note: &stage, slow: Some(&report), second: second.as_ref() };
            let (w, h) = (input.w, input.h);
            // A result of the wrong size is the layer's own error (taken in, it would panic with
            // the results' lock held, and the window's next look at them would end the program).
            let wrong = std::sync::atomic::AtomicUsize::new(usize::MAX);
            let mut emit = |d: Vec<f32>, quality: Quality| {
                if d.len() != w * h {
                    wrong.store(d.len(), Ordering::Relaxed);
                    return;
                }
                if let Some(j) = sh2.slow.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                    j.latest = Some(Plane::new(w, h, d));
                    j.iterations += 1;
                    j.complete = quality == Quality::Complete;
                    j.revision = NEXT_REVISION.fetch_add(1, Ordering::Relaxed);
                }
                sh2.m.lock().unwrap().dirty = true;
                sh2.cv.notify_all();
            };
            let res = super::guarded(|| sh2.pool.install(|| layer.filter.iterate_marked(&input, &layer.params, &cx, &mut emit)));
            let res = match wrong.load(Ordering::Relaxed) {
                usize::MAX => res,
                n => Err(FilterError::Msg(format!("it gave {n} values for a {w} x {h} image"))),
            };
            if let Some(j) = sh2.slow.lock().unwrap().get_mut(&id).filter(|j| Arc::ptr_eq(&j.stop, &flag)) {
                j.running = false;
                if let Err(FilterError::Msg(m)) = res {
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

fn run(sh: &Arc<Shared>, req: &Arc<Req>, gen_id: u64, starts: Vec<u64>) -> Result<(), Cancelled> {
    let stop = Stop::generation(sh.generation.clone(), gen_id);
    sync_slow(sh, req);
    for (n, id) in starts.iter().enumerate() {
        if start_slow(sh, req, *id, &stop).is_err() {
            // Overtaken by a newer request: start it from that one.
            sh.m.lock().unwrap().start_slow.extend_from_slice(&starts[n..]);
            sh.m.lock().unwrap().dirty = true;
            return Err(Cancelled);
        }
    }
    let (keys, interim, _) = chain_state(req, &sh.slow.lock().unwrap());
    let top = *keys.last().unwrap();
    let n = keys.len() - 1;
    let (w, h) = (req.src.plane.w, req.src.plane.h);
    // Already computed: show it at once.
    let hit = sh.cache.lock().unwrap().get(top);
    if let Some(p) = hit {
        let active: Vec<&Layer> = req.layers.iter().filter(|l| l.on).collect();
        let errors = layer_errors(sh, &active, &keys);
        let both = compared(sh, req, &keys, Level::Full, None, &stop)?;
        publish(sh, req, top, (!interim, None), p, [0, 0, w, h], 1, errors, gen_id, both);
        return Ok(());
    }
    let (level, margin) = preview_level(sh, req, &keys);
    if let Some(level) = level {
        let t = Instant::now();
        let out = eval(sh, req, &keys, level, n, &stop)?;
        let work = Some(t.elapsed());
        match level {
            Level::Reduced(k) => {
                let both = compared(sh, req, &keys, level, None, &stop)?;
                publish(sh, req, top, (false, work), out.plane, [0, 0, w, h], k as usize, out.errors, gen_id, both);
            }
            Level::Crop { x0, y0, w: cw, h: ch } => {
                // Trim the margin, whose pixels did not see their full neighbourhood.
                let (x0, y0, cw, ch) = (x0 as usize, y0 as usize, cw as usize, ch as usize);
                let tx0 = if x0 == 0 { 0 } else { margin };
                let ty0 = if y0 == 0 { 0 } else { margin };
                let tx1 = if x0 + cw == w { cw } else { cw.saturating_sub(margin) };
                let ty1 = if y0 + ch == h { ch } else { ch.saturating_sub(margin) };
                if tx1 > tx0 && ty1 > ty0 {
                    let d = dsp::crop(&out.plane.data, cw, tx0, ty0, tx1 - tx0, ty1 - ty0);
                    let p = Plane::new(tx1 - tx0, ty1 - ty0, d);
                    let both = compared(sh, req, &keys, level, Some([tx0, ty0, tx1 - tx0, ty1 - ty0]), &stop)?;
                    publish(sh, req, top, (false, work), p, [x0 + tx0, y0 + ty0, x0 + tx1, y0 + ty1], 1, out.errors, gen_id, both);
                }
            }
            Level::Full => {}
        }
        // Wait for the settings to stop changing before the full-resolution work.
        let t = Instant::now();
        let mut st = sh.m.lock().unwrap();
        while !st.settled && !st.quit && t.elapsed() < SETTLE && !stop.stale() {
            let left = SETTLE.saturating_sub(t.elapsed());
            st = sh.cv.wait_timeout(st, left).unwrap().0;
        }
        drop(st);
        stop.check()?;
    }
    sh.progress.store(0, Ordering::Relaxed);
    sh.busy_full.store(true, Ordering::Relaxed);
    let t = Instant::now();
    let out = eval(sh, req, &keys, Level::Full, n, &stop);
    let work = Some(t.elapsed());
    sh.busy_full.store(false, Ordering::Relaxed);
    let out = out?;
    let both = compared(sh, req, &keys, Level::Full, None, &stop)?;
    // A quick result from a slow layer goes out as a preview, however much of the image it covers.
    publish(sh, req, top, (!interim, work), out.plane, [0, 0, w, h], 1, out.errors, gen_id, both);
    Ok(())
}

const CRASHED: &str = "Filters crashed";

/// After a crash outside any one layer: show the image without its layers, and say so, so that
/// the view doesn't stay on "working".
fn show_after_crash(sh: &Arc<Shared>, req: &Arc<Req>, gen_id: u64) {
    sh.busy_full.store(false, Ordering::Relaxed);
    let (w, h) = (req.src.plane.w, req.src.plane.h);
    let keys = chain(req, &sh.slow.lock().unwrap());
    let errors = req.layers.iter().find(|l| l.on).map(|l| (l.id, CRASHED.to_string())).into_iter().collect();
    publish(sh, req, *keys.last().unwrap(), (true, Some(Duration::ZERO)), req.src.plane.clone(), [0, 0, w, h], 1, errors, gen_id, None);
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
                    break (st.req.clone(), sh.generation.load(Ordering::Relaxed), std::mem::take(&mut st.start_slow));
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
mod progress_tests {
    use super::guessed;

    #[test]
    fn a_filter_that_reports_nothing_moves_on_from_its_last_time() {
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