//! Processes a whole video through a layer stack in the background, so that scrolling and
//! playback run through finished frames.
//!
//! One frame is worked on at a time: the unfinished frame nearest the current position, counting
//! frames ahead as twice as near as frames behind, since people mostly watch forwards. Jumping to
//! an unfinished frame abandons the frame in progress and does that one next. Memory is limited:
//! if the whole video doesn't fit, only the frames around the current position are kept.

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use super::engine::display_stats;
use super::{Cancelled, Channels, ImageInfo, Layer, Plane, Stop};
use crate::graph::{self, Absent, Data, DataKind, FileId, FileSpec, Files, Graph, Image, Kept, Now, OutRef, OutputDef, Shape, Values, What};

/// Other channels of the file, read once.
pub type ChannelStore = Arc<Mutex<HashMap<usize, Arc<(usize, usize, usize, Vec<f32>)>>>>;

/// The video to process.
pub struct VideoSource {
    /// File key and channel.
    pub file: (u64, usize),
    pub info: ImageInfo,
    pub nframes: usize,
    /// All frames, one after another.
    pub data: Arc<Vec<f32>>,
    pub path: PathBuf,
}

/// Identifies a video and the enabled layers with their settings.
pub fn stack_key(file: (u64, usize), layers: &[Layer]) -> u64 {
    let mut s = DefaultHasher::new();
    file.hash(&mut s);
    for l in layers.iter().filter(|l| l.on) {
        l.hash_settings(&mut s);
    }
    s.finish()
}

/// A layer that could not run on a frame. The frame then holds that layer's input, so it must
/// not be treated as processed.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerFailure {
    /// The layer's name, as shown in the layer list.
    pub layer: String,
    pub message: String,
}

impl std::fmt::Display for LayerFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.layer, self.message)
    }
}

/// Contrast statistics, taken once per run so brightness doesn't jump between frames.
#[derive(Clone)]
pub struct FrameStats {
    pub sorted: Arc<Vec<f32>>,
    pub hist: Arc<Vec<u32>>,
    pub hist_range: (f32, f32),
}

/// How far a run has got.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VideoStatus {
    pub total: usize,
    pub done: usize,
    /// Everything that can be kept is finished.
    pub finished: bool,
    /// How many frames fit in memory, when that is fewer than the video has.
    pub limit: Option<usize>,
    pub bytes: usize,
    pub budget: usize,
    /// From the start of the run to finishing.
    pub ms: Option<f64>,
    pub error: Option<String>,
}

struct Run {
    key: u64,
    id: u64,
    src: Arc<VideoSource>,
    layers: Vec<Layer>,
    /// Run slow layers (patch-PCA) on every frame.
    run_slow: bool,
    /// Stopped by the user: finished frames stay, nothing new is processed.
    paused: bool,
    frames: Vec<Option<Arc<Vec<f32>>>>,
    /// Frames held in `frames` on which a layer failed. They are shown, but never saved.
    failed: HashSet<usize>,
    focus: usize,
    in_flight: Option<usize>,
    frame_stop: Arc<AtomicBool>,
    keep: (usize, usize),
    done: usize,
    channels: ChannelStore,
    extra: usize,
    stats: Option<FrameStats>,
    started: Instant,
    finished_ms: Option<f64>,
    error: Option<String>,
    last_wake: Instant,
}

impl Run {
    fn frame_bytes(&self) -> usize {
        (self.src.info.w * self.src.info.h * 4).max(1)
    }
    fn capacity(&self, budget: usize) -> usize {
        (budget.saturating_sub(self.extra) / self.frame_bytes()).clamp(1, self.frames.len().max(1))
    }
    /// Update which frames are kept and drop the others.
    fn refit(&mut self, budget: usize) {
        let cap = self.capacity(budget);
        self.keep = keep_range(self.focus, cap, self.frames.len());
        let (a, b) = self.keep;
        for (f, slot) in self.frames.iter_mut().enumerate() {
            if (f < a || f > b) && slot.take().is_some() {
                self.done -= 1;
                self.failed.remove(&f);
            }
        }
        if self.in_flight.is_some_and(|f| f < a || f > b) {
            self.frame_stop.store(true, Ordering::Relaxed);
        }
    }
    fn next(&self) -> Option<usize> {
        if self.paused {
            return None;
        }
        let (a, b) = self.keep;
        (a..=b).filter(|f| self.frames[*f].is_none() && self.in_flight != Some(*f)).min_by_key(|f| (score(*f, self.focus), *f))
    }
    fn all_done(&self) -> bool {
        let (a, b) = self.keep;
        self.frames[a..=b].iter().all(|f| f.is_some())
    }
}

/// Distance from the current frame; frames ahead count as twice as near.
fn score(f: usize, focus: usize) -> usize {
    if f >= focus { 2 * (f - focus) } else { 4 * (focus - f) - 1 }
}

/// The `cap` frames nearest `focus` by [`score`], as a first and last frame.
fn keep_range(focus: usize, cap: usize, n: usize) -> (usize, usize) {
    if n == 0 {
        return (0, 0);
    }
    let focus = focus.min(n - 1);
    let (mut a, mut b) = (focus, focus);
    while b - a + 1 < cap {
        let ahead = (b + 1 < n).then(|| score(b + 1, focus));
        let behind = (a > 0).then(|| score(a - 1, focus));
        match (ahead, behind) {
            (Some(p), Some(q)) if p <= q => b += 1,
            (Some(_), None) => b += 1,
            (_, Some(_)) => a -= 1,
            (None, None) => break,
        }
    }
    (a, b)
}

#[derive(Default)]
struct State {
    run: Option<Run>,
    next_id: u64,
    quit: bool,
}

struct Shared {
    m: Mutex<State>,
    cv: Condvar,
    pool: rayon::ThreadPool,
    budget: usize,
    wake: Box<dyn Fn() + Send + Sync>,
}

pub struct Video {
    sh: Arc<Shared>,
}

/// The default limit on stored frames: the smaller of 4 GB and a quarter of the RAM.
pub fn default_budget() -> usize {
    let quarter = crate::system_ram().map_or(1 << 30, |r| (r / 4) as usize);
    quarter.min(4 << 30)
}

impl Video {
    /// `threads`: most threads to use. `wake` is called when there is something new to show.
    pub fn new(threads: usize, budget: usize, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .thread_name(|i| format!("video{i}"))
            .start_handler(|_| crate::background_priority(2))
            .build()
            .expect("thread pool");
        let sh = Arc::new(Shared { m: Mutex::new(State::default()), cv: Condvar::new(), pool, budget, wake });
        let s2 = sh.clone();
        std::thread::Builder::new().name("video".into()).spawn(move || worker(s2)).unwrap();
        Video { sh }
    }

    /// Start processing, from frame `focus`. Replaces any earlier run.
    pub fn start(&self, src: Arc<VideoSource>, layers: &[Layer], focus: usize, key: u64, run_slow: bool) {
        let mut st = self.sh.m.lock().unwrap();
        if let Some(old) = &st.run {
            old.frame_stop.store(true, Ordering::Relaxed);
        }
        st.next_id += 1;
        let n = src.nframes;
        let now = Instant::now();
        let mut run = Run {
            key,
            id: st.next_id,
            src,
            layers: layers.to_vec(),
            run_slow,
            paused: false,
            frames: vec![None; n],
            failed: HashSet::new(),
            focus: focus.min(n.saturating_sub(1)),
            in_flight: None,
            frame_stop: Arc::new(AtomicBool::new(false)),
            keep: (0, 0),
            done: 0,
            channels: Arc::new(Mutex::new(HashMap::new())),
            extra: 0,
            stats: None,
            started: now,
            finished_ms: None,
            error: None,
            last_wake: now,
        };
        run.refit(self.sh.budget);
        let old = st.run.replace(run);
        drop(st);
        self.sh.cv.notify_all();
        free_later(old);
    }

    /// Stop and forget the current run.
    pub fn cancel(&self) {
        let old = self.sh.m.lock().unwrap().run.take();
        if let Some(old) = &old {
            old.frame_stop.store(true, Ordering::Relaxed);
        }
        free_later(old);
    }

    /// The frame being looked at. An unfinished one goes to the front of the queue.
    pub fn set_focus(&self, f: usize) {
        let mut st = self.sh.m.lock().unwrap();
        let Some(r) = &mut st.run else { return };
        let f = f.min(r.frames.len().saturating_sub(1));
        if r.focus == f {
            return;
        }
        r.focus = f;
        r.refit(self.sh.budget);
        if r.frames[f].is_none() && r.in_flight.is_some_and(|q| q != f) {
            r.frame_stop.store(true, Ordering::Relaxed);
        }
        drop(st);
        self.sh.cv.notify_all();
    }

    /// Stop or resume processing. Finished frames stay.
    pub fn set_paused(&self, paused: bool) {
        let mut st = self.sh.m.lock().unwrap();
        if let Some(r) = &mut st.run {
            r.paused = paused;
            if paused {
                r.frame_stop.store(true, Ordering::Relaxed);
            }
        }
        drop(st);
        self.sh.cv.notify_all();
    }

    pub fn is_paused(&self) -> bool {
        self.sh.m.lock().unwrap().run.as_ref().is_some_and(|r| r.paused)
    }

    /// A finished frame.
    pub fn frame(&self, f: usize) -> Option<Arc<Vec<f32>>> {
        self.sh.m.lock().unwrap().run.as_ref().and_then(|r| r.frames.get(f).cloned().flatten())
    }

    /// A finished frame on which every layer ran, so that it can be saved as processed.
    pub fn finished_frame(&self, f: usize) -> Option<Arc<Vec<f32>>> {
        let st = self.sh.m.lock().unwrap();
        let r = st.run.as_ref().filter(|r| !r.failed.contains(&f))?;
        r.frames.get(f).cloned().flatten()
    }

    pub fn is_ready(&self, f: usize) -> bool {
        self.sh.m.lock().unwrap().run.as_ref().is_some_and(|r| r.frames.get(f).is_some_and(|x| x.is_some()))
    }

    /// Hand over a frame already computed elsewhere for this same stack.
    pub fn offer(&self, key: u64, f: usize, data: Arc<Vec<f32>>, stats: FrameStats) {
        let mut st = self.sh.m.lock().unwrap();
        let Some(r) = st.run.as_mut().filter(|r| r.key == key) else { return };
        if f < r.keep.0 || f > r.keep.1 || r.frames[f].is_some() {
            return;
        }
        r.frames[f] = Some(data);
        r.done += 1;
        if r.stats.is_none() {
            r.stats = Some(stats);
        }
        if r.in_flight == Some(f) {
            r.frame_stop.store(true, Ordering::Relaxed);
        }
        if r.all_done() && r.finished_ms.is_none() {
            r.finished_ms = Some(r.started.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// The contrast statistics of this run.
    pub fn stats(&self) -> Option<FrameStats> {
        self.sh.m.lock().unwrap().run.as_ref().and_then(|r| r.stats.clone())
    }

    pub fn status(&self) -> Option<VideoStatus> {
        let st = self.sh.m.lock().unwrap();
        let r = st.run.as_ref()?;
        let cap = r.capacity(self.sh.budget);
        Some(VideoStatus {
            total: r.frames.len(),
            done: r.done,
            finished: r.all_done(),
            limit: (cap < r.frames.len()).then_some(cap),
            bytes: r.done * r.frame_bytes() + r.extra,
            budget: self.sh.budget,
            ms: r.finished_ms,
            error: r.error.clone(),
        })
    }

    /// Runs of finished frames, as first and last frame, for the bar under the frame slider.
    pub fn ready_runs(&self) -> Vec<(usize, usize)> {
        let st = self.sh.m.lock().unwrap();
        let Some(r) = st.run.as_ref() else { return vec![] };
        let mut out = Vec::new();
        let mut start = None;
        for (f, x) in r.frames.iter().enumerate() {
            match (x.is_some(), start) {
                (true, None) => start = Some(f),
                (false, Some(a)) => {
                    out.push((a, f - 1));
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(a) = start {
            out.push((a, r.frames.len() - 1));
        }
        out
    }
}

impl Drop for Video {
    fn drop(&mut self) {
        let mut st = self.sh.m.lock().unwrap();
        st.quit = true;
        if let Some(r) = &st.run {
            r.frame_stop.store(true, Ordering::Relaxed);
        }
        drop(st);
        self.sh.cv.notify_all();
    }
}

/// The file's other channels, read once per run.
struct FrameChannels {
    store: ChannelStore,
    path: PathBuf,
    frame: usize,
}

impl Channels for FrameChannels {
    fn get(&self, ch: usize) -> Result<Plane, String> {
        let mut g = self.store.lock().unwrap();
        let entry = match g.get(&ch) {
            Some(e) => e.clone(),
            None => {
                let im = crate::reader::open(&self.path, ch)?;
                let n = im.frames.min((crate::loader::MAX_SERIES_BYTES / (im.w * im.h * 4).max(1)).max(1));
                let e = Arc::new((im.w, im.h, n, im.frames_up_to(n)?));
                g.insert(ch, e.clone());
                e
            }
        };
        let (w, h, n, d) = (entry.0, entry.1, entry.2, &entry.3);
        let f = crate::reader::channel_frame(n, self.frame)?;
        Ok(Plane::new(w, h, d[f * w * h..(f + 1) * w * h].to_vec()))
    }
}

/// One frame through every enabled layer. A layer that fails passes its input on, and the first
/// failure is returned. Slow layers run only if `run_slow` is set.
pub fn process_frame(src: &VideoSource, layers: &[Layer], f: usize, store: &ChannelStore, stop: &Stop, run_slow: bool) -> Result<(Arc<Vec<f32>>, Option<LayerFailure>), Cancelled> {
    let (w, h) = (src.info.w, src.info.h);
    let input = Plane::frame_of(src.data.clone(), w, h, f);
    let chans = FrameChannels { store: store.clone(), path: src.path.clone(), frame: f };
    process_plane(input, &src.info, layers, &chans, stop, run_slow, false)
}

/// One image as a file with one channel, for a list of layers run as a line of boxes.
struct OneImage {
    plane: Plane,
    info: ImageInfo,
}

impl Files for OneImage {
    fn outputs(&self, _: &FileId) -> Vec<(OutputDef, Shape)> {
        vec![(OutputDef { key: "0".into(), name: "0".into(), kind: DataKind::Image }, Shape::Image { info: self.info.clone(), frames: 1, values: Values::counts() })]
    }
    fn image(&self, _: &FileId, _: &str, _: usize) -> Result<Plane, String> {
        Ok(self.plane.clone())
    }
}

/// One image through every enabled layer, as [`process_frame`]. With `stop_at_failure` the work
/// ends at the first layer that fails, since the result will not be used. The result is the size
/// [`super::infos`] gives after the last layer.
pub fn process_plane(input: Plane, info: &ImageInfo, layers: &[Layer], chans: &dyn Channels, stop: &Stop, run_slow: bool, stop_at_failure: bool) -> Result<(Arc<Vec<f32>>, Option<LayerFailure>), Cancelled> {
    // The list as a line of boxes: the image as a file's one channel, then a box for each layer.
    let (mut graph, file) = Graph::of_file(FileSpec::Fixed(FileId { key: 0, path: PathBuf::new(), version: 0 }));
    let end = graph.add_chain(OutRef::new(file, "0"), layers);
    let files: Arc<dyn Files> = Arc::new(OneImage { plane: input.clone(), info: info.clone() });
    let (result, failure) = process_output(&Arc::new(graph), &files, None, &end, 0, Some(chans), stop, run_slow, stop_at_failure)?;
    Ok(match result {
        Ok(image) => (image.data.to_arc(), failure),
        Err(absent) => {
            let message = if let Absent::Failed(m) = absent { m } else { "no result".into() };
            (input.data.to_arc(), failure.or(Some(LayerFailure { layer: "Filters".into(), message })))
        }
    })
}

/// One frame of one output of a graph, as [`process_plane`] and [`process_frame`] for a list:
/// worked out now, on this thread, at full size. A box that fails passes its main input on, and
/// the first failure is returned. Boxes that run on Run run only if `run_slow` is set, and with
/// `stop_at_failure` the work ends at the first box that fails. `chans` are the file's other
/// channels at this frame where the caller holds them; without them a box that reads them gets
/// them through `files`. Nothing is kept between calls.
#[allow(clippy::too_many_arguments)]
pub fn process_output(graph: &Arc<Graph>, files: &Arc<dyn Files>, following: Option<&FileId>, out: &OutRef, frame: usize, chans: Option<&dyn Channels>, stop: &Stop, run_slow: bool, stop_at_failure: bool) -> Result<(Result<Image, Absent>, Option<LayerFailure>), Cancelled> {
    let how = Now { run_slow, stop_at_failure, stop, channels: chans };
    let worked = graph::work_out(&Kept::new(usize::MAX), graph, files, following, out, frame, &how)?;
    let name = |id| match graph.node(id).map(|n| &n.what) {
        Some(What::Box(def)) => def.name().to_string(),
        _ => String::new(),
    };
    let failure = worked.failed.map(|(id, message)| LayerFailure { layer: name(id), message });
    let image = match worked.data {
        Ok(Data::Image(image)) => Ok(image),
        Ok(_) => Err(Absent::Failed("not an image".into())),
        Err(absent) => Err(absent),
    };
    Ok((image, failure))
}

fn worker(sh: Arc<Shared>) {
    crate::background_priority(2);
    loop {
        let (id, src, layers, f, stop, store, need_stats, run_slow) = {
            let mut st = sh.m.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if let Some(r) = &mut st.run {
                    if let Some(f) = r.next() {
                        r.in_flight = Some(f);
                        r.frame_stop = Arc::new(AtomicBool::new(false));
                        break (r.id, r.src.clone(), r.layers.clone(), f, r.frame_stop.clone(), r.channels.clone(), r.stats.is_none(), r.run_slow);
                    }
                    if r.in_flight.is_none() && r.all_done() && r.finished_ms.is_none() {
                        r.finished_ms = Some(r.started.elapsed().as_secs_f64() * 1e3);
                        (sh.wake)();
                    }
                }
                st = sh.cv.wait(st).unwrap();
            }
        };
        let flag = Stop::flag(stop);
        let work = std::panic::AssertUnwindSafe(|| {
            sh.pool.install(|| {
                let res = process_frame(&src, &layers, f, &store, &flag, run_slow);
                let stats = match (&res, need_stats) {
                    (Ok((d, _)), true) => {
                        let (sorted, hist, hist_range) = display_stats(d, 1 << 18);
                        Some(FrameStats { sorted: Arc::new(sorted), hist: Arc::new(hist), hist_range })
                    }
                    _ => None,
                };
                (res, stats)
            })
        });
        // A crash outside any one layer: the frame keeps its input and counts as failed.
        let (res, stats) = std::panic::catch_unwind(work).unwrap_or_else(|_| {
            let plane = src.info.w * src.info.h;
            let input = Arc::new(src.data[f * plane..(f + 1) * plane].to_vec());
            (Ok((input, Some(LayerFailure { layer: "Filters".into(), message: "crashed on this frame".into() }))), None)
        });
        let extra: usize = store.lock().unwrap().values().map(|e| e.3.len() * 4).sum();
        let mut st = sh.m.lock().unwrap();
        let Some(r) = st.run.as_mut().filter(|r| r.id == id) else { continue };
        r.in_flight = None;
        if extra != r.extra {
            r.extra = extra;
            r.refit(sh.budget);
        }
        let mut show = false;
        if let Ok((d, err)) = res {
            if f >= r.keep.0 && f <= r.keep.1 && r.frames[f].is_none() {
                r.frames[f] = Some(d);
                r.done += 1;
                if err.is_some() {
                    r.failed.insert(f);
                }
                show = f == r.focus;
            }
            if let Some(e) = err {
                r.error = Some(e.to_string());
            }
            if r.stats.is_none() {
                r.stats = stats;
            }
        }
        // Tell the window at once about the frame being waited for, otherwise a few times a second.
        if show || r.last_wake.elapsed().as_millis() >= 50 {
            r.last_wake = Instant::now();
            (sh.wake)();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_nearest_frames_with_more_ahead() {
        assert_eq!(keep_range(50, 1, 100), (50, 50));
        assert_eq!(keep_range(50, 9, 100), (47, 55));
        assert_eq!(keep_range(0, 10, 100), (0, 9));
        assert_eq!(keep_range(99, 10, 100), (90, 99));
        assert_eq!(keep_range(5, 500, 100), (0, 99));
    }
}

/// A finished-with run's frames (up to the video's memory budget, gigabytes) freed on a thread
/// of their own, outside the lock and away from the window's thread that stopped it.
fn free_later(run: Option<Run>) {
    if let Some(r) = run {
        std::thread::spawn(move || drop(r));
    }
}
