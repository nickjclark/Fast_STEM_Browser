//! Works out one output of a graph on every frame of a video in the background, so that scrolling
//! and playback run through finished frames.
//!
//! One frame is worked on at a time: the unfinished frame nearest the current position, counting
//! frames ahead as twice as near as frames behind, since people mostly watch forwards. Jumping to
//! an unfinished frame abandons the frame in progress and does that one next. Memory is limited:
//! if the whole video doesn't fit, only the frames around the current position are kept.
//!
//! A run can also keep other versions of each frame (`Video::set_also`): the two outputs a
//! comparison on screen shows, and their difference. A frame counts as ready once all of them are
//! there, so that what is compared moves to a frame together.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use super::{Cancelled, Channels, Plane, Stop};
use crate::contrast::display_stats;
use crate::graph::{self, Absent, Asked, Data, FileId, FileSpec, Files, Graph, Image, Kept, Now, OutRef, Shape, What};

/// What a background run works out: one output of a graph, on each frame of the file a box that
/// follows the browser reads.
pub struct VideoJob {
    pub graph: Arc<Graph>,
    /// What the graph's files are read through. The window hands over the frames it holds, so
    /// they aren't read again.
    pub files: Arc<dyn Files>,
    pub file: FileId,
    pub out: OutRef,
    /// How many frames, from the first.
    pub frames: usize,
}

impl VideoJob {
    /// What identifies the run: [`graph::output_content`] of its output.
    pub fn key(&self) -> u64 {
        graph::output_content(&self.graph, &self.files, Some(&self.file), &self.out)
    }

    /// The file and output the list ending at the job's output starts from.
    fn start(&self) -> Option<(FileId, String)> {
        let start = self.graph.route(&self.out).start?;
        let file = match &self.graph.node(start.node)?.what {
            What::File(FileSpec::Follow) => self.file.clone(),
            What::File(FileSpec::Fixed(f)) => f.clone(),
            What::Box(_) => return None,
        };
        Some((file, start.output))
    }

    /// One frame of what the output starts from: what a frame that couldn't be worked out shows.
    fn input(&self, f: usize) -> Option<Plane> {
        let (file, output) = self.start()?;
        self.files.image(&file, &output, f).ok()
    }

    /// Pixels in a frame of what the output starts from, for the memory a frame takes.
    fn frame_pixels(&self) -> usize {
        let shape = self.start().and_then(|(file, output)| self.files.outputs(&file).into_iter().find(|o| o.0.key == output).map(|o| o.1));
        match shape {
            Some(Shape::Image { info, .. }) => info.w * info.h,
            _ => 1,
        }
    }
}

/// A box that could not run on a frame. The frame then holds that box's input, so it must not be
/// treated as processed.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerFailure {
    /// The box's name, as shown in the Filters list.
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

/// A frame with everything a run keeps of it ([`Video::frame_with_also`]).
pub struct FrameWithAlso {
    /// The run's output.
    pub out: Arc<Vec<f32>>,
    /// Each version asked for by [`Video::set_also`], with the contrast statistics of that
    /// version from the first frame worked out.
    pub also: Vec<(Asked, Arc<Vec<f32>>, Option<FrameStats>)>,
}

struct Run {
    key: u64,
    id: u64,
    job: Arc<VideoJob>,
    /// Bytes a finished frame takes.
    frame_bytes: usize,
    /// Memory the files hold for frames read ahead ([`Files::read_ahead_bytes`]) when the frames
    /// kept were last fitted: taken from the budget.
    reserve: usize,
    /// Run the boxes that run on Run (patch-PCA) on every frame.
    run_slow: bool,
    /// Stopped by the user: finished frames stay, nothing new is processed.
    paused: bool,
    frames: Vec<Option<Arc<Vec<f32>>>>,
    /// Frames held in `frames` on which a box failed. They are shown, but never saved.
    failed: HashSet<usize>,
    /// What else is kept of each frame ([`Video::set_also`]), and for each frame what of it is
    /// there, in the same order.
    also: Arc<Vec<Asked>>,
    also_frames: Vec<Vec<Option<Arc<Vec<f32>>>>>,
    /// The contrast statistics of each, from the first frame worked out.
    also_stats: Vec<Option<FrameStats>>,
    focus: usize,
    in_flight: Option<usize>,
    frame_stop: Arc<AtomicBool>,
    keep: (usize, usize),
    stats: Option<FrameStats>,
    started: Instant,
    finished_ms: Option<f64>,
    error: Option<String>,
    last_wake: Instant,
}

impl Run {
    /// How many frames fit in `budget`, with what else is kept of each.
    fn capacity(&self, budget: usize) -> usize {
        (budget.saturating_sub(self.reserve) / (self.frame_bytes * (1 + self.also.len()))).clamp(1, self.frames.len().max(1))
    }
    /// Everything kept of frame `f` is there.
    fn has(&self, f: usize) -> bool {
        self.frames.get(f).is_some_and(|x| x.is_some()) && self.also_frames.get(f).is_some_and(|a| a.iter().all(|x| x.is_some()))
    }
    /// Update which frames are kept and drop the others.
    fn refit(&mut self, budget: usize) {
        let cap = self.capacity(budget);
        self.keep = keep_range(self.focus, cap, self.frames.len());
        let (a, b) = self.keep;
        for (f, (slot, also)) in self.frames.iter_mut().zip(self.also_frames.iter_mut()).enumerate() {
            if f < a || f > b {
                if slot.take().is_some() {
                    self.failed.remove(&f);
                }
                also.iter_mut().for_each(|x| *x = None);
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
        (a..=b).filter(|f| !self.has(*f) && self.in_flight != Some(*f)).min_by_key(|f| (score(*f, self.focus), *f))
    }
    fn all_done(&self) -> bool {
        let (a, b) = self.keep;
        (a..=b).all(|f| self.has(f))
    }
    /// Keep `out`, the version `ask` of frame `f`, unless it isn't wanted or is already there.
    fn put_also(&mut self, f: usize, ask: &Asked, out: Arc<Vec<f32>>, stats: impl FnOnce(&[f32]) -> FrameStats) {
        let Some(i) = self.also.iter().position(|a| a == ask) else { return };
        if f < self.keep.0 || f > self.keep.1 {
            return;
        }
        if self.also_stats[i].is_none() {
            self.also_stats[i] = Some(stats(&out));
        }
        let slot = &mut self.also_frames[f][i];
        if slot.is_none() {
            *slot = Some(out);
        }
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
    /// While a heavy job holds its turn or waits for it, no new frame is taken.
    queue: Arc<crate::lanes::Queue>,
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
        Self::with_queue(threads, budget, crate::lanes::Queue::new(), wake)
    }

    /// As [`Video::new`], giving way to the heavy jobs of `queue`.
    pub fn with_queue(threads: usize, budget: usize, queue: Arc<crate::lanes::Queue>, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .thread_name(|i| format!("video{i}"))
            .start_handler(|_| crate::background_priority(2))
            .build()
            .expect("thread pool");
        let sh = Arc::new(Shared { m: Mutex::new(State::default()), cv: Condvar::new(), pool, budget, queue, wake });
        let s2 = sh.clone();
        std::thread::Builder::new().name("video".into()).spawn(move || worker(s2)).unwrap();
        Video { sh }
    }

    /// Start working out `job`, from frame `focus`. Replaces any earlier run. Gives the run's
    /// key ([`VideoJob::key`]), which a frame worked out elsewhere is offered with.
    pub fn start(&self, job: VideoJob, focus: usize, run_slow: bool) -> u64 {
        let key = job.key();
        let frame_bytes = (job.frame_pixels() * 4).max(1);
        let n = job.frames;
        let mut st = self.sh.m.lock().unwrap();
        if let Some(old) = &st.run {
            old.frame_stop.store(true, Ordering::Relaxed);
        }
        st.next_id += 1;
        let now = Instant::now();
        let mut run = Run {
            key,
            id: st.next_id,
            job: Arc::new(job),
            frame_bytes,
            reserve: 0,
            run_slow,
            paused: false,
            frames: vec![None; n],
            failed: HashSet::new(),
            also: Arc::new(Vec::new()),
            also_frames: vec![Vec::new(); n],
            also_stats: Vec::new(),
            focus: focus.min(n.saturating_sub(1)),
            in_flight: None,
            frame_stop: Arc::new(AtomicBool::new(false)),
            keep: (0, 0),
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
        key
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
        if !r.has(f) && r.in_flight.is_some_and(|q| q != f) {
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

    /// Everything kept of frame `f` is there: its output and what else the run keeps.
    pub fn is_ready(&self, f: usize) -> bool {
        self.sh.m.lock().unwrap().run.as_ref().is_some_and(|r| r.has(f))
    }

    /// Keep these versions of each frame too, besides the output: what a comparison on screen
    /// shows. Versions kept already stay; one no longer asked for goes from every frame. A frame
    /// is ready ([`Video::is_ready`]) once they are all there.
    pub fn set_also(&self, also: Vec<Asked>) {
        let mut st = self.sh.m.lock().unwrap();
        let Some(r) = &mut st.run else { return };
        if *r.also == also {
            return;
        }
        let from: Vec<Option<usize>> = also.iter().map(|a| r.also.iter().position(|b| b == a)).collect();
        for slots in r.also_frames.iter_mut() {
            *slots = from.iter().map(|i| i.and_then(|i| slots[i].clone())).collect();
        }
        r.also_stats = from.iter().map(|i| i.and_then(|i| r.also_stats[i].clone())).collect();
        r.also = Arc::new(also);
        r.refit(self.sh.budget);
        drop(st);
        self.sh.cv.notify_all();
    }

    /// Frame `f` once everything kept of it is there: its output, and each version
    /// [`Video::set_also`] asked for with its contrast statistics.
    pub fn frame_with_also(&self, f: usize) -> Option<FrameWithAlso> {
        let st = self.sh.m.lock().unwrap();
        let r = st.run.as_ref().filter(|r| r.has(f))?;
        let also = r.also.iter().zip(&r.also_frames[f]).zip(&r.also_stats).map(|((a, d), s)| (a.clone(), d.clone().unwrap(), s.clone())).collect();
        Some(FrameWithAlso { out: r.frames[f].clone()?, also })
    }

    /// Hand over a frame already computed elsewhere for this same stack: its output, and any of
    /// the versions the run also keeps.
    pub fn offer(&self, key: u64, f: usize, data: Arc<Vec<f32>>, stats: FrameStats, also: Vec<(Asked, Arc<Vec<f32>>, FrameStats)>) {
        let mut st = self.sh.m.lock().unwrap();
        let Some(r) = st.run.as_mut().filter(|r| r.key == key) else { return };
        if f < r.keep.0 || f > r.keep.1 || r.has(f) {
            return;
        }
        if r.frames[f].is_none() {
            r.frames[f] = Some(data);
            if r.stats.is_none() {
                r.stats = Some(stats);
            }
        }
        for (ask, d, s) in also {
            r.put_also(f, &ask, d, |_| s);
        }
        if r.in_flight == Some(f) && r.has(f) {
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
        let held = r.frames.iter().filter(|x| x.is_some()).count() + r.also_frames.iter().flatten().filter(|x| x.is_some()).count();
        Some(VideoStatus {
            total: r.frames.len(),
            done: (0..r.frames.len()).filter(|f| r.has(*f)).count(),
            finished: r.all_done(),
            limit: (cap < r.frames.len()).then_some(cap),
            bytes: held * r.frame_bytes,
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
        for f in 0..r.frames.len() {
            match (r.has(f), start) {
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

/// One frame of one output of a graph, worked out now, on this thread, at full size. A box that
/// fails passes its main input on, and the first failure is returned. Boxes that run on Run run
/// only if `run_slow` is set, and with
/// `stop_at_failure` the work ends at the first box that fails. `chans` are the file's other
/// channels at this frame where the caller holds them; without them a box that reads them gets
/// them through `files`. Nothing is kept between calls.
#[allow(clippy::too_many_arguments)]
pub fn process_output(graph: &Arc<Graph>, files: &Arc<dyn Files>, following: Option<&FileId>, out: &OutRef, frame: usize, chans: Option<&dyn Channels>, stop: &Stop, run_slow: bool, stop_at_failure: bool) -> Result<(Result<Image, Absent>, Option<LayerFailure>), Cancelled> {
    let how = Now { run_slow, stop_at_failure, stop, channels: chans };
    output_kept(&Kept::new(usize::MAX), graph, files, following, out, frame, &how)
}

/// As [`process_output`], with what is worked out on the way kept in `kept` for the next call.
fn output_kept(kept: &Kept, graph: &Arc<Graph>, files: &Arc<dyn Files>, following: Option<&FileId>, out: &OutRef, frame: usize, how: &Now) -> Result<(Result<Image, Absent>, Option<LayerFailure>), Cancelled> {
    let worked = graph::work_out(kept, graph, files, following, out, frame, how)?;
    let name = |id| match graph.node(id).map(|n| &n.what) {
        Some(What::Box(def)) => def.name().to_string(),
        _ => String::new(),
    };
    let failure = worked.failed.map(|(id, message)| LayerFailure { layer: name(id), message });
    let image = match worked.data {
        Ok(Data::Image(image)) => Ok(image),
        // A colour picture with numbers behind it (Strain's Max shear) is written as those.
        Ok(Data::Colour(c)) if c.plain.is_some() => Ok(c.plain.clone().unwrap().as_ref().clone()),
        Ok(_) => Err(Absent::Failed("not an image".into())),
        Err(absent) => Err(absent),
    };
    Ok((image, failure))
}

/// What the worker makes of one frame: the job's output if it was missing, with the first
/// failure, and each version asked for besides.
type Made = (Option<(Arc<Vec<f32>>, Option<LayerFailure>)>, Vec<(Asked, Arc<Vec<f32>>)>);

/// One frame at full size: the job's output if `main`, and the versions in `also`, worked out
/// together so that what they share is worked out once. A box that fails passes its input on,
/// and the first failure is returned; an output that can't be worked out at all shows what it
/// starts from.
fn work_frame(job: &VideoJob, f: usize, main: bool, also: &[Asked], stop: &Stop, run_slow: bool) -> Result<Made, Cancelled> {
    let kept = Kept::new(usize::MAX);
    let how = Now { run_slow, stop_at_failure: false, stop, channels: None };
    let get = |out: &OutRef| output_kept(&kept, &job.graph, &job.files, Some(&job.file), out, f, &how);
    let out = if main {
        let (result, failure) = get(&job.out)?;
        Some(match result {
            Ok(image) => (image.data.to_arc(), failure),
            Err(absent) => {
                let message = if let Absent::Failed(m) = absent { m } else { "no result".into() };
                (input_or_blank(job, f), failure.or(Some(LayerFailure { layer: "Filters".into(), message })))
            }
        })
    } else {
        None
    };
    let pixels = |out: &OutRef| -> Result<Arc<Vec<f32>>, Cancelled> { Ok(get(out)?.0.map_or_else(|_| input_or_blank(job, f), |i| i.data.to_arc())) };
    let mut made = Vec::new();
    for ask in also {
        let d = match ask {
            Asked::Output(o) => pixels(o)?,
            Asked::Difference(a, b) => {
                let (x, y) = (pixels(a)?, pixels(b)?);
                Arc::new(if x.len() == y.len() { x.iter().zip(y.iter()).map(|(p, q)| p - q).collect() } else { vec![0.0; x.len()] })
            }
        };
        stop.check()?;
        made.push((ask.clone(), d));
    }
    Ok((out, made))
}

/// Contrast statistics of a frame.
fn frame_stats(d: &[f32]) -> FrameStats {
    let (sorted, hist, hist_range) = display_stats(d, 1 << 18);
    FrameStats { sorted: Arc::new(sorted), hist: Arc::new(hist), hist_range }
}

/// What a frame that couldn't be worked out shows: what the output starts from, or black.
fn input_or_blank(job: &VideoJob, f: usize) -> Arc<Vec<f32>> {
    job.input(f).map_or_else(|| Arc::new(vec![0.0; job.frame_pixels()]), |p| p.data.to_arc())
}

fn worker(sh: Arc<Shared>) {
    crate::background_priority(2);
    loop {
        let (id, job, f, stop, need_stats, run_slow, main, also) = {
            let mut st = sh.m.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if let Some(r) = &mut st.run {
                    if sh.queue.busy() {
                        st = sh.cv.wait_timeout(st, std::time::Duration::from_millis(50)).unwrap().0;
                        continue;
                    }
                    // Frames read ahead from the files take memory too: fewer are kept if they grow.
                    let ahead = r.job.files.read_ahead_bytes();
                    if ahead != r.reserve {
                        r.reserve = ahead;
                        r.refit(sh.budget);
                    }
                    if let Some(f) = r.next() {
                        r.in_flight = Some(f);
                        r.frame_stop = Arc::new(AtomicBool::new(false));
                        // Only what this frame is missing.
                        let also: Vec<Asked> = r.also.iter().zip(&r.also_frames[f]).filter(|(_, d)| d.is_none()).map(|(a, _)| a.clone()).collect();
                        break (r.id, r.job.clone(), f, r.frame_stop.clone(), r.stats.is_none(), r.run_slow, r.frames[f].is_none(), also);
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
                let res = work_frame(&job, f, main, &also, &flag, run_slow);
                let stats = match (&res, need_stats) {
                    (Ok((Some((d, _)), _)), true) => Some(frame_stats(d)),
                    _ => None,
                };
                (res, stats)
            })
        });
        // A crash outside any one box: the frame keeps its input and counts as failed.
        let (res, stats) = std::panic::catch_unwind(work).unwrap_or_else(|_| {
            let failure = Some(LayerFailure { layer: "Filters".into(), message: "crashed on this frame".into() });
            (Ok((main.then(|| (input_or_blank(&job, f), failure)), also.iter().map(|a| (a.clone(), input_or_blank(&job, f))).collect())), None)
        });
        let mut st = sh.m.lock().unwrap();
        let Some(r) = st.run.as_mut().filter(|r| r.id == id) else { continue };
        r.in_flight = None;
        let mut show = false;
        if let Ok((out, made)) = res {
            if let Some((d, err)) = out {
                if f >= r.keep.0 && f <= r.keep.1 && r.frames[f].is_none() {
                    r.frames[f] = Some(d);
                    if err.is_some() {
                        r.failed.insert(f);
                    }
                }
                if let Some(e) = err {
                    r.error = Some(e.to_string());
                }
                if r.stats.is_none() {
                    r.stats = stats;
                }
            }
            for (ask, d) in made {
                r.put_also(f, &ask, d, frame_stats);
            }
            show = f == r.focus && r.has(f);
        }
        // Tell the window at once about the frame being waited for, otherwise a few times a second.
        if show || r.last_wake.elapsed().as_millis() >= 50 {
            r.last_wake = Instant::now();
            (sh.wake)();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::graph::OnDisk;
    use crate::layers::{ImageInfo, Layer};

    /// For tests of the filters' maths: a list of layers on one image as a line of boxes, worked
    /// out now, ending at the first failure. The result, or the image if there is none.
    pub(crate) fn run_list(plane: Plane, info: &ImageInfo, layers: &[Layer], run_slow: bool) -> (Arc<Vec<f32>>, Option<LayerFailure>) {
        let file = FileId { key: 1, path: Default::default(), version: 0 };
        let info = ImageInfo { w: plane.w, h: plane.h, channels: vec!["image".into()], channel: 0, ..info.clone() };
        let mut disk = OnDisk::new();
        disk.tell_like(&file, &["image".to_string()], &info, 1);
        disk.hold(&file, "image", 0, &plane);
        let files: Arc<dyn Files> = Arc::new(disk);
        let (graph, out) = Graph::of_list(FileSpec::Fixed(file), "image", layers);
        let (result, failure) = process_output(&Arc::new(graph), &files, None, &out, 0, None, &Stop::never(), run_slow, true).unwrap();
        match result {
            Ok(image) => (image.data.to_arc(), failure),
            Err(_) => (plane.data.to_arc(), failure),
        }
    }

    /// A run of Gaussian then Median over a series of 3 frames, and the series' own image, the
    /// point between the two and the end.
    fn two_filter_run() -> (Video, VideoJob, [OutRef; 3]) {
        let (w, h, n) = (24, 16, 3);
        let series: Vec<f32> = (0..w * h * n).map(|i| ((i * 37) % 101) as f32 + (i / (w * h)) as f32 * 7.0).collect();
        let info = ImageInfo { w, h, channels: vec!["image".into()], ..Default::default() };
        let file = FileId { key: 4, path: Default::default(), version: 0 };
        let mut disk = OnDisk::new();
        disk.tell_like(&file, &["image".to_string()], &info, n);
        disk.hold_series(&file, "image", w, h, Arc::new(series));
        let layers = [Layer::new(Arc::new(crate::layers::filters::Gaussian), &info), Layer::new(Arc::new(crate::layers::filters::Median), &info)];
        let (graph, end) = Graph::of_list(FileSpec::Follow, "image", &layers);
        let route = graph.route(&end);
        let own = route.start.clone().unwrap();
        let mid = OutRef::new(route.rows[0].node, &route.rows[0].leaves_by);
        let job = VideoJob { graph: Arc::new(graph), files: Arc::new(disk), file, out: end.clone(), frames: n };
        (Video::new(2, 1 << 30, Box::new(|| {})), job, [own, mid, end])
    }

    /// One frame of an output, worked out on its own.
    fn alone(job: &VideoJob, out: &OutRef, f: usize) -> Vec<f32> {
        process_output(&job.graph, &job.files, Some(&job.file), out, f, None, &Stop::never(), false, false).unwrap().0.unwrap().data.to_vec()
    }

    fn wait_for(v: &Video, f: usize) -> FrameWithAlso {
        let t = Instant::now();
        loop {
            if let Some(x) = v.frame_with_also(f) {
                return x;
            }
            assert!(t.elapsed().as_secs() < 30, "frame {f} never ready");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn a_run_keeps_what_a_comparison_shows_of_each_frame() {
        let (v, job, [own, mid, end]) = two_filter_run();
        let (want_mid, want_end, want_own) = (alone(&job, &mid, 1), alone(&job, &end, 1), alone(&job, &own, 1));
        assert_ne!(want_mid, want_end);
        let again = VideoJob { graph: job.graph.clone(), files: job.files.clone(), file: job.file.clone(), out: end.clone(), frames: 3 };
        v.start(job, 0, false);
        // Nothing else asked for: the output alone, ready as before.
        let x = wait_for(&v, 1);
        assert!(x.also.is_empty());
        assert_eq!(*x.out, want_end);
        // The point between the filters, and its difference from the end: a frame counts as
        // ready only once they are there too, and they are each frame's own.
        let diff = Asked::Difference(mid.clone(), end.clone());
        v.set_also(vec![Asked::Output(mid.clone()), diff.clone()]);
        let x = wait_for(&v, 1);
        assert_eq!((x.also[0].0.clone(), x.also[1].0.clone()), (Asked::Output(mid.clone()), diff.clone()));
        assert_eq!(*x.also[0].1, want_mid);
        let want_diff: Vec<f32> = want_mid.iter().zip(&want_end).map(|(a, b)| a - b).collect();
        assert_eq!(*x.also[1].1, want_diff);
        assert!(x.also.iter().all(|a| a.2.is_some()), "each version has its contrast statistics");
        assert!(v.status().unwrap().bytes >= 3 * 24 * 16 * 4, "the versions count towards the memory used");
        // Asking for less keeps what is still wanted; asking for something new makes every frame
        // wait for it.
        v.set_also(vec![Asked::Output(mid.clone())]);
        assert!(v.is_ready(1));
        assert!(Arc::ptr_eq(&v.frame_with_also(1).unwrap().also[0].1, &x.also[0].1));
        v.set_also(vec![Asked::Output(mid.clone()), Asked::Output(own.clone())]);
        let x = wait_for(&v, 1);
        assert_eq!(*x.also[1].1, want_own);
        // Versions worked out elsewhere are taken, and a frame with them all is ready at once.
        let key = again.key();
        v.start(again, 0, false);
        v.set_paused(true);
        let st = FrameStats { sorted: Arc::new(vec![0.0]), hist: Arc::new(vec![1]), hist_range: (0.0, 1.0) };
        let (o, m) = (Arc::new(want_end.clone()), Arc::new(want_mid.clone()));
        v.set_also(vec![Asked::Output(mid.clone())]);
        v.offer(key, 2, o.clone(), st.clone(), Vec::new());
        assert!(!v.is_ready(2), "the output alone isn't enough");
        v.offer(key, 2, o, st.clone(), vec![(Asked::Output(mid.clone()), m.clone(), st)]);
        assert!(v.is_ready(2));
        assert!(Arc::ptr_eq(&v.frame_with_also(2).unwrap().also[0].1, &m));
    }

    /// Files that say they hold `ahead` bytes read ahead.
    struct Ahead(Arc<dyn Files>, usize);

    impl Files for Ahead {
        fn outputs(&self, file: &FileId) -> Vec<(crate::graph::OutputDef, Shape)> {
            self.0.outputs(file)
        }
        fn image(&self, file: &FileId, output: &str, frame: usize) -> Result<Plane, String> {
            self.0.image(file, output, frame)
        }
        fn read_ahead_bytes(&self) -> usize {
            self.1
        }
    }

    #[test]
    fn frames_read_ahead_from_the_files_come_out_of_the_runs_memory() {
        let frame = 24 * 16 * 4;
        let (_, job, [.., end]) = two_filter_run();
        let status = |ahead: usize| {
            let job = VideoJob { graph: job.graph.clone(), files: Arc::new(Ahead(job.files.clone(), ahead)), file: job.file.clone(), out: end.clone(), frames: 3 };
            let v = Video::new(1, 3 * frame, Box::new(|| {}));
            v.start(job, 0, false);
            wait_for(&v, 0);
            let t = Instant::now();
            loop {
                let s = v.status().unwrap();
                if s.limit != Some(3) || t.elapsed().as_secs() > 5 {
                    return s.limit;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        assert_eq!(status(0), None);
        assert_eq!(status(2 * frame), Some(1));
    }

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
