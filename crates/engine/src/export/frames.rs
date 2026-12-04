//! Processed frames: made one at a time by `FrameMaker`, and handed to the writer as blocks by `ProcessedFrames`.

use super::*;

/// Most memory for processed frames waiting to be written.
const READY_BYTES: usize = 1 << 30;

/// Makes processed frames one at a time: from the viewer's finished frames where it has them,
/// otherwise from its copy of the pixels or the file.
pub(super) struct FrameMaker {
    r: Request,
    total: usize,
    stop: Stop,
}

impl FrameMaker {
    pub(super) fn new(r: &Request, total: usize, stop: Arc<AtomicBool>) -> Self {
        FrameMaker { r: r.clone(), total, stop: Stop::flag(stop) }
    }

    pub(super) fn frame(&self, f: usize) -> Result<Arc<Vec<f32>>, String> {
        let r = &self.r;
        if let Some(d) = r.finished.get(f).cloned().flatten() {
            return Ok(d);
        }
        let done = crate::lanes::install(crate::lanes::Lane::Heavy, || video::process_output(&r.graph, &r.files, r.following.as_ref(), &r.out, f, None, &self.stop, true, true)).map_err(|_| "Cancelled".to_string())?;
        match done {
            (_, Some(e)) => Err(failure_text(&e, f, self.total)),
            (Ok(image), None) => Ok(image.data.to_arc()),
            (Err(absent), None) => {
                let message = if let crate::graph::Absent::Failed(m) = absent { m } else { "no result".into() };
                Err(failure_text(&LayerFailure { layer: "Filters".into(), message }, f, self.total))
            }
        }
    }
}

/// Some frames with the layers applied, in memory: for pictures, which are one frame.
pub(super) fn process_frames(r: &Request, frames: std::ops::Range<usize>, total: usize, cancel: &Arc<AtomicBool>, status: &Status, share: f64) -> Result<Vec<f32>, String> {
    let maker = FrameMaker::new(r, total, cancel.clone());
    let count = frames.len();
    let mut out = Vec::with_capacity(r.info.w * r.info.h * count);
    for (k, f) in frames.enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        *status.lock().unwrap() = (share * k as f64 / count as f64, format!("Processing frame {} of {count}", k + 1));
        out.extend_from_slice(&maker.frame(f)?);
    }
    Ok(out)
}

#[derive(Default)]
struct StreamState {
    wanted: BTreeSet<usize>,
    running: Option<usize>,
    ready: HashMap<usize, Arc<Vec<f32>>>,
    /// Frames in `ready`, oldest first.
    order: VecDeque<usize>,
    failure: Option<String>,
    quit: bool,
}

struct Stream {
    m: Mutex<StreamState>,
    cv: Condvar,
}

/// Processed frames for the file writer, made as it asks for them, so that a video of any length
/// is saved in limited memory. They are made on a thread of their own: the writer's threads only
/// wait here, so a filter's parallel work can't end up waiting on itself.
pub(super) struct ProcessedFrames {
    stream: Arc<Stream>,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    w: usize,
}

impl ProcessedFrames {
    pub(super) fn start(r: &Request, total: usize, stop: Arc<AtomicBool>) -> Result<Self, String> {
        let maker = FrameMaker::new(r, total, stop.clone());
        let keep = (READY_BYTES / (r.info.w * r.info.h * 4).max(1)).clamp(4, total.max(4));
        let stream = Arc::new(Stream { m: Mutex::new(StreamState::default()), cv: Condvar::new() });
        let s = stream.clone();
        let worker = std::thread::Builder::new()
            .name("save frames".into())
            .spawn(move || {
                crate::background_priority(1);
                loop {
                    let f = {
                        let mut g = s.m.lock().unwrap();
                        loop {
                            if g.quit || g.failure.is_some() {
                                return;
                            }
                            if let Some(f) = g.wanted.pop_first() {
                                g.running = Some(f);
                                break f;
                            }
                            g = s.cv.wait(g).unwrap();
                        }
                    };
                    let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| maker.frame(f))).unwrap_or_else(|_| Err(format!("A filter crashed on frame {} of {total}. Nothing was saved.", f + 1)));
                    let mut g = s.m.lock().unwrap();
                    g.running = None;
                    match done {
                        Ok(d) => {
                            g.ready.insert(f, d);
                            g.order.push_back(f);
                            while g.order.len() > keep {
                                if let Some(old) = g.order.pop_front() {
                                    g.ready.remove(&old);
                                }
                            }
                        }
                        Err(e) => g.failure = Some(e),
                    }
                    drop(g);
                    s.cv.notify_all();
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(ProcessedFrames { stream, stop, worker: Some(worker), w: processed_info(r).0.w })
    }

    fn get(&self, f: usize) -> Result<Arc<Vec<f32>>, String> {
        let mut g = self.stream.m.lock().unwrap();
        loop {
            if let Some(d) = g.ready.get(&f) {
                return Ok(d.clone());
            }
            if let Some(e) = &g.failure {
                return Err(e.clone());
            }
            if g.running != Some(f) && g.wanted.insert(f) {
                self.stream.cv.notify_all();
            }
            g = self.stream.cv.wait(g).unwrap();
        }
    }

    /// Why the frames stopped coming, in words for the user.
    pub(super) fn failure(&self) -> Option<String> {
        self.stream.m.lock().unwrap().failure.clone()
    }
}

impl Drop for ProcessedFrames {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.stream.m.lock().unwrap().quit = true;
        self.stream.cv.notify_all();
        if let Some(t) = self.worker.take() {
            let _ = t.join();
        }
    }
}

impl BlockSource for ProcessedFrames {
    fn read_block(&self, start: &[usize], count: &[usize], out: &mut [u8]) -> Result<(), String> {
        let (f0, nf, y0, ny, x0, nx) = match (start, count) {
            (&[y, x], &[ny, nx]) => (0, 1, y, ny, x, nx),
            (&[f, y, x], &[nf, ny, nx]) => (f, nf, y, ny, x, nx),
            _ => return Err("unexpected block of pixels asked for".into()),
        };
        let mut o = 0;
        for f in f0..f0 + nf {
            let d = self.get(f)?;
            for y in y0..y0 + ny {
                let a = y * self.w + x0;
                for v in &d[a..a + nx] {
                    out[o..o + 4].copy_from_slice(&v.to_ne_bytes());
                    o += 4;
                }
            }
        }
        Ok(())
    }
}
