//! Background thumbnail work. The UI says which files are on screen, which are just off
//! screen (in the direction of travel first), and which others deserve a rough picture.
//! Each time it does, the work still needed is put in order once:
//!   1. on-screen files without any picture (cached thumbnail, else a rough one),
//!   2. on-screen files with only a rough picture (full quality, then saved to the cache),
//!   3. and 4. the same for the files just off screen,
//!   5. rough pictures for the rest (the small previews shown while flinging).
//! Workers take jobs from the front in constant time. Files that scroll away are simply no
//! longer in the queue: stale work is dropped, not done. Online-only files are never opened.
//! A 4D-STEM file is noted as such before its picture is made (`Scheduler::is_4d`), and gets its
//! full picture at once: both reads of 4096 patterns would give the same image.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::listing::Entry;
use crate::reader;
use crate::thumb::{self, Cache, Thumb, ThumbMeta};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    Rough = 1,
    Final = 2,
}

pub struct ThumbResult {
    pub key: u64,
    pub stage: Stage,
    pub from_cache: bool,
    pub result: Result<(Thumb, ThumbMeta), String>,
    pub ms: f64,
}

struct Job {
    e: Arc<Entry>,
    stage: Stage,
    on_screen: bool,
}

struct State {
    /// On-screen and just-off-screen work, in order.
    hi: VecDeque<Job>,
    /// Rough pictures for the rest.
    lo: VecDeque<Job>,
    on_screen: HashSet<u64>,
    near: HashSet<u64>,
    done: HashMap<u64, Stage>,
    /// Jobs being worked on, and whether each is for an on-screen file.
    inflight: HashMap<u64, bool>,
    /// Files found to be 4D-STEM data.
    fourd: HashSet<u64>,
    stop: bool,
}

struct Shared {
    m: Mutex<State>,
    cv: Condvar,
    cache: Arc<Cache>,
    wake: Box<dyn Fn() + Send + Sync>,
}

pub struct Scheduler {
    sh: Arc<Shared>,
    pub rx: Receiver<ThumbResult>,
}

/// While on-screen pictures are being made, at most this many jobs for other files, so the
/// threads and the disk go to what is on screen.
const OFF_SCREEN_WHILE_BUSY: usize = 4;

impl Scheduler {
    pub fn new(threads: usize, cache: Cache, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let (tx, rx) = channel();
        let sh = Arc::new(Shared {
            m: Mutex::new(State {
                hi: VecDeque::new(),
                lo: VecDeque::new(),
                on_screen: HashSet::new(),
                near: HashSet::new(),
                done: HashMap::new(),
                inflight: HashMap::new(),
                fourd: HashSet::new(),
                stop: false,
            }),
            cv: Condvar::new(),
            cache: Arc::new(cache),
            wake,
        });
        for i in 0..threads.max(1) {
            let sh = sh.clone();
            let tx = tx.clone();
            std::thread::Builder::new().name(format!("thumb{i}")).spawn(move || worker(sh, tx)).unwrap();
        }
        Scheduler { sh, rx }
    }

    /// Called by the UI when what is on screen changes.
    /// `full`: false while the list is flung, when only rough pictures are worth making.
    pub fn want(&self, visible: Vec<Arc<Entry>>, near: Vec<Arc<Entry>>, rest: Vec<Arc<Entry>>, full: bool) {
        let mut s = self.sh.m.lock().unwrap();
        let need = |s: &State, e: &Entry, st: Stage| {
            !e.online
                && !s.inflight.contains_key(&e.key)
                && match (st, s.done.get(&e.key)) {
                    (Stage::Rough, None) => true,
                    (Stage::Final, Some(Stage::Rough)) => true,
                    _ => false,
                }
        };
        let mut hi = VecDeque::new();
        for (list, on) in [(&visible, true), (&near, false)] {
            for st in [Stage::Rough, Stage::Final].into_iter().take(if full { 2 } else { 1 }) {
                for e in list.iter() {
                    if need(&s, e, st) {
                        hi.push_back(Job { e: e.clone(), stage: st, on_screen: on });
                    }
                }
            }
        }
        let lo: VecDeque<Job> = rest.iter().filter(|e| need(&s, e, Stage::Rough)).map(|e| Job { e: e.clone(), stage: Stage::Rough, on_screen: false }).collect();
        let work = hi.len() + lo.len();
        // (Empty sets while flinging: no full pictures are queued after rough ones either.)
        s.on_screen = if full { visible.iter().map(|e| e.key).collect() } else { HashSet::new() };
        s.near = if full { near.iter().map(|e| e.key).collect() } else { HashSet::new() };
        s.hi = hi;
        s.lo = lo;
        drop(s);
        if work > 0 {
            self.sh.cv.notify_all();
        }
    }

    /// The thumbnail store, to turn saving to disk on or off while running.
    pub fn cache(&self) -> Arc<Cache> {
        self.sh.cache.clone()
    }

    /// The UI dropped this picture; make it again if asked.
    pub fn forget(&self, key: u64) {
        self.sh.m.lock().unwrap().done.remove(&key);
    }

    /// Forget everything.
    pub fn reset(&self) {
        self.sh.m.lock().unwrap().done.clear();
    }

    pub fn busy(&self) -> usize {
        self.sh.m.lock().unwrap().inflight.len()
    }

    /// The file is 4D-STEM data: known from a `.mib` name, or once a worker has looked inside.
    pub fn is_4d(&self, e: &Entry) -> bool {
        has_ext(&e.path, &["mib"]) || self.sh.m.lock().unwrap().fourd.contains(&e.key)
    }
}

fn has_ext(path: &std::path::Path, exts: &[&str]) -> bool {
    path.extension().and_then(|x| x.to_str()).is_some_and(|x| exts.iter().any(|w| x.eq_ignore_ascii_case(w)))
}

/// A 4D-STEM file, opened as one: a MIB file by its name (opening it may still fail), an HDF5
/// file if its header says so. Its thumbnail is then made from this one opening, which walks
/// the file's whole frame index (65,000 entries for a 254 x 255 scan); it had been opened three
/// times.
fn open_4d(path: &std::path::Path) -> Option<Result<crate::fourd::Cube, String>> {
    if has_ext(path, &["mib"]) {
        Some(crate::fourd::open(path))
    } else if has_ext(path, &["hdf5", "h5", "hspy"]) {
        crate::fourd::open(path).ok().map(Ok)
    } else {
        None
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.sh.m.lock().unwrap().stop = true;
        self.sh.cv.notify_all();
    }
}

fn next_job(s: &mut State) -> Option<Job> {
    let vis_busy = s.inflight.values().any(|&v| v);
    let off_busy = s.inflight.values().filter(|&&v| !v).count();
    loop {
        let from_hi = !s.hi.is_empty();
        let j = if from_hi { s.hi.front()? } else { s.lo.front()? };
        // Skip jobs made stale by work finished since the queue was built.
        let stale = s.inflight.contains_key(&j.e.key) || s.done.get(&j.e.key).is_some_and(|&d| d >= j.stage);
        if stale {
            if from_hi { s.hi.pop_front(); } else { s.lo.pop_front(); }
            continue;
        }
        if !j.on_screen && vis_busy && off_busy >= OFF_SCREEN_WHILE_BUSY {
            return None;
        }
        return if from_hi { s.hi.pop_front() } else { s.lo.pop_front() };
    }
}

/// Run a thumbnail's work on threads of its own at the lowest priority, as many as the workers.
/// Its parallel parts (a 4D file's first image reads 4096 patterns, twice for each file) would
/// otherwise run on rayon's shared threads, at normal priority on every core, beside the
/// window's own work.
fn in_thumb_pool<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(4, |v| v.get()).saturating_sub(2).max(2);
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("thumb-{i}")).start_handler(|_| crate::background_priority(2)).build().ok()
    });
    match pool {
        Some(p) => p.install(work),
        None => work(),
    }
}

fn worker(sh: Arc<Shared>, tx: Sender<ThumbResult>) {
    crate::background_priority(2);
    loop {
        let job = {
            let mut s = sh.m.lock().unwrap();
            loop {
                if s.stop {
                    return;
                }
                if let Some(j) = next_job(&mut s) {
                    s.inflight.insert(j.e.key, j.on_screen);
                    break j;
                }
                s = sh.cv.wait(s).unwrap();
            }
        };
        let (e, stage) = (job.e, job.stage);
        let t = Instant::now();
        let size = sh.cache.size;
        // A bug or a malformed file must not kill the worker: a panic becomes an error.
        let finish = |im: &reader::Image| {
            let r = thumb::full(im, size).map(|t| (t, ThumbMeta::of(im).with_facts(&e.path)));
            if let Ok((t, m)) = &r {
                sh.cache.write(e.key, 0, t, m);
            }
            (Stage::Final, false, r)
        };
        let full = || match reader::open(&e.path, 0) {
            Ok(im) => finish(&im),
            Err(err) => (Stage::Final, false, Err(err)),
        };
        let run = std::panic::AssertUnwindSafe(|| match stage {
            Stage::Rough => match sh.cache.read(e.key, 0) {
                Some(hit) => (Stage::Final, true, Ok(hit)),
                None => match open_4d(&e.path) {
                    Some(cube) => {
                        sh.m.lock().unwrap().fourd.insert(e.key);
                        (sh.wake)();
                        match cube.and_then(|c| reader::image_of_4d(&e.path, c)) {
                            Ok(im) => finish(&im),
                            Err(err) => (Stage::Final, false, Err(err)),
                        }
                    }
                    None => match reader::open(&e.path, 0) {
                        // Read whole when opened: the final thumbnail now, not a second open later.
                        Ok(im) if im.read_at_open() => finish(&im),
                        r => (Stage::Rough, false, r.and_then(|im| Ok((thumb::rough(&im, size)?, ThumbMeta::of(&im))))),
                    },
                },
            },
            Stage::Final => full(),
        });
        let (stage, from_cache, result) =
            in_thumb_pool(|| std::panic::catch_unwind(run)).unwrap_or_else(|_| (Stage::Final, false, Err("unreadable (reader crashed)".into())));
        // A failure is final: don't retry it.
        let stage = if result.is_err() { Stage::Final } else { stage };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let wake_all = {
            let mut s = sh.m.lock().unwrap();
            s.inflight.remove(&e.key);
            let d = s.done.entry(e.key).or_insert(stage);
            if stage > *d {
                *d = stage;
            }
            // A rough picture of a file on or near the screen: its full one comes next.
            if stage == Stage::Rough {
                if s.on_screen.contains(&e.key) {
                    s.hi.push_front(Job { e: e.clone(), stage: Stage::Final, on_screen: true });
                } else if s.near.contains(&e.key) {
                    s.hi.push_back(Job { e: e.clone(), stage: Stage::Final, on_screen: false });
                }
            }
            // Off-screen work may have been held back while this on-screen job ran.
            job.on_screen || stage == Stage::Rough
        };
        if wake_all {
            sh.cv.notify_all();
        }
        let _ = tx.send(ThumbResult { key: e.key, stage, from_cache, result, ms });
        (sh.wake)();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_4d_file_is_known_from_its_name_or_its_header() {
        let dir = std::env::temp_dir().join(format!("stem_sched_4d_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // A MIB file by its name alone, any case, even one that can't be read.
        assert!(open_4d(&dir.join("scan.MIB")).is_some_and(|r| r.is_err()));
        // An HDF5 file only if its header says so: this one isn't HDF5 at all.
        let h = dir.join("image.hdf5");
        std::fs::write(&h, b"not hdf5").unwrap();
        assert!(open_4d(&h).is_none());
        assert!(open_4d(&dir.join("image.tif")).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
