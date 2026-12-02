//! What the engine keeps: results by name with a size limit, those unused longest going first
//! (`Cache`, `Store`, `Kept`); runs of boxes that run on Run (`RunJob`); what the engine's threads
//! share (`Shared`); and the statistics of the sides of a comparison (`stats_of`).

use super::*;

pub(super) struct Cached {
    pub(super) data: Data,
    pub(super) used: u64,
}

#[derive(Default)]
pub(super) struct Cache {
    pub(super) map: HashMap<u64, Cached>,
    pub(super) bytes: usize,
    tick: u64,
    pub(super) budget: usize,
}

impl Cache {
    pub(super) fn get(&mut self, k: u64) -> Option<Data> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(&k).map(|e| {
            e.used = t;
            e.data.clone()
        })
    }
    pub(super) fn put(&mut self, k: u64, data: Data) {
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
pub(super) struct RunJob {
    /// The file outputs behind the box when it was started: file, output and frame.
    pub(super) home: Vec<(u64, String, usize)>,
    /// The box's name without its run when it was started ([`Names::base`]): its settings and
    /// what was wired into it.
    pub(super) key: u64,
    pub(super) stop: Arc<AtomicBool>,
    pub(super) running: bool,
    pub(super) iterations: u64,
    /// The latest of each output it has made, by the output's key.
    pub(super) latest: Vec<(String, Data)>,
    /// `latest` is the finished result, not a quick one.
    pub(super) complete: bool,
    /// Identifies `latest`: never the same for two results, even from different runs.
    pub(super) revision: u64,
    pub(super) report: Arc<Mutex<SlowReport>>,
    pub(super) progress: Arc<AtomicU32>,
    /// What it is doing now, in a few words, as the box says.
    pub(super) stage: Arc<Mutex<Option<String>>>,
    pub(super) error: Option<String>,
    /// When it started, so the oldest results for other images go first.
    pub(super) started: Instant,
}

#[derive(Default)]
pub(super) struct St {
    pub(super) req: Option<Arc<Req>>,
    pub(super) dirty: bool,
    pub(super) settled: bool,
    pub(super) quit: bool,
    pub(super) start: Vec<BoxId>,
}

/// What is kept between walks: results by name, why boxes failed, the runs of boxes that run on
/// Run, and how far the box running now has got.
pub(super) struct Store {
    pub(super) cache: Mutex<Cache>,
    /// Why a box could not run, and what a box said of its result, by the result's full-size name.
    pub(super) errs: Mutex<HashMap<u64, String>>,
    pub(super) notes: Mutex<HashMap<u64, String>>,
    /// Why a box with nothing to pass on could not run, by its result's name at the level; and
    /// why a run that makes every frame failed, by the run's name.
    pub(super) failed: Mutex<HashMap<u64, String>>,
    pub(super) jobs: Mutex<HashMap<BoxId, RunJob>>,
    /// Progress of the box running at full size, 0 to 1000.
    pub(super) progress: AtomicU32,
    /// Which of the boxes a pass runs is running (from 0), and how many it runs: the bar is for
    /// all of them, not each in turn from 0.
    pub(super) stack_at: AtomicU32,
    pub(super) stack_of: AtomicU32,
    /// Seconds a megapixel each kind of box took at full size, from its runs so far, and when
    /// the one running now started and how long it should take: for a box that reports no
    /// progress of its own, which left the bar at 0 % until it finished.
    pub(super) rates: Mutex<HashMap<&'static str, f64>>,
    pub(super) timing: Mutex<Option<(Instant, Option<f64>)>>,
}

impl Store {
    pub(super) fn new(budget: usize) -> Store {
        Store {
            cache: Mutex::new(Cache { budget, ..Default::default() }),
            errs: Mutex::new(HashMap::new()),
            notes: Mutex::new(HashMap::new()),
            failed: Mutex::new(HashMap::new()),
            jobs: Mutex::new(HashMap::new()),
            progress: AtomicU32::new(0),
            stack_at: AtomicU32::new(0),
            stack_of: AtomicU32::new(1),
            rates: Mutex::new(HashMap::new()),
            timing: Mutex::new(None),
        }
    }
}

/// Results kept for [`work_out`], up to a size: what one call works out, the next finds.
pub struct Kept(pub(super) Arc<Store>);

impl Kept {
    pub fn new(budget: usize) -> Kept {
        Kept(Arc::new(Store::new(budget)))
    }
}

pub(super) struct Shared {
    pub(super) m: Mutex<St>,
    pub(super) cv: Condvar,
    pub(super) generation: Arc<AtomicU64>,
    pub(super) kept: Arc<Store>,
    pub(super) out: Mutex<Option<Results>>,
    /// A box is running at full size: the bar shows.
    pub(super) busy_full: AtomicBool,
    pub(super) pool: rayon::ThreadPool,
    pub(super) wake: Box<dyn Fn() + Send + Sync>,
    /// The display statistics and shrunk copy last made for a few images (`stats_of`).
    pub(super) sides: Mutex<Vec<Arc<SideStats>>>,
}

/// An image's display statistics and, at full size, its 4 x 4 shrunk copy, kept for the image
/// itself: during a drag in a comparison the side that doesn't change, and the result shown when
/// it is also a side, were worked out again for every result (the shrunk copy 60-120 ms a side
/// at 16k).
pub(super) struct SideStats {
    pub(super) data: WeakData,
    pub(super) full: bool,
    pub(super) stats: Stats,
}

/// How many images' statistics are kept, at least, of quick results and of full ones: a
/// comparison's three sides and the result shown.
const SIDES_KEPT: usize = 4;

/// Statistics for an image: kept from before, or made and kept. `keep` is how many are kept of
/// quick results and of full ones, each counted apart and the latest used first: a picture's
/// quick results are still held when its full ones are made, and must not push out the full
/// statistics of a side that hasn't changed.
pub(super) fn stats_of(sides: &Mutex<Vec<Arc<SideStats>>>, i: &Image, full: bool, keep: usize) -> Arc<SideStats> {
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
