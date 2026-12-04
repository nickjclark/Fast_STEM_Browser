//! What the engine keeps: results by name with a size limit, those unused longest going first
//! (`Cache`, `Store`, `Kept`); runs of boxes that run on Run (`RunJob`); what the engine's threads
//! share (`Shared`); and the statistics of the sides of a comparison (`stats_of`).

use super::*;
use crate::graph::Slot;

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
    /// Where 4D scans and spectrum images go ([`Store::big`]).
    pub(super) big: Arc<Mutex<Big>>,
}

impl Cache {
    /// Whether something is kept under the name, in either store.
    pub(super) fn has(&self, k: u64) -> bool {
        self.map.contains_key(&k) || self.big.lock().unwrap().map.contains_key(&k)
    }
    pub(super) fn get(&mut self, k: u64) -> Option<Data> {
        if let Some(d) = self.big.lock().unwrap().get(k) {
            return Some(d);
        }
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(&k).map(|e| {
            e.used = t;
            e.data.clone()
        })
    }
    /// Keep `data` under a name. `owner`: the file output or box it comes from, which a scan or
    /// spectrum image is kept for as long as it is in the graph.
    pub(super) fn put(&mut self, k: u64, data: Data, owner: BoxId) {
        if Big::takes(&data) {
            self.big.lock().unwrap().put(k, data, owner);
            return;
        }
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

/// What a scan or spectrum image kept takes, and the number that says whether two are the same
/// data.
fn weight(d: &Data) -> Option<(usize, u64)> {
    match d {
        Data::FourD(s) => Some((Arc::as_ptr(&s.held) as *const u8 as usize, s.held.held_bytes() + s.full.as_ref().map_or(0, |f| f.held_bytes()))),
        Data::SpectrumImage(s) => Some((Arc::as_ptr(s) as *const u8 as usize, s.memory_bytes() as u64)),
        _ => None,
    }
}

/// Let go of something big on another thread: freeing gigabytes takes a moment.
fn drop_later<T: Send + 'static>(x: T) {
    std::thread::spawn(move || drop(x));
}

struct BigEntry {
    data: Data,
    owner: BoxId,
}

/// The second store, for 4D scans and spectrum images: each is kept for as long as the box or
/// file output that made it is in the graph, and nothing is let go to make room.
#[derive(Default)]
pub(super) struct Big {
    map: HashMap<u64, BigEntry>,
}

impl Big {
    /// Whether this kind of data is kept here.
    pub(super) fn takes(d: &Data) -> bool {
        weight(d).is_some()
    }
    fn get(&self, k: u64) -> Option<Data> {
        self.map.get(&k).map(|e| e.data.clone())
    }
    fn put(&mut self, k: u64, data: Data, owner: BoxId) {
        if let Some(old) = self.map.insert(k, BigEntry { data, owner }) {
            drop_later(old);
        }
    }
    /// What is kept takes this much: data under two names counts once.
    pub(super) fn bytes(&self) -> u64 {
        let mut seen = Vec::new();
        let mut sum = 0;
        for e in self.map.values() {
            if let Some((at, b)) = weight(&e.data) {
                if !seen.contains(&at) {
                    seen.push(at);
                    sum += b;
                }
            }
        }
        sum
    }
    /// Let go of every entry whose owner is not in the request's graph.
    pub(super) fn sweep(&mut self, req: &Req) {
        let gone: Vec<u64> = self.map.iter().filter(|(_, e)| req.graph.node(e.owner).is_none()).map(|(k, _)| *k).collect();
        let dropped: Vec<BigEntry> = gone.iter().filter_map(|k| self.map.remove(k)).collect();
        if !dropped.is_empty() {
            drop_later(dropped);
        }
    }
}

/// The computer's free and total memory, as the store asks for them.
type Memory = Box<dyn Fn() -> (Option<u64>, Option<u64>) + Send + Sync>;

/// A run of a box that runs on Run.
pub(super) struct RunJob {
    /// The file outputs behind the box when it was started: file, output and frame.
    pub(super) home: Vec<(u64, String, usize)>,
    /// The box's name without its run when it was started ([`Names::base`]): its settings and
    /// what was wired into it.
    pub(super) key: u64,
    /// The box's settings that only change how its result is read out, as they were when it started ([`readout_hash`]).
    pub(super) read: u64,
    /// Started again for those settings, from what the box kept: until it hands something over, its outputs are being made.
    pub(super) again: bool,
    pub(super) stop: Arc<AtomicBool>,
    pub(super) running: bool,
    /// Waiting for its turn: not started yet.
    pub(super) queued: bool,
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
    /// What the box is called, for the list of work going on.
    pub(super) label: String,
}

/// A run of a box that runs in the background.
pub(super) struct BgJob {
    /// The box's name without its run when it was started ([`Names::base`]).
    pub(super) key: u64,
    pub(super) label: String,
    pub(super) stop: Arc<AtomicBool>,
    pub(super) running: bool,
    /// Waiting for its turn, or for its inputs: not started yet.
    pub(super) queued: bool,
    /// Stopped because its name changed, not by the user.
    pub(super) replaced: bool,
    /// Ended because the user stopped it: not started again until its name changes.
    pub(super) stopped: bool,
    /// The latest of each output it has made for this name, by the output's key.
    pub(super) latest: Vec<(String, Data)>,
    pub(super) complete: bool,
    /// Identifies `latest`: never the same for two results.
    pub(super) revision: u64,
    /// The last finished result under an earlier name, with its number: what stands in until
    /// this name has a result.
    pub(super) last: Option<Standing>,
    pub(super) report: Arc<Mutex<SlowReport>>,
    pub(super) progress: Arc<AtomicU32>,
    pub(super) stage: Arc<Mutex<Option<String>>>,
    pub(super) error: Option<String>,
    pub(super) started: Instant,
}

/// What a run in the background has made, with its number.
pub(super) type Standing = (Vec<(String, Data)>, u64);

impl BgJob {
    /// What stands in for a name that has no result yet: this run's finished result, else the one
    /// before it.
    pub(super) fn stand(&self) -> Option<Standing> {
        if !self.latest.is_empty() && self.complete {
            return Some((self.latest.clone(), self.revision));
        }
        self.last.clone()
    }
    /// The number of what stands in, or 0.
    pub(super) fn stand_revision(&self) -> u64 {
        if !self.latest.is_empty() && self.complete { self.revision } else { self.last.as_ref().map_or(0, |l| l.1) }
    }
}

/// What the engine needs to start a run in the background, made where a walk meets the box.
pub(super) struct BgStart {
    pub(super) req: Arc<Req>,
    pub(super) id: BoxId,
    pub(super) frame: usize,
    pub(super) flag: Arc<AtomicBool>,
    pub(super) report: Arc<Mutex<SlowReport>>,
    pub(super) progress: Arc<AtomicU32>,
    pub(super) stage: Arc<Mutex<Option<String>>>,
    pub(super) label: String,
}

/// How a walk starts a run in the background.
pub(super) type Starter = Box<dyn Fn(BgStart) + Send + Sync>;

/// A read of a file's scan or spectrum image in the background, by the name of the file output.
pub(super) struct ReadJob {
    /// The file output's box: it keeps what is read for as long as it is in the graph.
    pub(super) owner: BoxId,
    pub(super) file: FileId,
    pub(super) output: String,
    pub(super) read: Arc<Read>,
    pub(super) running: bool,
    /// Ended because the user stopped it: not started again until it is run.
    pub(super) stopped: bool,
    pub(super) error: Option<String>,
    pub(super) started: Instant,
    /// A scan's totals so far, as an image of the scan.
    pub(super) totals: Option<Image>,
}

/// What the engine needs to start a read, made where a walk meets the file output.
pub(super) struct ReadStart {
    pub(super) req: Arc<Req>,
    pub(super) name: u64,
    pub(super) owner: BoxId,
    pub(super) file: FileId,
    pub(super) output: String,
    pub(super) kind: DataKind,
    pub(super) read: Arc<Read>,
    /// The scan's rows and columns and its step, for the picture of the totals.
    pub(super) scan: [usize; 2],
    pub(super) step: Option<(f64, String)>,
}

/// How a walk starts a read.
pub(super) type ReadStarter = Box<dyn Fn(ReadStart) + Send + Sync>;

/// Enter a new run of a box in the table, in place of any before it, and say what to start.
/// `last` is what stands in for the name until it has a result.
pub(super) fn begin_bg(bg: &mut HashMap<BoxId, BgJob>, req: &Arc<Req>, id: BoxId, label: String, frame: usize, key: u64, last: Option<Standing>) -> BgStart {
    let (flag, report, progress, stage) = (Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new(SlowReport::default())), Arc::new(AtomicU32::new(0)), Arc::new(Mutex::new(None)));
    let job = BgJob {
        key,
        label: label.clone(),
        stop: flag.clone(),
        running: true,
        queued: true,
        replaced: false,
        stopped: false,
        latest: Vec::new(),
        complete: false,
        revision: 0,
        last,
        report: report.clone(),
        progress: progress.clone(),
        stage: stage.clone(),
        error: None,
        started: Instant::now(),
    };
    if let Some(old) = bg.insert(id, job) {
        drop_later(old);
    }
    BgStart { req: req.clone(), id, frame, flag, report, progress, stage, label }
}

#[derive(Default)]
pub(super) struct St {
    pub(super) req: Option<Arc<Req>>,
    pub(super) dirty: bool,
    pub(super) settled: bool,
    pub(super) quit: bool,
    pub(super) start: Vec<BoxId>,
}

/// The small pictures' request and the thread that makes them.
#[derive(Default)]
pub(super) struct SmallSt {
    pub(super) req: Option<Arc<Req>>,
    pub(super) dirty: bool,
    pub(super) quit: bool,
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
    /// Runs of boxes that run in the background, by box.
    pub(super) bg: Mutex<HashMap<BoxId, BgJob>>,
    /// Starts a run in the background: set by the engine; a store without one has none.
    pub(super) starter: OnceLock<Starter>,
    /// Reads of files' scans and spectrum images in the background, by the file output's name.
    pub(super) reads: Mutex<HashMap<u64, ReadJob>>,
    /// Starts a read: set by the engine; a store without one reads where the walk meets the file.
    pub(super) read_starter: OnceLock<ReadStarter>,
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
    /// 4D scans and spectrum images, kept for as long as their owner is in the graph.
    pub(super) big: Arc<Mutex<Big>>,
    /// What each box keeps for itself, by box.
    pub(super) slots: Mutex<HashMap<BoxId, Arc<Slot>>>,
    /// The computer's free and total memory: swapped in the tests.
    pub(super) memory: Mutex<Memory>,
}

impl Store {
    pub(super) fn new(budget: usize) -> Store {
        let big = Arc::new(Mutex::new(Big::default()));
        Store {
            cache: Mutex::new(Cache { budget, big: big.clone(), ..Default::default() }),
            big,
            slots: Mutex::new(HashMap::new()),
            memory: Mutex::new(Box::new(|| (crate::memory_free(0), crate::memory_total()))),
            errs: Mutex::new(HashMap::new()),
            notes: Mutex::new(HashMap::new()),
            failed: Mutex::new(HashMap::new()),
            jobs: Mutex::new(HashMap::new()),
            bg: Mutex::new(HashMap::new()),
            starter: OnceLock::new(),
            reads: Mutex::new(HashMap::new()),
            read_starter: OnceLock::new(),
            progress: AtomicU32::new(0),
            stack_at: AtomicU32::new(0),
            stack_of: AtomicU32::new(1),
            rates: Mutex::new(HashMap::new()),
            timing: Mutex::new(None),
        }
    }
}

impl Store {
    /// The box's own slot, made when first asked for.
    pub(super) fn slot(&self, id: BoxId) -> Arc<Slot> {
        self.slots.lock().unwrap().entry(id).or_default().clone()
    }

    /// Let go of what is kept for boxes and file outputs that are not in the request's graph.
    pub(super) fn sweep(&self, req: &Req) {
        self.sweep_reads(req);
        self.big.lock().unwrap().sweep(req);
        let mut slots = self.slots.lock().unwrap();
        let gone: Vec<BoxId> = slots.keys().filter(|id| req.graph.node(**id).is_none()).copied().collect();
        let dropped: Vec<Arc<Slot>> = gone.iter().filter_map(|id| slots.remove(id)).collect();
        drop(slots);
        if !dropped.is_empty() {
            drop_later(dropped);
        }
    }

    /// Stop and forget the reads for file outputs that are not in the request's graph.
    pub(super) fn sweep_reads(&self, req: &Req) {
        let mut reads = self.reads.lock().unwrap();
        let gone: Vec<u64> = reads.iter().filter(|(_, j)| req.graph.node(j.owner).is_none()).map(|(k, _)| *k).collect();
        let dropped: Vec<ReadJob> = gone.iter().filter_map(|k| reads.remove(k)).collect();
        drop(reads);
        for j in &dropped {
            j.read.flag().store(true, Ordering::Relaxed);
        }
        if !dropped.is_empty() {
            drop_later(dropped);
        }
    }

    /// Let a file's reads that ended without a result be started again.
    pub(super) fn restart_reads(&self, owner: BoxId) {
        self.reads.lock().unwrap().retain(|_, j| j.owner != owner || j.running);
    }

    /// Stop and forget the runs in the background of boxes that are not in the request's graph.
    pub(super) fn sweep_bg(&self, req: &Req) {
        let mut bg = self.bg.lock().unwrap();
        let gone: Vec<BoxId> = bg.keys().filter(|id| req.graph.node(**id).is_none()).copied().collect();
        let dropped: Vec<BgJob> = gone.iter().filter_map(|id| bg.remove(id)).collect();
        drop(bg);
        for j in &dropped {
            j.stop.store(true, Ordering::Relaxed);
        }
        if !dropped.is_empty() {
            drop_later(dropped);
        }
    }

    /// How far every box that runs on Run or in the background has got.
    pub(super) fn ran(&self) -> HashMap<BoxId, Ran> {
        let mut all = snapshot(&self.jobs.lock().unwrap());
        for (id, j) in self.bg.lock().unwrap().iter() {
            let revision = if j.latest.is_empty() { 0 } else { j.revision };
            all.insert(*id, Ran { key: j.key, revision, complete: j.complete && revision != 0, stand: j.stand_revision(), failed: j.error.is_some(), running: j.running });
        }
        all
    }

    /// Bytes of scans and spectrum images kept, and of what boxes keep for themselves.
    pub(super) fn big_bytes(&self) -> u64 {
        self.big.lock().unwrap().bytes() + self.slots.lock().unwrap().values().map(|s| s.bytes()).sum::<u64>()
    }

    /// Let go of all of it.
    pub(super) fn forget_big(&self) {
        let gone = std::mem::take(&mut *self.bg.lock().unwrap());
        for j in gone.values() {
            j.stop.store(true, Ordering::Relaxed);
        }
        let reads = std::mem::take(&mut *self.reads.lock().unwrap());
        for j in reads.values() {
            j.read.flag().store(true, Ordering::Relaxed);
        }
        drop_later(reads);
        let old = std::mem::take(&mut *self.big.lock().unwrap());
        let slots = std::mem::take(&mut *self.slots.lock().unwrap());
        drop_later((old, slots, gone));
    }

    pub(super) fn forget_slot(&self, id: BoxId) {
        let slot = self.slots.lock().unwrap().remove(&id);
        drop_later(slot);
    }

    /// Whether `need` more bytes fit in memory with an eighth of it (at least 2 GB) left over.
    pub(super) fn fits(&self, need: u64) -> bool {
        let (free, total) = (self.memory.lock().unwrap())();
        let Some(free) = free else { return true };
        let reserve = (total.unwrap_or(0) / 8).max(2 << 30);
        need <= free.saturating_sub(reserve)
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
    /// What was last published, so that a read's progress can go out again beside it. Locked
    /// only while `out` is.
    pub(super) last: Mutex<Option<(Arc<Req>, Sent, u64)>>,
    /// A box is running at full size: the bar shows.
    pub(super) busy_full: AtomicBool,
    /// The picture's worker has a request in hand.
    pub(super) picture_busy: AtomicBool,
    /// The small pictures' request, and the thread that makes them (it waits on `small_cv`).
    pub(super) small: Mutex<SmallSt>,
    pub(super) small_cv: Condvar,
    /// Counts the small request's changes: older work stops.
    pub(super) small_gen: Arc<AtomicU64>,
    /// The small pictures made so far for the request, each with the name of the full result it
    /// is of.
    pub(super) small_out: Mutex<Option<Vec<(OutRef, u64, Image)>>>,
    /// The same for the outputs that are colour pictures.
    pub(super) small_colour_out: Mutex<Option<Vec<(OutRef, u64, Arc<Rgba>)>>>,
    /// The engine's own threads, if it was given a number; else the picture lane works.
    pub(super) pool: Option<rayon::ThreadPool>,
    /// Gives runs their turns, one at a time.
    pub(super) queue: Arc<crate::lanes::Queue>,
    pub(super) wake: Box<dyn Fn() + Send + Sync>,
    /// The display statistics and shrunk copy last made for a few images (`stats_of`).
    pub(super) sides: Mutex<Vec<Arc<SideStats>>>,
}

impl Shared {
    /// Run `f` on the engine's threads and wait for it.
    pub(super) fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(p) => p.install(f),
            None => crate::lanes::install(crate::lanes::Lane::Picture, f),
        }
    }

    /// As [`Shared::install`], for a heavy job that holds its turn: in the heavy lane.
    pub(super) fn install_heavy<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(p) => p.install(f),
            None => crate::lanes::install(crate::lanes::Lane::Heavy, f),
        }
    }

    /// As [`Shared::install`], for work nobody is waiting for: in the idle lane.
    pub(super) fn install_idle<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(p) => p.install(f),
            None => crate::lanes::install(crate::lanes::Lane::Idle, f),
        }
    }

    /// The picture's worker is working, or has a request waiting.
    pub(super) fn picture_waits(&self) -> bool {
        self.picture_busy.load(Ordering::Relaxed) || self.m.lock().unwrap().dirty
    }

    /// What the small pictures' request asks for now: each output and its frame.
    pub(super) fn small_wanted(&self) -> Vec<(OutRef, usize)> {
        self.small.lock().unwrap().req.as_ref().map(|r| r.small.iter().map(|(o, f, _)| (o.clone(), *f)).collect()).unwrap_or_default()
    }

    /// Run `f` on one of the engine's threads without waiting.
    pub(super) fn spawn(&self, f: impl FnOnce() + Send + 'static) {
        match &self.pool {
            Some(p) => p.spawn(f),
            None => crate::lanes::spawn(crate::lanes::Lane::Picture, f),
        }
    }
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

#[cfg(test)]
mod big_tests {
    use super::*;
    use crate::fourd::{Held, Microscope};
    use crate::graph::Scan;
    use crate::filters::Params;

    /// A Merlin file of 4 x 4 patterns of 8 x 8.
    fn cube() -> Arc<crate::fourd::Cube> {
        let dir = std::env::temp_dir().join(format!("stem_store_{}_{}", std::process::id(), BoxId::fresh().0));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scan.mib");
        let mut bytes = Vec::new();
        for f in 0..16u32 {
            let mut h = format!("MQ1,{:06},00064,01,0008,0008,U16,   1x1", f + 1).into_bytes();
            h.resize(64, b' ');
            bytes.extend(h);
            for p in 0..64u32 {
                bytes.extend(((f + p) as u16).to_be_bytes());
            }
        }
        std::fs::write(&path, bytes).unwrap();
        Arc::new(crate::fourd::open(&path).unwrap())
    }

    fn scan(cube: &Arc<crate::fourd::Cube>, size: usize) -> Data {
        let held = Held::rank([4, 4], [8, 8], 1, vec![0.0; size], vec![vec![0.0; size]], vec![vec![0.0; 16]]);
        Data::FourD(Scan { held: Arc::new(held), full: None, left_out: None, left_out_full: None, cross: None, cube: cube.clone(), microscope: Arc::new(Microscope::default()) })
    }

    fn image(side: usize) -> Data {
        Data::Image(Image { data: vec![1.0; side * side].into(), w: side, h: side, frames: 1, part: Part::whole(side, side, 1), info: Arc::new(ImageInfo::default()), values: Values::counts() })
    }

    struct NoFiles;
    impl Files for NoFiles {
        fn outputs(&self, _: &FileId) -> Vec<(OutputDef, Shape)> {
            Vec::new()
        }
        fn image(&self, _: &FileId, _: &str, _: usize) -> Result<Plane, String> {
            Err("none".into())
        }
    }

    /// A request whose graph has file boxes with these numbers.
    fn req_with(ids: &[BoxId]) -> Req {
        let mut graph = Graph::default();
        for id in ids {
            let mut n = Node::new(What::File(FileSpec::Follow), Params::default());
            n.id = *id;
            graph.add(n);
        }
        Req::new(Request { graph: Arc::new(graph), files: Arc::new(NoFiles), following: None, pictures: Vec::new(), settled: false })
    }

    #[test]
    fn a_scan_stays_while_images_far_over_the_budget_go_through() {
        let store = Store::new(1 << 20);
        let (cube, owner) = (cube(), BoxId::fresh());
        let s = scan(&cube, 64);
        store.cache.lock().unwrap().put(1, s.clone(), owner);
        // Five times the budget of images, each put as the newest.
        for k in 0..20u64 {
            store.cache.lock().unwrap().put(100 + k, image(256), owner);
        }
        let mut c = store.cache.lock().unwrap();
        assert!(c.bytes <= 1 << 20 && c.map.len() < 20, "the images were not let go");
        assert!(c.has(1));
        let Some(Data::FourD(got)) = c.get(1) else { panic!("the scan was dropped") };
        let Data::FourD(put) = &s else { unreachable!() };
        assert!(Arc::ptr_eq(&got.held, &put.held));
        assert!(c.get(119).is_some() && c.get(100).is_none());
    }

    #[test]
    fn data_under_two_names_is_counted_once() {
        let store = Store::new(1 << 20);
        let (cube, owner) = (cube(), BoxId::fresh());
        let s = scan(&cube, 64);
        let Data::FourD(inner) = &s else { unreachable!() };
        let one = inner.held.held_bytes();
        assert!(one > 0);
        store.cache.lock().unwrap().put(1, s.clone(), owner);
        store.cache.lock().unwrap().put(2, s.clone(), owner);
        assert_eq!(store.big_bytes(), one);
        store.cache.lock().unwrap().put(3, scan(&cube, 64), owner);
        assert_eq!(store.big_bytes(), 2 * one);
        // What a box keeps is counted too.
        store.slot(owner).put(1000, 5u8);
        assert_eq!(store.big_bytes(), 2 * one + 1000);
    }

    #[test]
    fn a_sweep_lets_go_of_what_belongs_to_a_box_that_left_the_graph() {
        let store = Store::new(1 << 20);
        let (cube, stays, leaves) = (cube(), BoxId::fresh(), BoxId::fresh());
        {
            let mut c = store.cache.lock().unwrap();
            // The box still there, under an old name and a new one; one that is gone.
            c.put(1, scan(&cube, 64), stays);
            c.put(2, scan(&cube, 64), stays);
            c.put(3, scan(&cube, 64), leaves);
        }
        store.slot(stays).put(10, 1u32);
        store.slot(leaves).put(10, 2u32);
        store.sweep(&req_with(&[stays]));
        let c = store.cache.lock().unwrap();
        assert!(c.has(1) && c.has(2) && !c.has(3));
        drop(c);
        assert_eq!(store.slot(stays).get::<u32>().as_deref(), Some(&1));
        assert!(store.slot(leaves).get::<u32>().is_none());
        assert_eq!(store.slots.lock().unwrap().len(), 2, "the slot of a box that is gone was asked for again, so it is a new one");
        store.sweep(&req_with(&[]));
        assert!(store.cache.lock().unwrap().map.is_empty() && store.big.lock().unwrap().bytes() == 0);
        assert!(store.slots.lock().unwrap().is_empty());
    }

    #[test]
    fn a_slot_keeps_its_value_by_type_until_cleared() {
        let slot = Slot::default();
        assert!(slot.get::<String>().is_none());
        slot.put(7, String::from("last"));
        assert_eq!(slot.get::<String>().as_deref().map(String::as_str), Some("last"));
        assert!(slot.get::<u32>().is_none());
        assert_eq!(slot.bytes(), 7);
        slot.put(3, 9u32);
        assert!(slot.get::<String>().is_none() && slot.bytes() == 3);
        slot.clear();
        assert!(slot.get::<u32>().is_none() && slot.bytes() == 0);
    }

    #[test]
    fn a_job_fits_when_it_leaves_an_eighth_of_memory_and_at_least_2_gb() {
        const GB: u64 = 1 << 30;
        let store = Store::new(1 << 20);
        let set = |free: Option<u64>, total: Option<u64>| *store.memory.lock().unwrap() = Box::new(move || (free, total));
        // 64 GB: an eighth is 8 GB kept back.
        set(Some(20 * GB), Some(64 * GB));
        assert!(store.fits(12 * GB) && !store.fits(12 * GB + 1));
        // 8 GB: an eighth is 1 GB, so 2 GB is kept back.
        set(Some(5 * GB), Some(8 * GB));
        assert!(store.fits(3 * GB) && !store.fits(3 * GB + 1));
        // Less free than the reserve: nothing fits but nothing.
        set(Some(GB), Some(8 * GB));
        assert!(store.fits(0) && !store.fits(1));
        // The system doesn't say: it is not refused.
        set(None, None);
        assert!(store.fits(100 * GB));
    }
}
