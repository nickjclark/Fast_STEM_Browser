//! The number of threads the program may use, and the three lanes work runs in.
//!
//! `--threads N` is kept here once, at the start. Every place that sizes a group of threads asks
//! this module, so the one number means the same everywhere. A lane is a pool of threads for one
//! kind of work: the picture being looked at, heavy work the user asked for, and work nobody is
//! waiting for.

use std::sync::{Arc, Condvar, Mutex, OnceLock};

static GIVEN: OnceLock<Option<usize>> = OnceLock::new();
static CONFINED: OnceLock<bool> = OnceLock::new();

/// Keep the number of threads given on the command line and build rayon's global pool with
/// `cores()` threads. When the number is less than the machine's, the whole program is held to
/// that many of the processor's threads where the system allows it (Windows, Linux). Called once,
/// first thing, before any other thread starts; later calls change nothing.
pub fn init(threads: Option<usize>) {
    let threads = threads.map(|n| n.max(1));
    if GIVEN.set(threads).is_ok() {
        let held = threads.is_some_and(|n| n < machine() && machine() <= 64 && confine(n));
        let _ = CONFINED.set(held);
    }
    // An error here only says the pool exists already.
    let _ = rayon::ThreadPoolBuilder::new().num_threads(cores()).build_global();
}

fn machine() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// The number of threads given, else the machine's. Never initialised (tests, the dev tools):
/// the machine's.
pub fn cores() -> usize {
    GIVEN.get().copied().flatten().unwrap_or_else(machine)
}

/// Holds the program, and any program it starts, to the first `n` of the processor's threads.
#[cfg(windows)]
fn confine(n: usize) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessAffinityMask};
    // SAFETY: the current process's own handle, and a mask of the first `n` (below 64) threads.
    unsafe { SetProcessAffinityMask(GetCurrentProcess(), (1usize << n) - 1) != 0 }
}

#[cfg(target_os = "linux")]
fn confine(n: usize) -> bool {
    if n >= libc::CPU_SETSIZE as usize {
        return false;
    }
    // SAFETY: a set of the first `n` threads, given for the calling thread, which the threads it
    // starts after this inherit.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for cpu in 0..n {
            libc::CPU_SET(cpu, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

/// A Mac has no such call: only the lanes' sizes follow the number.
#[cfg(not(any(windows, target_os = "linux")))]
fn confine(_: usize) -> bool {
    false
}

/// What `--verbose` says of the number of threads, if one was given: `Using 4 of 32 threads`.
pub fn using() -> Option<String> {
    let n = limited()?;
    Some(format!("Using {n} of {} threads", machine()))
}

/// The whole program is held to the number of threads given (not only each lane).
pub fn confined() -> bool {
    CONFINED.get().copied().unwrap_or(false)
}

/// The number of threads given, if one was.
pub fn limited() -> Option<usize> {
    GIVEN.get().copied().flatten()
}

/// The three kinds of work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// What the picture on show needs.
    Picture,
    /// Heavy work the user started.
    Heavy,
    /// Work nobody is waiting for.
    Idle,
}

impl Lane {
    fn index(self) -> usize {
        self as usize
    }
    fn name(self) -> &'static str {
        ["picture", "heavy", "idle"][self.index()]
    }
    fn level(self) -> i32 {
        if self == Lane::Picture { 1 } else { 2 }
    }
}

/// A lane's size: the number given, else the machine's less 2, at least 2.
fn size(given: Option<usize>, machine: usize) -> usize {
    given.unwrap_or_else(|| machine.saturating_sub(2).max(2)).max(1)
}

/// How many threads a lane has.
pub fn threads(_lane: Lane) -> usize {
    size(limited(), machine())
}

fn pool(lane: Lane) -> &'static rayon::ThreadPool {
    static POOLS: [OnceLock<rayon::ThreadPool>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    POOLS[lane.index()].get_or_init(|| {
        let (name, level) = (lane.name(), lane.level());
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads(lane))
            .thread_name(move |i| format!("{name}-{i}"))
            .start_handler(move |_| crate::background_priority(level))
            .build()
            .expect("thread pool")
    })
}

/// Run `f` on the lane's threads and wait for it; rayon calls inside it use the lane's threads.
pub fn install<R: Send>(lane: Lane, f: impl FnOnce() -> R + Send) -> R {
    pool(lane).install(f)
}

/// Run `f` on one of the lane's threads without waiting.
pub fn spawn(lane: Lane, f: impl FnOnce() + Send + 'static) {
    pool(lane).spawn(f)
}

/// Who asks for the heavy lane's one turn.
pub struct Ticket {
    /// The file the job is on, if it is on one.
    pub file: Option<u64>,
    /// Short work: goes before long work.
    pub quick: bool,
    /// Work for many files at once (a Batch, an export): gives way to single jobs.
    pub bulk: bool,
    /// May run beside a turn that is held.
    pub beside: bool,
    /// What the job is, for the status line.
    pub label: String,
    /// Stale: the job is no longer wanted, so it leaves the queue.
    pub stop: crate::task::Stop,
}

/// Who holds the turn or waits for it.
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    pub label: String,
    pub file: Option<u64>,
}

struct Waiter {
    id: u64,
    file: Option<u64>,
    quick: bool,
    bulk: bool,
    info: Info,
}

#[derive(Default)]
struct QueueState {
    next: u64,
    front: Option<u64>,
    waiting: Vec<Waiter>,
    held: Option<(u64, Info)>,
}

/// The heavy lane's turns: one job at a time. The front file's job first, then single jobs before
/// bulk ones, quick before long, and in the order they arrived. A turn that is held is never
/// taken back.
#[derive(Default)]
pub struct Queue {
    m: Mutex<QueueState>,
    cv: Condvar,
}

/// The turn: the next job goes in when it is dropped.
pub struct Turn {
    queue: Arc<Queue>,
    id: u64,
    holds: bool,
}

impl Drop for Turn {
    fn drop(&mut self) {
        let mut s = self.queue.m.lock().unwrap();
        if self.holds && s.held.as_ref().is_some_and(|h| h.0 == self.id) {
            s.held = None;
        }
        drop(s);
        self.queue.cv.notify_all();
    }
}

impl Queue {
    pub fn new() -> Arc<Queue> {
        Arc::new(Queue::default())
    }

    /// Blocks the calling thread until this ticket is first and no turn is held. `Cancelled` if
    /// its stop goes stale while it waits.
    pub fn enter(self: &Arc<Self>, t: Ticket) -> Result<Turn, crate::task::Cancelled> {
        let mut s = self.m.lock().unwrap();
        let id = s.next;
        s.next += 1;
        s.waiting.push(Waiter { id, file: t.file, quick: t.quick, bulk: t.bulk, info: Info { label: t.label, file: t.file } });
        self.cv.notify_all();
        loop {
            if t.stop.stale() {
                s.waiting.retain(|w| w.id != id);
                drop(s);
                self.cv.notify_all();
                return Err(crate::task::Cancelled);
            }
            let free = s.held.is_none() || t.beside;
            if free && s.first() == Some(id) {
                let at = s.waiting.iter().position(|w| w.id == id).unwrap();
                let w = s.waiting.remove(at);
                if !t.beside {
                    s.held = Some((id, w.info));
                }
                drop(s);
                self.cv.notify_all();
                return Ok(Turn { queue: self.clone(), id, holds: !t.beside });
            }
            s = self.cv.wait_timeout(s, std::time::Duration::from_millis(50)).unwrap().0;
        }
    }

    /// The file on screen: its jobs go first.
    pub fn set_front(&self, file: Option<u64>) {
        let mut s = self.m.lock().unwrap();
        if s.front != file {
            s.front = file;
            drop(s);
            self.cv.notify_all();
        }
    }

    /// Who has the turn, and who waits, first in line first.
    pub fn state(&self) -> (Option<Info>, Vec<Info>) {
        let s = self.m.lock().unwrap();
        let mut order: Vec<&Waiter> = s.waiting.iter().collect();
        order.sort_by_key(|w| s.rank(w));
        (s.held.as_ref().map(|h| h.1.clone()), order.into_iter().map(|w| w.info.clone()).collect())
    }

    /// The numbers of the tickets that wait, in the order they arrived (a ticket keeps its number, so a test can tell a newer ticket from an older one).
    pub fn waiting_ids(&self) -> Vec<u64> {
        let s = self.m.lock().unwrap();
        s.waiting.iter().map(|w| w.id).collect()
    }

    /// A job holds the turn, or waits for it.
    pub fn busy(&self) -> bool {
        let s = self.m.lock().unwrap();
        s.held.is_some() || !s.waiting.is_empty()
    }
}

impl QueueState {
    fn rank(&self, w: &Waiter) -> (bool, bool, bool, u64) {
        (w.file.is_none() || w.file != self.front, w.bulk, !w.quick, w.id)
    }
    fn first(&self) -> Option<u64> {
        self.waiting.iter().min_by_key(|w| self.rank(w)).map(|w| w.id)
    }
}

