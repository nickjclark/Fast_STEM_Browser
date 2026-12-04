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

#[cfg(test)]
mod tests {
    use super::*;

    fn ticket(file: Option<u64>, quick: bool, bulk: bool, label: &str) -> Ticket {
        Ticket { file, quick, bulk, beside: false, label: label.into(), stop: crate::task::Stop::never() }
    }

    /// Waits until `n` tickets wait.
    fn waiting(q: &Queue, n: usize) {
        let t = std::time::Instant::now();
        while q.state().1.len() != n {
            assert!(t.elapsed() < std::time::Duration::from_secs(60), "gave up waiting for {n} waiting");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn the_queue_goes_front_file_then_single_then_quick_then_arrival() {
        let q = Queue::new();
        let first = q.enter(ticket(Some(1), false, false, "held")).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let mut threads = Vec::new();
        // Arrival order: a bulk, a long, a quick, one on the front file (2), a later long.
        let specs = [(Some(1), false, true, "bulk"), (Some(1), false, false, "long"), (Some(1), true, false, "quick"), (Some(2), false, false, "front"), (Some(1), false, false, "later")];
        q.set_front(Some(2));
        for (n, (f, quick, bulk, label)) in specs.into_iter().enumerate() {
            let (q2, tx) = (q.clone(), tx.clone());
            threads.push(std::thread::spawn(move || {
                let turn = q2.enter(ticket(f, quick, bulk, label)).unwrap();
                tx.send(label).unwrap();
                drop(turn);
            }));
            waiting(&q, n + 1);
        }
        // The turn held is not taken back, whoever arrives.
        assert_eq!(q.state().0.unwrap().label, "held");
        assert!(rx.try_recv().is_err());
        drop(first);
        let order: Vec<&str> = (0..5).map(|_| rx.recv_timeout(std::time::Duration::from_secs(60)).unwrap()).collect();
        assert_eq!(order, ["front", "quick", "long", "later", "bulk"]);
        for t in threads {
            t.join().unwrap();
        }
        assert!(!q.busy());
    }

    #[test]
    fn a_stale_ticket_leaves_and_the_state_names_who_holds_and_waits() {
        let q = Queue::new();
        let turn = q.enter(ticket(Some(7), false, false, "one")).unwrap();
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let q2 = q.clone();
        let f2 = flag.clone();
        let t = std::thread::spawn(move || q2.enter(Ticket { stop: crate::task::Stop::flag(f2), ..ticket(Some(8), false, false, "two") }).is_err());
        waiting(&q, 1);
        assert_eq!(q.state(), (Some(Info { label: "one".into(), file: Some(7) }), vec![Info { label: "two".into(), file: Some(8) }]));
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(t.join().unwrap());
        assert!(q.state().1.is_empty());
        drop(turn);
        assert!(!q.busy());
    }

    #[test]
    fn a_ticket_that_may_run_beside_does_not_wait_for_the_turn() {
        let q = Queue::new();
        let _turn = q.enter(ticket(None, false, false, "held")).unwrap();
        let t = q.enter(Ticket { beside: true, ..ticket(None, true, false, "beside") }).unwrap();
        assert_eq!(q.state().0.unwrap().label, "held");
        drop(t);
        assert_eq!(q.state().0.unwrap().label, "held");
    }

    #[test]
    fn what_is_said_of_the_threads_used_names_both_numbers() {
        // Never initialised in these tests: no number given, nothing said.
        assert_eq!(using(), None);
        assert!(!confined());
    }

    #[test]
    fn without_a_number_a_lane_is_the_machine_less_two_and_at_least_two() {
        assert_eq!(size(None, 32), 30);
        assert_eq!(size(None, 4), 2);
        assert_eq!(size(None, 2), 2);
        assert_eq!(size(None, 1), 2);
    }

    #[test]
    fn a_number_given_is_the_lane_s_size_whatever_the_machine() {
        for machine in [32, 4, 2, 1] {
            assert_eq!(size(Some(4), machine), 4);
            assert_eq!(size(Some(2), machine), 2);
            assert_eq!(size(Some(1), machine), 1);
        }
    }

    #[test]
    fn never_initialised_the_cores_are_the_machine_s() {
        assert_eq!(limited(), None);
        assert_eq!(cores(), machine());
        for lane in [Lane::Picture, Lane::Heavy, Lane::Idle] {
            assert_eq!(threads(lane), size(None, machine()));
        }
    }

    #[test]
    fn work_handed_to_a_lane_runs_on_its_threads_at_its_priority() {
        for (lane, name, level) in [(Lane::Picture, "picture-", 1), (Lane::Heavy, "heavy-", 2), (Lane::Idle, "idle-", 2)] {
            let (n, l) = install(lane, || (std::thread::current().name().unwrap_or("").to_string(), crate::priority_level()));
            assert!(n.starts_with(name), "{n}");
            assert_eq!(l, level);
            let (tx, rx) = std::sync::mpsc::channel();
            spawn(lane, move || tx.send(std::thread::current().name().unwrap_or("").to_string()).unwrap());
            assert!(rx.recv_timeout(std::time::Duration::from_secs(120)).unwrap().starts_with(name));
        }
    }
}
