//! The number of threads the program may use, and the three lanes work runs in.
//!
//! `--threads N` is kept here once, at the start. Every place that sizes a group of threads asks
//! this module, so the one number means the same everywhere. A lane is a pool of threads for one
//! kind of work: the picture being looked at, heavy work the user asked for, and work nobody is
//! waiting for.

use std::sync::OnceLock;

static GIVEN: OnceLock<Option<usize>> = OnceLock::new();

/// Keep the number of threads given on the command line and build rayon's global pool with
/// `cores()` threads. Called once, first thing; later calls change nothing.
pub fn init(threads: Option<usize>) {
    let threads = threads.map(|n| n.max(1));
    let _ = GIVEN.set(threads);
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

#[cfg(test)]
mod tests {
    use super::*;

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
