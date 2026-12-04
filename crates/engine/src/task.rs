//! Work on a background thread that the window polls for each frame: started with
//! [`Task::spawn`], asked with [`Task::poll`], stopped with [`Task::stop`] or by being dropped.
//! The work is given a [`Cx`], through which it sees whether it has been stopped and says how far
//! it has got. When the work ends, `wake` is called (the window asks for a new frame there), so
//! the window finds the result at its next poll.
//!
//! ```
//! use fsb_engine::task::{Poll, Task};
//! let mut t = Task::spawn(|| {}, |cx| {
//!     cx.report(0.5, "Adding");
//!     if cx.stopped() { return None; }
//!     Some(2 + 2)
//! });
//! loop {
//!     match t.poll() {
//!         Poll::Done(r) => { assert_eq!(r, Some(4)); break; }
//!         Poll::Running => std::thread::yield_now(),
//!         Poll::Lost => panic!("the work panicked"),
//!     }
//! }
//! ```

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};

/// The work was overtaken by a newer request, or stopped by the user.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cancelled;

/// Checked by long work between steps (a filter between rows, 4D work between scan lines): true
/// once its result is no longer wanted, because a newer request overtook it or it was stopped.
#[derive(Clone)]
pub struct Stop {
    gen_now: Option<Arc<AtomicU64>>,
    mine: u64,
    flag: Option<Arc<AtomicBool>>,
}

impl Stop {
    pub fn never() -> Self {
        Stop { gen_now: None, mine: 0, flag: None }
    }
    pub(crate) fn generation(g: Arc<AtomicU64>, mine: u64) -> Self {
        Stop { gen_now: Some(g), mine, flag: None }
    }
    pub fn flag(f: Arc<AtomicBool>) -> Self {
        Stop { gen_now: None, mine: 0, flag: Some(f) }
    }
    #[inline]
    pub fn stale(&self) -> bool {
        self.gen_now.as_ref().is_some_and(|g| g.load(Ordering::Relaxed) != self.mine) || self.flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
    }
    #[inline]
    pub fn check(&self) -> Result<(), Cancelled> {
        if self.stale() { Err(Cancelled) } else { Ok(()) }
    }
}

/// How far a background job has got: a fraction and what it is doing.
#[derive(Default)]
pub struct Progress {
    frac: AtomicU32,
    what: Mutex<String>,
}

impl Progress {
    pub fn new() -> Arc<Progress> {
        Arc::new(Progress::default())
    }

    /// The fraction done (0 to 1) and what it is doing.
    pub fn get(&self) -> (f32, String) {
        (f32::from_bits(self.frac.load(Ordering::Relaxed)), self.what.lock().map(|w| w.clone()).unwrap_or_default())
    }

    /// Set the fraction done (kept within 0 to 1) and what it is doing.
    pub fn set(&self, frac: f32, what: &str) {
        self.frac.store(frac.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        if let Ok(mut w) = self.what.lock() {
            if *w != what {
                *w = what.to_string();
            }
        }
    }
}

/// What the work is given: whether it has been stopped, and where to say how far it has got.
#[derive(Clone)]
pub struct Cx {
    stop: Arc<AtomicBool>,
    progress: Arc<Progress>,
    wake: Arc<dyn Fn() + Send + Sync>,
}

impl Cx {
    /// True once the task has been stopped or dropped.
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// The stop as the filters and the 4D work check it.
    pub fn stop(&self) -> Stop {
        Stop::flag(self.stop.clone())
    }

    /// The stop as a plain flag, for work that takes one.
    pub fn flag(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    /// Say how far the work has got.
    pub fn report(&self, frac: f32, what: &str) {
        self.progress.set(frac, what);
    }

    /// The task's progress, for work that reports through it itself (`fourd::in_background_with`).
    pub fn progress(&self) -> Arc<Progress> {
        self.progress.clone()
    }

    /// Ask the window for a new frame, as is done when the work ends.
    pub fn wake(&self) {
        (self.wake)()
    }

    /// Wake the window the same way when another task, started from inside this work, ends.
    pub fn waker(&self) -> impl Fn() + Send + Sync + 'static {
        let w = self.wake.clone();
        move || w()
    }
}

/// What a poll found.
#[derive(Debug, PartialEq)]
pub enum Poll<T> {
    /// The work ended with this; it is given once.
    Done(T),
    /// Still working.
    Running,
    /// The work ended without a result (it panicked), or its result was already given.
    Lost,
}

/// Work running on a thread of its own. Dropping it stops it (the work sees [`Cx::stopped`]);
/// work that never checks runs to its end, and its result is thrown away.
pub struct Task<T> {
    rx: Option<mpsc::Receiver<T>>,
    cx: Cx,
}

impl<T: Send + 'static> Task<T> {
    /// Start `work` on a new thread; `wake` is called once it has ended.
    pub fn spawn(wake: impl Fn() + Send + Sync + 'static, work: impl FnOnce(&Cx) -> T + Send + 'static) -> Task<T> {
        Self::start(None, wake, work).expect("a thread could not be started")
    }

    /// As [`Task::spawn`], on a thread with this name; an error if the system won't start one.
    pub fn spawn_named(name: &str, wake: impl Fn() + Send + Sync + 'static, work: impl FnOnce(&Cx) -> T + Send + 'static) -> std::io::Result<Task<T>> {
        Self::start(Some(name), wake, work)
    }

    fn start(name: Option<&str>, wake: impl Fn() + Send + Sync + 'static, work: impl FnOnce(&Cx) -> T + Send + 'static) -> std::io::Result<Task<T>> {
        let cx = Cx { stop: Arc::new(AtomicBool::new(false)), progress: Progress::new(), wake: Arc::new(wake) };
        let (tx, rx) = mpsc::channel();
        let c2 = cx.clone();
        let run = move || {
            let r = work(&c2);
            let _ = tx.send(r);
            c2.wake();
        };
        let b = std::thread::Builder::new();
        let b = match name {
            Some(n) => b.name(n.into()),
            None => b,
        };
        b.spawn(run)?;
        Ok(Task { rx: Some(rx), cx })
    }
}

impl<T> Task<T> {
    /// The result, once the work has ended.
    pub fn poll(&mut self) -> Poll<T> {
        let Some(rx) = &self.rx else { return Poll::Lost };
        match rx.try_recv() {
            Ok(r) => {
                self.rx = None;
                Poll::Done(r)
            }
            Err(mpsc::TryRecvError::Empty) => Poll::Running,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.rx = None;
                Poll::Lost
            }
        }
    }

    /// Wait up to `timeout` for the work to end (the program is closing, or a test).
    pub fn wait(&mut self, timeout: std::time::Duration) -> Poll<T> {
        let Some(rx) = &self.rx else { return Poll::Lost };
        match rx.recv_timeout(timeout) {
            Ok(r) => {
                self.rx = None;
                Poll::Done(r)
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Poll::Running,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.rx = None;
                Poll::Lost
            }
        }
    }

    /// Ask the work to stop. It keeps its place until it has ended, so its poll still answers.
    pub fn stop(&self) {
        self.cx.stop.store(true, Ordering::Relaxed);
    }

    /// True once it has been asked to stop.
    pub fn stopping(&self) -> bool {
        self.cx.stopped()
    }

    /// How far it has got, as the work last said: a fraction and what it is doing.
    pub fn progress(&self) -> (f32, String) {
        self.cx.progress.get()
    }

    /// The stop as a plain flag, for whatever else watches it.
    pub fn flag(&self) -> Arc<AtomicBool> {
        self.cx.flag()
    }
}

impl<T> Drop for Task<T> {
    fn drop(&mut self) {
        self.stop();
    }
}

/// How a session's tasks tell the window they have ended (nothing, by default).
#[derive(Clone)]
pub struct Waker(Arc<dyn Fn() + Send + Sync>);

impl Default for Waker {
    fn default() -> Self {
        Waker(Arc::new(|| {}))
    }
}

impl Waker {
    pub fn new(wake: impl Fn() + Send + Sync + 'static) -> Waker {
        Waker(Arc::new(wake))
    }

    /// The wake, for a task to call.
    pub fn get(&self) -> impl Fn() + Send + Sync + 'static {
        let w = self.0.clone();
        move || w()
    }
}

/// One line in a list of work going on: how far (below 0: no fraction to show), what, and its
/// Stop (none for work that stops by itself).
pub struct Bar {
    pub frac: f32,
    pub what: String,
    pub stop: Option<Arc<AtomicBool>>,
}

