//! How far a file's scan or spectrum image has been read, and the way to stop it: what a file
//! is read with ([`Files::scan`], [`Files::spectrum_image`]) and what the engine shows of it
//! while it goes.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::task::Stop;

/// What one read of a file's scan or spectrum image is given: the way to stop it, how far it
/// has got, and for a scan each pattern's total counts so far.
pub struct Read {
    flag: Arc<AtomicBool>,
    /// Patterns read, counting each twice as it is read twice over (held, then packed).
    pub done: AtomicUsize,
    /// Patterns in the scan; 0 for a spectrum image.
    pub total: usize,
    /// The binning the scan is held at, once known; 0 before.
    pub binned: AtomicUsize,
    /// Each pattern's total as `f32` bits, as it comes in. Empty unless the read fills them.
    pub live: Vec<AtomicU32>,
    said: Mutex<(f32, String)>,
}

impl Read {
    /// A read of a scan of `patterns` patterns (0 for a spectrum image), stopped by `flag`.
    pub fn new(flag: Arc<AtomicBool>, patterns: usize) -> Read {
        Read { flag, done: AtomicUsize::new(0), total: patterns, binned: AtomicUsize::new(0), live: (0..patterns).map(|_| AtomicU32::new(0)).collect(), said: Mutex::new((0.0, String::new())) }
    }

    /// What to check to see whether the read is to stop.
    pub fn stop(&self) -> Stop {
        Stop::flag(self.flag.clone())
    }

    /// The flag that stops the read.
    pub fn flag(&self) -> &Arc<AtomicBool> {
        &self.flag
    }

    /// A spectrum image's read says how far it has got (0 to 1) and what it is doing.
    pub fn say(&self, frac: f32, what: &str) {
        *self.said.lock().unwrap() = (frac, what.to_string());
    }

    /// How far the read has got (0 to 1) and what to say it is doing.
    pub fn state(&self) -> (f32, String) {
        if self.total > 0 {
            let done = self.done.load(Ordering::Relaxed);
            return (done as f32 / (2 * self.total) as f32, crate::fourd::read::read_label(done, self.total, self.binned.load(Ordering::Relaxed)));
        }
        self.said.lock().unwrap().clone()
    }

    /// Each pattern's total so far, once any has been read.
    pub fn totals(&self) -> Option<Vec<f32>> {
        (!self.live.is_empty() && self.done.load(Ordering::Relaxed) > 0).then(|| self.live.iter().map(|v| f32::from_bits(v.load(Ordering::Relaxed))).collect())
    }
}
