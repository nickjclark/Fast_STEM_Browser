//! Progress reporting and cancelling for a running save.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::SaveError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Pixel data is being written; `done` and `total` count its bytes.
    Writing,
    /// All pixels are written; the file is being completed and moved into place.
    Finishing,
    Done,
}

#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
    pub stage: Stage,
}

impl Progress {
    pub fn fraction(&self) -> f64 {
        if self.total == 0 { 1.0 } else { self.done as f64 / self.total as f64 }
    }
}

/// Handle shared between the thread saving and whoever watches or cancels it.
#[derive(Clone, Default)]
pub struct Job {
    cancel: Arc<AtomicBool>,
    on_progress: Option<Arc<dyn Fn(Progress) + Send + Sync>>,
}

impl Job {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_progress(f: impl Fn(Progress) + Send + Sync + 'static) -> Self {
        Job { cancel: Arc::default(), on_progress: Some(Arc::new(f)) }
    }
    /// Ask the save to stop. It removes its temporary file and returns [`SaveError::Cancelled`].
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    pub(crate) fn check(&self) -> Result<(), SaveError> {
        if self.is_cancelled() { Err(SaveError::Cancelled) } else { Ok(()) }
    }
    pub(crate) fn report(&self, done: u64, total: u64, stage: Stage) {
        if let Some(f) = &self.on_progress {
            f(Progress { done, total, stage });
        }
    }
}
