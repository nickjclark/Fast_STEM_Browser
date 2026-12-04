//! A rectangle's sum of patterns made again from the full-size patterns once things are still,
//! while the held copy is binned.

use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use fsb_engine::fourd;
use fsb_engine::filters::Stop;
use fsb_engine::task::{Poll, Task};
use fsb_engine::ResultId;

use super::FourDUi;

/// What a full-size result is for: the sum of the patterns at a rectangle of scan positions, from
/// which full-size data.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FullKey {
    pub r: [usize; 4],
    pub data: ResultId,
}

/// A full-size result being made off the window's thread.
pub(super) struct FullJob {
    pub(super) key: FullKey,
    pub(super) task: Task<Result<Vec<f64>, String>>,
}

/// How long nothing must change before results are made again at full size.
pub(super) const SETTLE: Duration = Duration::from_millis(250);

impl FourDUi {
    /// Stop the full-size sum being made: what it is for has changed or gone.
    pub(super) fn stop_full_job(&mut self) {
        self.full_job = None;
    }

    /// The full-size sum for `key`: made off the window's thread by `make` once `key` has been
    /// wanted, with nothing being dragged, for `SETTLE`; `None` until then, or if it was stopped.
    pub(super) fn full_result(&mut self, key: FullKey, ctx: &egui::Context, make: impl FnOnce(Stop) -> Result<Vec<f64>, String> + Send + 'static) -> Option<Arc<Vec<f64>>> {
        if let Some(job) = &mut self.full_job {
            match job.task.poll() {
                Poll::Done(r) => {
                    // Stopped, or failed: not tried again until something changes.
                    self.full_done = Some((job.key.clone(), r.ok().map(Arc::new)));
                    self.full_job = None;
                }
                Poll::Running => ctx.request_repaint_after(Duration::from_millis(50)),
                // It ended without a result: not tried again for this key.
                Poll::Lost => {
                    self.full_done = Some((job.key.clone(), None));
                    self.full_job = None;
                }
            }
        }
        if let Some((k, out)) = &self.full_done {
            if *k == key {
                return out.clone();
            }
        }
        // One for something else is no longer wanted.
        if self.full_job.as_ref().is_some_and(|j| j.key != key) {
            self.full_job = None;
        }
        if self.full_job.is_some() {
            return None;
        }
        let dragging = self.scan_drag.is_some() || self.scan_move.is_some();
        let since = match &self.full_want {
            Some((k, t)) if *k == key && !dragging => *t,
            _ => {
                self.full_want = Some((key, Instant::now()));
                ctx.request_repaint_after(SETTLE);
                return None;
            }
        };
        let wait = SETTLE.saturating_sub(since.elapsed());
        if !wait.is_zero() {
            ctx.request_repaint_after(wait);
            return None;
        }
        let task = Task::spawn(crate::repaint(ctx), move |cx| {
            let st = cx.stop();
            fourd::for_the_view(|| make(st))
        });
        self.full_job = Some(FullJob { key, task });
        None
    }
}
