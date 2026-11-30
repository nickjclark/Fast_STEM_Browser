//! Results made again from the full-size patterns once things are still, while the held copy is
//! binned: a detector's image, the centre of mass, a rectangle's sum.

use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use fsb_engine::fourd::{self, com::Com};
use fsb_engine::layers::Stop;
use fsb_engine::task::{Poll, Task};
use fsb_engine::ResultId;

use super::{DetShape, FourDUi};

/// A result made again from the full-size patterns once things are still (`settled`), while
/// the held copy is binned: for what.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum FullKey {
    /// A detector's image: which detector, its shape, the mask (as `RegionFor`), the full-size
    /// data's number.
    Image { active: usize, shape: DetShape, mask: (bool, usize, bool), data: ResultId },
    /// The centre of mass (or DPC, by quadrants) over a detector's area.
    Com { shape: DetShape, quadrants: bool, mask: (bool, usize, bool), data: ResultId },
    /// The sum of the patterns at a rectangle of scan positions.
    Sum { r: [usize; 4], data: ResultId },
}

pub(super) enum FullOut {
    Image(Vec<f32>),
    Com(Com),
    Sum(Vec<f64>),
    /// Stopped: not tried again for the same key.
    Stopped,
}

/// A full-size result being made off the window's thread.
pub(super) struct FullJob {
    pub(super) key: FullKey,
    pub(super) task: Task<Result<FullOut, String>>,
}

/// How long nothing must change before results are made again at full size.
pub(super) const SETTLE: Duration = Duration::from_millis(250);

impl FourDUi {
    /// Stop the full-size result being made: what it is for has changed or gone.
    pub(super) fn stop_full_job(&mut self) {
        for slot in 0..2 {
            self.stop_full_slot(slot);
        }
    }

    /// Stop the full-size result being made in `slot`, if any.
    pub(super) fn stop_full_slot(&mut self, slot: usize) {
        self.full_job[slot] = None;
    }

    /// The full-size result for `key` in `slot` (0 for the image, 1 for the pattern): made, or
    /// made off the window's thread by `make` once `key` has been wanted, with nothing being
    /// dragged, for `SETTLE`; `None` until then, or if it was stopped.
    pub(super) fn full_result(&mut self, slot: usize, key: FullKey, ctx: &egui::Context, make: impl FnOnce(Stop) -> Result<FullOut, String> + Send + 'static) -> Option<Arc<FullOut>> {
        if let Some(job) = &mut self.full_job[slot] {
            match job.task.poll() {
                Poll::Done(r) => {
                    // Stopped, or failed: not tried again until something changes.
                    self.full_done[slot] = Some((job.key.clone(), Arc::new(r.unwrap_or(FullOut::Stopped))));
                    self.full_job[slot] = None;
                }
                Poll::Running => ctx.request_repaint_after(Duration::from_millis(50)),
                // It ended without a result (it failed): not tried again for this key.
                Poll::Lost => {
                    self.full_done[slot] = Some((job.key.clone(), Arc::new(FullOut::Stopped)));
                    self.full_job[slot] = None;
                }
            }
        }
        if let Some((k, out)) = &self.full_done[slot] {
            if *k == key {
                return (!matches!(**out, FullOut::Stopped)).then(|| out.clone());
            }
        }
        // One for something else is no longer wanted.
        if self.full_job[slot].as_ref().is_some_and(|j| j.key != key) {
            self.full_job[slot] = None;
        }
        if self.full_job[slot].is_some() {
            return None;
        }
        let dragging = self.grab.is_some() || self.pat_drag.is_some() || self.scan_drag.is_some();
        let since = match &self.full_want[slot] {
            Some((k, t)) if *k == key && !dragging => *t,
            _ => {
                self.full_want[slot] = Some((key, Instant::now()));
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
        self.full_job[slot] = Some(FullJob { key, task });
        None
    }
}
