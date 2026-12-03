//! The curves the spectrum pane shows for a spectrum image on the graph: the whole image's sum, a
//! rectangle's, one position's. Sums are made off the window's thread; one position is read where
//! the pointer is.

use std::sync::{Arc, Weak};
use std::time::Duration;

use super::session::{Curve, limit, with_control};
use super::{EelsSignal, Rect};
use crate::lanes::Lane;
use crate::task::{Poll, Task};

/// The curves made for one spectrum image. Given another spectrum image, they start again.
#[derive(Default)]
pub struct Picks {
    of: Weak<EelsSignal>,
    total: Option<Curve>,
    total_job: Option<Task<Result<Vec<f64>, String>>>,
    sum: Option<(Rect, Curve)>,
    sum_job: Option<(Rect, Task<Result<Vec<f64>, String>>)>,
    point: Option<([usize; 2], Curve)>,
    /// The last thing that went wrong, until it is cleared.
    pub error: Option<String>,
}

impl Picks {
    /// Nothing is being summed.
    pub fn settled(&self) -> bool {
        self.total_job.is_none() && self.sum_job.is_none()
    }

    /// Once a frame: the sums wanted for `sig` (the whole image's, and `pick`'s when it is more
    /// than a position) are started and taken in. `wake` is called when one ends. Gives how soon
    /// to look again, while a sum is running.
    pub fn step(&mut self, sig: &Arc<EelsSignal>, pick: Option<Rect>, wake: impl Fn() + Send + Sync + 'static) -> Option<Duration> {
        let wake = Arc::new(wake);
        if !self.of.ptr_eq(&Arc::downgrade(sig)) {
            *self = Picks { of: Arc::downgrade(sig), ..Picks::default() };
        }
        let mut again = None;
        if self.total.is_none() && self.total_job.is_none() {
            let s2 = sig.clone();
            self.total_job = Some(Task::spawn({ let w = wake.clone(); move || w() }, move |cx| with_control(Lane::Picture, cx, |ctl| s2.sum_spectrum(Rect::full(s2.nx, s2.ny), limit(), ctl).map_err(|e| e.to_string()))));
        }
        if let Some(t) = &mut self.total_job {
            match t.poll() {
                Poll::Done(r) => {
                    self.total_job = None;
                    match r {
                        Ok(v) => self.total = Some(Curve { axis: sig.energy.clone(), v: Arc::new(v) }),
                        Err(e) => self.error = Some(e),
                    }
                }
                Poll::Lost => self.total_job = None,
                Poll::Running => again = Some(Duration::from_millis(16)),
            }
        }
        if let Some(r) = pick.filter(|r| r.pixels() > 1) {
            if self.sum.as_ref().is_none_or(|(pr, _)| *pr != r) {
                if let Some((jr, t)) = &mut self.sum_job {
                    match t.poll() {
                        Poll::Done(Ok(v)) => {
                            let jr = *jr;
                            self.sum_job = None;
                            self.sum = Some((jr, Curve { axis: sig.energy.clone(), v: Arc::new(v) }));
                        }
                        Poll::Done(Err(_)) | Poll::Lost => self.sum_job = None,
                        Poll::Running => again = Some(Duration::from_millis(16)),
                    }
                }
                if self.sum_job.is_none() && self.sum.as_ref().is_none_or(|(pr, _)| *pr != r) {
                    let s2 = sig.clone();
                    self.sum_job = Some((r, Task::spawn(move || wake(), move |cx| with_control(Lane::Picture, cx, |ctl| s2.sum_spectrum(r, limit(), ctl).map_err(|e| e.to_string())))));
                    again = Some(Duration::from_millis(16));
                }
            }
        }
        again
    }

    /// The curve the pane shows, and what it is: the pointer's position, the position or rectangle
    /// picked (the last rectangle's sum until the new one is made), or the whole image's.
    pub fn curve(&mut self, sig: &Arc<EelsSignal>, hover: Option<[usize; 2]>, pick: Option<Rect>) -> Option<(Curve, String)> {
        let at = hover.or_else(|| pick.filter(|r| r.pixels() == 1).map(|r| [r.x, r.y]));
        if let Some(h) = at {
            if self.point.as_ref().is_none_or(|(p, _)| *p != h) {
                if let Ok(v) = sig.spectrum(h[0], h[1]) {
                    self.point = Some((h, Curve { axis: sig.energy.clone(), v: Arc::new(v) }));
                }
            }
            if let Some((_, c)) = self.point.as_ref().filter(|(p, _)| *p == h) {
                return Some((c.clone(), format!("Pixel ({}, {})", h[0], h[1])));
            }
        }
        match pick {
            Some(r) => {
                let name = format!("Sum of {} × {} at ({}, {})", r.w, r.h, r.x, r.y);
                self.sum.as_ref().map(|(_, c)| (c.clone(), name))
            }
            None => self.total.clone().map(|c| (c, "Sum".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::super::boxes::made_up::signal;
    use super::*;

    fn step_until(p: &mut Picks, sig: &Arc<EelsSignal>, pick: Option<Rect>, done: impl Fn(&mut Picks) -> bool) {
        let t = Instant::now();
        while !done(p) {
            p.step(sig, pick, || {});
            assert!(t.elapsed().as_secs() < 20, "the sums did not finish");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn the_curve_is_the_pointers_then_the_picks_then_the_whole_images() {
        let sig = Arc::new(signal());
        let mut p = Picks::default();
        step_until(&mut p, &sig, None, |p| p.total.is_some());
        let (c, name) = p.curve(&sig, None, None).unwrap();
        assert_eq!(name, "Sum");
        let want: f64 = (0..6).flat_map(|y| (0..8).map(move |x| (x, y))).map(|(x, y)| sig.spectrum(x, y).unwrap()[10]).sum();
        assert!((c.v[10] - want).abs() < 1e-6 * want);
        // A rectangle's sum.
        let r = Rect { x: 1, y: 1, w: 3, h: 2 };
        step_until(&mut p, &sig, Some(r), |p| p.sum.as_ref().is_some_and(|(pr, _)| *pr == r));
        let (c, name) = p.curve(&sig, None, Some(r)).unwrap();
        assert_eq!(name, "Sum of 3 × 2 at (1, 1)");
        let want: f64 = (1..3).flat_map(|y| (1..4).map(move |x| (x, y))).map(|(x, y)| sig.spectrum(x, y).unwrap()[10]).sum();
        assert!((c.v[10] - want).abs() < 1e-6 * want);
        // One position picked, and the pointer's coming first.
        let one = Rect { x: 2, y: 3, w: 1, h: 1 };
        assert_eq!(p.curve(&sig, None, Some(one)).unwrap().1, "Pixel (2, 3)");
        assert_eq!(p.curve(&sig, Some([7, 5]), Some(one)).unwrap().1, "Pixel (7, 5)");
        // Another spectrum image starts the curves again.
        let other = Arc::new(signal());
        p.step(&other, None, || {});
        assert!(p.total.is_none() && p.sum.is_none() && !p.settled());
    }
}
