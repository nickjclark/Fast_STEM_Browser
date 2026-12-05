//! The curves the spectrum pane shows for a spectrum image on the graph: the whole image's sum, a
//! rectangle's, one position's. Sums are made off the window's thread; one position is read where
//! the pointer is. Also, when asked, the values of the spectrum image in order, from which the
//! share below a zero level is read.

use std::sync::{Arc, Weak};
use std::time::Duration;

use super::{Curve, limit, with_control};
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
    /// The spectrum image's values in order (all of them, or a sample spread over the scan).
    values: Option<Arc<Vec<f32>>>,
    values_job: Option<Task<Result<Vec<f32>, String>>>,
    /// The last thing that went wrong, until it is cleared.
    pub error: Option<String>,
}

impl Picks {
    /// Nothing is being summed.
    pub fn settled(&self) -> bool {
        self.total_job.is_none() && self.sum_job.is_none() && self.values_job.is_none()
    }

    /// Once a frame: the sums wanted for `sig` (the whole image's, and `pick`'s when it is more
    /// than a position) are started and taken in, and its values in order if `values`. `wake` is
    /// called when one ends. Gives how soon to look again, while a sum is running.
    pub fn step(&mut self, sig: &Arc<EelsSignal>, pick: Option<Rect>, values: bool, wake: impl Fn() + Send + Sync + 'static) -> Option<Duration> {
        let wake = Arc::new(wake);
        if !self.of.ptr_eq(&Arc::downgrade(sig)) {
            *self = Picks { of: Arc::downgrade(sig), ..Picks::default() };
        }
        let mut again = None;
        if values && self.values.is_none() && self.values_job.is_none() {
            let s2 = sig.clone();
            self.values_job = Some(Task::spawn({ let w = wake.clone(); move || w() }, move |cx| with_control(Lane::Picture, cx, |ctl| sorted_values(&s2, MOST_VALUES, || ctl.check().is_err()))));
        }
        if let Some(t) = &mut self.values_job {
            match t.poll() {
                Poll::Done(r) => {
                    self.values_job = None;
                    match r {
                        Ok(v) => self.values = Some(Arc::new(v)),
                        Err(e) => self.error = Some(e),
                    }
                }
                Poll::Lost => self.values_job = None,
                Poll::Running => again = Some(Duration::from_millis(16)),
            }
        }
        if self.total.is_none() && self.total_job.is_none() {
            let s2 = sig.clone();
            self.total_job = Some(Task::spawn({ let w = wake.clone(); move || w() }, move |cx| with_control(Lane::Picture, cx, |ctl| s2.sum_spectrum(Rect::full(s2.nx, s2.ny), limit(), ctl).map_err(|e| e.to_string()))));
        }
        if let Some(t) = &mut self.total_job {
            match t.poll() {
                Poll::Done(r) => {
                    self.total_job = None;
                    match r {
                        Ok(v) => self.total = Some(Curve { axis: sig.energy.clone(), v: Arc::new(v), spectra: sig.nx * sig.ny }),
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
                            self.sum = Some((jr, Curve { axis: sig.energy.clone(), v: Arc::new(v), spectra: jr.pixels() }));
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
                    self.point = Some((h, Curve { axis: sig.energy.clone(), v: Arc::new(v), spectra: 1 }));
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

    /// The share of the spectrum image's values below `level`, once they have been read (`step`
    /// with `values`).
    pub fn share_below(&self, level: f64) -> Option<f64> {
        let v = self.values.as_ref()?;
        Some(v.partition_point(|x| (*x as f64) < level) as f64 / v.len().max(1) as f64)
    }
}

/// The most values read for the share below a zero level: past this, the spectra of positions
/// spread evenly over the scan.
pub const MOST_VALUES: usize = 1 << 22;

/// The values of `sig` in order: every value, or of more than `most`, those of every so many
/// positions. `stopped` ends it early.
pub fn sorted_values(sig: &EelsSignal, most: usize, stopped: impl Fn() -> bool) -> Result<Vec<f32>, String> {
    use rayon::prelude::*;
    let n = sig.nx * sig.ny;
    let every = (n * sig.ne).div_ceil(most.max(1)).clamp(1, n.max(1));
    let picked: Vec<usize> = (0..n).step_by(every).collect();
    let mut v: Vec<f32> = Vec::with_capacity(picked.len() * sig.ne);
    for part in picked.chunks(256) {
        if stopped() {
            return Err("stopped".into());
        }
        let read = part.par_iter().map(|&i| sig.spectrum(i % sig.nx, i / sig.nx).map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
        v.extend(read.into_iter().flatten().map(|x| x as f32));
    }
    v.par_sort_unstable_by(f32::total_cmp);
    Ok(v)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::super::boxes::made_up::signal;
    use super::*;

    fn step_until(p: &mut Picks, sig: &Arc<EelsSignal>, pick: Option<Rect>, done: impl Fn(&mut Picks) -> bool) {
        let t = Instant::now();
        while !done(p) {
            p.step(sig, pick, false, || {});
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
        assert_eq!((p.curve(&sig, None, None).unwrap().0.spectra, p.curve(&sig, None, Some(r)).unwrap().0.spectra, p.curve(&sig, Some([7, 5]), None).unwrap().0.spectra), (48, 6, 1));
        // Another spectrum image starts the curves again.
        let other = Arc::new(signal());
        p.step(&other, None, false, || {});
        assert!(p.total.is_none() && p.sum.is_none() && !p.settled());
    }

    #[test]
    fn the_share_below_a_level_is_of_every_value_or_of_positions_spread_over_the_scan() {
        let sig = Arc::new(signal());
        let all: Vec<f64> = (0..6).flat_map(|y| (0..8).map(move |x| (x, y))).flat_map(|(x, y)| sig.spectrum(x, y).unwrap()).collect();
        let mut p = Picks::default();
        assert!(p.share_below(15.0).is_none());
        let t = Instant::now();
        while p.share_below(15.0).is_none() {
            p.step(&sig, None, true, || {});
            assert!(t.elapsed().as_secs() < 20, "the values were not read");
            std::thread::sleep(Duration::from_millis(2));
        }
        for level in [0.0, 10.0, 10.5, 15.0, 200.0, 1e9] {
            let want = all.iter().filter(|v| **v < level).count() as f64 / all.len() as f64;
            assert_eq!(p.share_below(level), Some(want), "level {level}");
        }
        // A sample: every third position.
        let few = sorted_values(&sig, 40 * 16, || false).unwrap();
        assert_eq!(few.len(), 16 * 40);
        assert!(few.windows(2).all(|w| w[0] <= w[1]));
        let want: Vec<f32> = {
            let mut v: Vec<f32> = (0..48).step_by(3).flat_map(|i| sig.spectrum(i % 8, i / 8).unwrap()).map(|x| x as f32).collect();
            v.sort_by(f32::total_cmp);
            v
        };
        assert_eq!(few, want);
    }
}
