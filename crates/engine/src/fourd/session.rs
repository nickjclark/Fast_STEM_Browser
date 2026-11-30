//! A 4D file in the viewer, apart from the window: reading it, the held data in its versions, the
//! 4D filters (hot pixels, centring, binning), the full-size copy beside binned data, PCA and NMF,
//! SSB and the probe guess, and which results go stale when the data changes. The window calls
//! [`Session::step`] once a frame and acts on what it says changed; everything here can be tested
//! without a window.
//!
//! The data is held in up to five versions:
//! - `raw_held`: as read (binned to fit in memory, if need be);
//! - `data_held`: after the 4D filters that make a new copy (centring, binning), else `raw_held`;
//! - `held`: what the tools use: `data_held`, or the data rebuilt from components;
//! - `raw_full`, `full`: when `raw_held` is binned, the scan at full size beside it (packed in
//!   memory, or read from the file), as read and after the 4D filters. Results are made again
//!   from it once things are still.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::com;
use super::reduce::{self, Method, Prepared, Reduced};
use super::{Cube, Detector, Held, Microscope, prep, ssb};
use crate::ResultId;
use crate::layers::Stop;
use crate::task::{Poll, Task};

/// What makes the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Source {
    /// The chosen detector.
    #[default]
    Detector,
    /// A component's map.
    Component(usize),
    /// The centre of mass over the chosen detector's area.
    Com(ComKind),
    /// Differential phase contrast from four quadrants of the chosen detector's area.
    Dpc(ComKind),
    /// The phase from SSB.
    Ssb,
}

/// Which image of the centre of mass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComKind {
    X,
    Y,
    Size,
    Integrated,
}

impl ComKind {
    pub const ALL: [ComKind; 4] = [ComKind::X, ComKind::Y, ComKind::Size, ComKind::Integrated];
    pub fn name(self) -> &'static str {
        match self {
            ComKind::X => "x",
            ComKind::Y => "y",
            ComKind::Size => "Size",
            ComKind::Integrated => "Integrated",
        }
    }
}

/// A run stopped because the pixels left out changed, to start again on the new mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Again {
    Reduce(Method),
    Ssb,
    Guess,
}

/// The held data as PCA and NMF's matrix (on the graphics card when there is one), made once by
/// whichever comes first: the making in the background after reading, or a PCA or NMF.
pub type MatrixCell = Arc<OnceLock<Result<Arc<Prepared>, String>>>;

/// The full-size patterns as PCA and NMF's matrix, kept for the next run: putting them on the
/// graphics card reads every frame. Shared with the run that makes it, which keeps it there.
pub type FullMatrix = Arc<Mutex<Option<Arc<Prepared>>>>;

/// What an SSB image depends on beyond its first step: beam energy, semi-angle, step, defocus,
/// the turn and the other aberrations (as bits).
pub type SsbKey = [u64; 11];

/// The reading of the file in the background.
pub struct Reading {
    /// Frames unpacked plus frames turned round: twice `total` when all are held.
    pub done: Arc<AtomicUsize>,
    pub total: usize,
    /// Patterns binned this many times each way to fit in memory, once known (0 before).
    pub bin: Arc<AtomicUsize>,
    /// The held copy, and the full-size one when that is binned.
    pub task: Task<Result<(Held, Option<Held>), String>>,
    /// Each pattern's total as it is read (f32 bits), starting from the coarse image.
    live: Arc<Vec<AtomicU32>>,
    shown_at: Instant,
}

/// What centring or binning sends: the new held copy, the filters it has, and the making of the
/// full-size copy to go with it, started as soon as the binned one was made.
pub type PrepOut = Result<(Held, (bool, usize), Option<Task<Option<Held>>>), String>;

/// A PCA or NMF run in the background.
pub struct CompJob {
    pub method: Method,
    /// On the full-size patterns, after the binned run: the number of the components that run made.
    pub full: Option<ResultId>,
    pub task: Task<Result<(Arc<Prepared>, Reduced), String>>,
}

/// An SSB run in the background: the phase, the turn it used, and its first step for next time.
pub struct SsbJob {
    pub task: Task<Result<(Vec<f32>, (f64, bool), Arc<ssb::Prepared>), String>>,
    /// The settings it ran with.
    pub key: SsbKey,
    /// On the full-size patterns, after the binned run.
    pub full: bool,
}

/// A guess at the probe's aberrations in the background: the optics found, SSB's first step, the
/// turn used.
pub type GuessJob = Task<Result<(ssb::Optics, Arc<ssb::Prepared>, (f64, bool)), String>>;

/// What changed in a [`Session::step`], for the window to forget what it made from it.
#[derive(Debug, Default, PartialEq)]
pub struct Step {
    /// Each pattern's sum so far, while the file is read: shown, and nothing else this frame.
    pub live: Option<Vec<f32>>,
    /// The data was read from the file: held for the first time.
    pub read: bool,
    /// The held data was replaced by the 4D filters: everything made from it is stale.
    pub data: bool,
    /// The pixels left out changed (hot pixels).
    pub mask: bool,
    /// The full-size copy changed: the full-size results start again.
    pub full: bool,
    /// New components.
    pub comps: bool,
    /// The held data was rebuilt from components, or back to as it was.
    pub rebuilt: bool,
    /// Something is still being made: look again after this long.
    pub repaint: Option<Duration>,
}

impl Step {
    fn again_in(&mut self, d: Duration) {
        self.repaint = Some(self.repaint.map_or(d, |r| r.min(d)));
    }
}

/// How a task tells the window it has ended.
#[derive(Clone)]
struct Waker(Arc<dyn Fn() + Send + Sync>);

impl Default for Waker {
    fn default() -> Self {
        Waker(Arc::new(|| {}))
    }
}

impl Waker {
    fn get(&self) -> impl Fn() + Send + Sync + 'static {
        let w = self.0.clone();
        move || w()
    }
}

/// One line in the bar of work going on: how far (below 0: no fraction to show), what, and its
/// Stop (none for work that stops by itself).
pub struct Bar {
    pub frac: f32,
    pub what: String,
    pub stop: Option<Arc<AtomicBool>>,
}

/// Drop `x` on another thread: freeing gigabytes of held data takes a moment.
fn drop_later<T: Send + 'static>(x: T) {
    std::thread::spawn(move || drop(x));
}

#[derive(Default)]
pub struct Session {
    wake: Waker,
    pub cube: Option<Arc<Cube>>,
    /// The file opened, and the microscope's record beside it, both read in the background.
    cube_slot: Option<Arc<Mutex<Option<(Arc<Cube>, Microscope)>>>>,
    pub held: Option<Arc<Held>>,
    /// The held data as read, before the 4D filters that make a new copy.
    pub raw_held: Option<Arc<Held>>,
    /// When the held copy is binned, the scan at full size (`Held::full`: packed in memory, or
    /// read from the file), as read and after the 4D filters.
    pub raw_full: Option<Arc<Held>>,
    pub full: Option<Arc<Held>>,
    /// SSB's first step on the full-size patterns.
    pub ssb_prep_full: Option<Arc<ssb::Prepared>>,
    /// PCA and NMF's matrix of the full-size patterns.
    pub prep_full: FullMatrix,
    /// The full-size copy after the 4D filters being made, after the binned one: for which
    /// filters. A new one takes its place only once the binned copy for new filters is accepted,
    /// so that one that fails or is stopped leaves the last filters' full-size copy being made.
    pub twin_job: Option<((bool, usize), Task<Option<Held>>)>,
    /// The SSB phase shown is from the full-size patterns.
    pub ssb_full: bool,
    /// The 4D filters: hot pixels left out, patterns centred, patterns binned 2 x 2.
    pub hot: bool,
    pub centre: bool,
    /// Patterns binned b x b (1: not binned).
    pub bin: usize,
    /// Centring and binning as the held data has them.
    pub applied: (bool, usize),
    /// The held data after the 4D filters, before any rebuilding from components.
    pub data_held: Option<Arc<Held>>,
    /// Rebuild the data from the first `rebuild_n` components.
    pub rebuild: bool,
    pub rebuild_n: usize,
    /// What the held data is rebuilt from now: the components' number and how many.
    pub rebuilt_for: Option<(ResultId, usize)>,
    /// Hot pixels of the held data, worked out once for it; and of data rebuilt from full-size
    /// components, at their binning.
    pub hot_mask: Option<(usize, Vec<bool>)>,
    pub hot_extra: Option<(usize, Vec<bool>)>,
    pub prep_job: Option<Task<PrepOut>>,
    pub reading: Option<Reading>,
    /// Why reading failed.
    pub note: Option<String>,
    /// Each scan position's sum over the whole pattern, for detectors covering most of it; of
    /// which held data. Made once off the window's thread.
    pub totals: Option<(std::sync::Weak<Held>, Arc<Vec<f32>>)>,
    totals_job: Option<(std::sync::Weak<Held>, Task<Vec<f32>>)>,
    pub source: Source,
    /// The held data as a matrix, kept for further runs.
    pub prepared: Option<MatrixCell>,
    /// The matrix being made in the background. It stays listed until it has stopped, so that two
    /// are never made at once.
    pub premaking: Option<Task<()>>,
    pub comps: Option<Arc<Reduced>>,
    pub comp_job: Option<CompJob>,
    pub comp_note: Option<String>,
    /// Components asked for.
    pub want: usize,
    /// The Merlin Quad's cross left out, and its half-width in pixels.
    pub cross: bool,
    pub cross_width: usize,
    /// The turn (degrees) and mirroring from the pattern's axes to the scan's; found when `None`.
    pub turn: Option<(f64, bool)>,
    /// The microscope's record, and the beam energy (kV), convergence semi-angle (mrad) and scan
    /// step (pm) SSB uses, filled in from it.
    pub mic: Microscope,
    pub kv: f64,
    pub mrad: f64,
    /// The convergence semi-angle is known: from the microscope's file, or typed in. Until then
    /// `mrad` is a stand-in, and the patterns are measured in pixels.
    pub mrad_set: bool,
    pub step_pm: f64,
    pub defocus_nm: f64,
    /// Two-fold astigmatism (nm, degrees), three-fold astigmatism (nm, degrees), spherical
    /// aberration (µm).
    pub astig: (f64, f64),
    pub trefoil: (f64, f64),
    pub cs_um: f64,
    pub ssb: Option<Arc<Vec<f32>>>,
    /// SSB's first step, kept while the held data and mask stay the same.
    pub ssb_prep: Option<Arc<ssb::Prepared>>,
    /// The settings the SSB image was made with.
    pub ssb_key: Option<SsbKey>,
    pub ssb_job: Option<SsbJob>,
    /// The mask changed while the SSB phase was shown: it is made again.
    pub ssb_again: bool,
    /// Why centring or binning couldn't be done, shown where its bar was.
    pub prep_note: Option<String>,
    pub guess_job: Option<GuessJob>,
    pub ssb_note: Option<String>,
    /// Runs to start again on the new mask (`mask_changed`).
    pub again: Vec<Again>,
    /// The SSB phase is the image shown.
    pub ssb_shown: bool,
}

impl Session {
    /// Start reading the 4D file at `path` in the background. `sums`: each pattern's sum as the
    /// file opened with (the coarse image), `total` of them, made finer as the frames are read.
    /// `want`: components asked for, kept from the last file. `wake` is called as background
    /// work ends.
    pub fn open(path: &Path, sums: &[f32], total: usize, want: usize, wake: impl Fn() + Send + Sync + 'static) -> Session {
        let wake = Waker(Arc::new(wake));
        let (path, done) = (path.to_path_buf(), Arc::new(AtomicUsize::new(0)));
        let live: Arc<Vec<AtomicU32>> = Arc::new(sums.iter().take(total).map(|v| AtomicU32::new(v.to_bits())).collect());
        let (d2, l2) = (done.clone(), live.clone());
        let bin = Arc::new(AtomicUsize::new(0));
        let b2 = bin.clone();
        let cube_slot = Arc::new(Mutex::new(None::<(Arc<Cube>, Microscope)>));
        let slot2 = cube_slot.clone();
        let task = Task::spawn(wake.get(), move |cx| {
            let stop = cx.flag();
            super::in_background(move || hold_file(&path, &d2, &stop, &slot2, &l2, &b2))
        });
        Session {
            wake,
            reading: Some(Reading { done, total, bin, task, live, shown_at: Instant::now() }),
            want: if want == 0 { 8 } else { want },
            kv: 200.0,
            mrad: 20.0,
            step_pm: 50.0,
            cube_slot: Some(cube_slot),
            ..Session::default()
        }
    }

    /// Stop everything running, at once: the file is being left.
    pub fn stop_all(&mut self) {
        if let Some(j) = self.reading.take() {
            j.task.stop();
        }
        self.comp_job = None;
        self.ssb_job = None;
        self.prep_job = None;
        self.twin_job = None;
        self.guess_job = None;
        self.stop_premaking();
    }

    /// Stop PCA, NMF, SSB and the probe guess, which work on the held data and its mask, so that
    /// what they make from data that has since changed never arrives.
    pub fn stop_data_jobs(&mut self) {
        self.comp_job = None;
        self.ssb_job = None;
        self.guess_job = None;
    }

    /// The pixels left out changed (hot pixels, the cross): PCA, NMF and SSB's first steps are made
    /// again without them, and an SSB phase on screen is made again rather than staying as if
    /// current.
    /// One running is started again on the new mask: a first run was stopped without a word.
    pub fn mask_changed(&mut self) {
        self.again.extend(self.comp_job.as_ref().map(|j| Again::Reduce(j.method)));
        self.again.extend(self.ssb_job.as_ref().map(|_| Again::Ssb));
        self.again.extend(self.guess_job.as_ref().map(|_| Again::Guess));
        self.again.dedup();
        self.stop_data_jobs();
        self.stop_premaking();
        drop_later(self.prepared.take());
        drop_later(self.ssb_prep.take());
        drop_later(self.ssb_prep_full.take());
        drop_later(self.prep_full.lock().unwrap().take());
        self.ssb_key = None;
        self.ssb_again = self.source == Source::Ssb && !self.again.contains(&Again::Ssb);
    }

    /// The full-size data that goes with the held data, when the held data is binned and is not
    /// rebuilt from components.
    pub fn twin(&self) -> Option<Arc<Held>> {
        let h = self.held.as_ref()?;
        self.full.clone().filter(|f| self.rebuilt_for.is_none() && !h.is_rebuilt() && f.det != h.det)
    }

    /// Stop making PCA and NMF's matrix in the background: its data has changed or gone. It stays
    /// listed until it has stopped, so that two are never made at once.
    pub fn stop_premaking(&mut self) {
        if let Some(t) = &self.premaking {
            t.stop();
        }
    }

    /// Forget everything made from the held data, which has just changed (the window forgets
    /// what it made: `Step::data`).
    fn forget_results(&mut self) {
        drop_later(self.ssb_prep_full.take());
        drop_later(self.prep_full.lock().unwrap().take());
        self.stop_data_jobs();
        self.stop_premaking();
        self.rebuild = false;
        self.rebuilt_for = None;
        self.hot_mask = None;
        self.hot_extra = None;
        drop_later(self.prepared.take());
        self.comps = None;
        drop_later(self.ssb_prep.take());
        self.ssb_key = None;
        self.ssb = None;
        if !matches!(self.source, Source::Detector | Source::Com(_) | Source::Dpc(_)) {
            self.source = Source::Detector;
        }
    }

    /// What an SSB image made now would depend on, beyond its first step.
    pub fn ssb_settings(&self) -> SsbKey {
        let t = self.turn.unwrap_or((f64::NAN, false));
        [
            self.kv.to_bits(),
            self.mrad.to_bits(),
            self.step_pm.to_bits(),
            self.defocus_nm.to_bits(),
            t.0.to_bits(),
            t.1 as u64,
            self.astig.0.to_bits(),
            self.astig.1.to_bits(),
            self.trefoil.0.to_bits(),
            self.trefoil.1.to_bits(),
            self.cs_um.to_bits(),
        ]
    }

    /// The pattern pixels to leave out, on patterns binned `bin`: the file's mask, the cross, and
    /// the hot pixels if they are left out.
    pub fn mask(&self, bin: usize) -> Option<Vec<bool>> {
        let file = self.cube.as_ref()?.mask_binned(bin, self.cross.then_some(self.cross_width));
        let hot = [&self.hot_mask, &self.hot_extra].into_iter().flatten().find(|(b, _)| *b == bin && self.hot).map(|(_, m)| m);
        match (file, hot) {
            (Some(f), Some(h)) if f.len() == h.len() => Some(f.iter().zip(h).map(|(a, b)| *a || *b).collect()),
            (None, Some(h)) => Some(h.clone()),
            (f, _) => f,
        }
    }

    /// The hot pixels are left out of the held data as it is now (the mask has them).
    pub fn hot_on(&self, bin: usize) -> bool {
        self.hot && [&self.hot_mask, &self.hot_extra].into_iter().flatten().any(|(b, _)| *b == bin)
    }

    /// Once a frame: take in what was read and what the background work made, keep the 4D filters
    /// and the rebuilt data in step with their settings, and start what follows.
    pub fn step(&mut self) -> Step {
        let mut out = Step::default();
        if self.cube.is_none() {
            if let Some((c, mic)) = self.cube_slot.as_ref().and_then(|m| m.lock().unwrap().clone()) {
                // A Merlin Quad's raw frames have no mask of their own: the cross is left out.
                (self.cross, self.cross_width) = (c.quad && c.mask.is_none(), 1);
                self.mic = mic;
                self.kv = self.mic.volts.map_or(self.kv, |v| v / 1e3);
                self.mrad = self.mic.semi_angle.map_or(self.mrad, |a| a * 1e3);
                self.mrad_set |= self.mic.semi_angle.is_some();
                self.step_pm = self.mic.step_m.or(c.scan_step.as_ref().filter(|s| s.unit == "nm").map(|s| s.size * 1e-9)).map_or(self.step_pm, |m| m * 1e12);
                self.defocus_nm = self.mic.defocus_m.map_or(0.0, |d| d * 1e9);
                self.cube = Some(c);
            }
        }
        if let Some(job) = &mut self.reading {
            if job.shown_at.elapsed() > Duration::from_millis(250) && job.done.load(Ordering::Relaxed) > 0 {
                job.shown_at = Instant::now();
                out.live = Some(job.live.iter().map(|v| f32::from_bits(v.load(Ordering::Relaxed))).collect());
                return out;
            }
        }
        if let Some(job) = &mut self.reading {
            match job.task.poll() {
                Poll::Done(Ok((held, full))) => {
                    self.raw_full = full.map(Arc::new);
                    self.full = self.raw_full.clone();
                    let held = Arc::new(held);
                    self.raw_held = Some(held.clone());
                    self.data_held = Some(held.clone());
                    self.held = Some(held);
                    self.applied = (false, 1);
                    self.rebuilt_for = None;
                    self.reading = None;
                    out.read = true;
                }
                Poll::Done(Err(e)) => {
                    self.note = Some(e);
                    self.reading = None;
                }
                Poll::Running => out.again_in(Duration::from_millis(100)),
                Poll::Lost => self.reading = None,
            }
        }
        // The 4D filters: hot pixels for the held data, and a new copy when centring or binning
        // changes.
        if let Some(h) = self.data_held.clone() {
            // Found when switched on; when switched off, PCA, NMF and SSB are made again with
            // the hot pixels back in.
            let stale = if self.hot { self.hot_mask.as_ref().is_none_or(|(b, m)| *b != h.bin || m.len() != h.det[0] * h.det[1]) } else { self.hot_mask.is_some() };
            if stale {
                self.hot_mask = self.hot.then(|| (h.bin, prep::hot_pixels(&h.mean, h.det, 5.0)));
                self.mask_changed();
                out.mask = true;
            }
        }
        // Data rebuilt from full-size components is at another binning: its hot pixels, from the
        // full-size patterns' mean, without starting PCA, NMF and SSB again (which the change
        // of binning did each time Rebuild was switched on or off).
        let other = self.held.clone().filter(|h| self.hot && self.data_held.as_ref().is_some_and(|d| d.bin != h.bin));
        match other {
            Some(h) if self.hot_extra.as_ref().is_none_or(|(b, m)| *b != h.bin || m.len() != h.det[0] * h.det[1]) => {
                let mean = self.full.as_ref().filter(|t| t.bin == h.bin && t.det == h.det).map_or(&h.mean, |t| &t.mean);
                self.hot_extra = Some((h.bin, prep::hot_pixels(mean, h.det, 5.0)));
            }
            None => self.hot_extra = None,
            _ => {}
        }
        for a in std::mem::take(&mut self.again) {
            match a {
                Again::Reduce(m) => self.reduce(m),
                Again::Ssb => self.ssb(),
                Again::Guess => self.guess(),
            }
        }
        // Stop on centring or binning: the filters go back to what the data has at once. The copy
        // being made stops within moments; nothing new starts until it has (two copies at once
        // could take twice the memory), and what it sends is thrown away.
        let stopping = self.prep_job.as_ref().is_some_and(|t| t.stopping());
        if stopping {
            (self.centre, self.bin) = self.applied;
        }
        if let Some(t) = &mut self.prep_job {
            match t.poll() {
                Poll::Done(_) if stopping => self.prep_job = None,
                Poll::Done(Ok((held, applied, twin))) => {
                    let held = Arc::new(held);
                    // The full-size copy to go with it follows (`twin_job`).
                    self.twin_job = twin.map(|t| (applied, t));
                    self.full = None;
                    self.data_held = Some(held.clone());
                    self.held = Some(held);
                    self.rebuilt_for = None;
                    self.applied = applied;
                    self.prep_job = None;
                    self.forget_results();
                    out.data = true;
                }
                Poll::Done(Err(e)) => {
                    // Said where the bar was; the filter goes back, so that it isn't tried again
                    // every frame.
                    self.prep_note = Some(e);
                    (self.centre, self.bin) = self.applied;
                    self.prep_job = None;
                }
                Poll::Running => out.again_in(Duration::from_millis(100)),
                Poll::Lost => {
                    (self.centre, self.bin) = self.applied;
                    self.prep_job = None;
                }
            }
        } else if let Some(raw) = self.raw_held.clone().filter(|_| (self.centre, self.bin.max(1)) != self.applied) {
            let want = (self.centre, self.bin.max(1));
            if want == (false, 1) {
                // Nothing to make: back to the copy as read.
                self.twin_job = None;
                self.full = self.raw_full.clone();
                self.data_held = Some(raw.clone());
                self.held = Some(raw);
                self.rebuilt_for = None;
                self.applied = want;
                self.forget_results();
                out.data = true;
            } else {
                self.prep_note = None;
                // The pixels left out (hot pixels, the cross) don't count where each pattern's
                // disc is: a raw Merlin Quad's cross through it under-corrected the drift.
                let mask = self.mask(raw.bin);
                let raw_full = self.raw_full.clone();
                self.prep_job = Some(Task::spawn(self.wake.get(), move |cx| {
                    let st = cx.stop();
                    let mut shift: Option<Vec<(f64, f64)>> = None;
                    let r = super::in_background_with(Some(cx.progress()), || -> Result<Held, String> {
                        let mut h: Option<Held> = None;
                        if want.0 {
                            super::report(0.0, "Centring patterns");
                            let (c, r) = super::bright_disc(&raw.mean, raw.det).ok_or("Centre patterns: no bright disc found to centre on")?;
                            let disc = Detector::ring(raw.det, c[0], c[1], 0.0, r).without(mask.as_deref());
                            let s = prep::descan(&raw, &disc);
                            // Centred and binned in one pass, without a centred copy.
                            h = Some(raw.shifted_binned_while(&s, want.1, &st).ok_or("stopped")?);
                            shift = Some(s);
                        } else if want.1 > 1 {
                            super::report(0.5, "Binning patterns");
                            h = Some(raw.binned_while(want.1, &st).ok_or("stopped")?);
                        }
                        Ok(h.ok_or("nothing to do")?)
                    });
                    let h = r?;
                    // Then the full-size copy, made at once beside it: its frames are moved and
                    // binned as they are read, so only its mean pattern is made again (a pass
                    // over every frame, which the binned copy doesn't wait for).
                    let twin = raw_full.map(|rf| {
                        Task::spawn(cx.waker(), move |tcx| {
                            let st = tcx.stop();
                            super::in_background(move || {
                                let mut hf: Option<Held> = None;
                                if let Some(s) = &shift {
                                    let b = (raw.bin / rf.bin.max(1)).max(1) as f64;
                                    let full_shift: Vec<(f64, f64)> = s.iter().map(|(x, y)| (x * b, y * b)).collect();
                                    hf = Some(rf.shifted_while(&full_shift, &st)?);
                                }
                                if want.1 > 1 {
                                    hf = Some(hf.as_ref().unwrap_or(&rf).binned_while(want.1, &st)?);
                                }
                                hf
                            })
                        })
                    });
                    Ok((h, want, twin))
                }));
            }
        }
        // The full-size copy after the 4D filters, once made: the full-size results start again
        // from it.
        // PCA, NMF or SSB that finished binned before it came are then made again at full size.
        let (mut late_comps, mut late_ssb) = (None, false);
        if let Some((want, t)) = &mut self.twin_job {
            match t.poll() {
                Poll::Done(hf) => {
                    if *want == self.applied {
                        self.full = hf.map(Arc::new);
                        out.full = true;
                        if self.twin().is_some() {
                            let data = self.data_held.as_ref();
                            late_comps = self.comps.as_ref().filter(|c| self.comp_job.is_none() && data.is_some_and(|d| c.det == d.det && c.bin == d.bin)).map(|c| c.method);
                            late_ssb = self.ssb.is_some() && !self.ssb_full && self.ssb_job.is_none() && self.ssb_key == Some(self.ssb_settings());
                        }
                    }
                    self.twin_job = None;
                }
                Poll::Running => {}
                Poll::Lost => self.twin_job = None,
            }
        }
        // Components arriving: binned, then made again from the full-size patterns, which replace
        // the binned ones while those are still the ones shown.
        let mut comps_full = late_comps;
        if let Some(job) = &mut self.comp_job {
            let full = job.full;
            match job.task.poll() {
                Poll::Done(Ok((_prep, r))) if full.is_some() => {
                    let follows = full.zip(self.comps.as_ref()).is_some_and(|(from, c)| from == c.id);
                    if follows {
                        self.comps = Some(Arc::new(r));
                        out.comps = true;
                    }
                    self.comp_job = None;
                }
                Poll::Done(Ok((_prep, r))) => {
                    comps_full = Some(r.method);
                    self.comps = Some(Arc::new(r));
                    out.comps = true;
                    self.comp_job = None;
                    self.comp_note = None;
                    self.source = Source::Component(0);
                }
                Poll::Done(Err(e)) => {
                    self.comp_note = Some(e);
                    self.comp_job = None;
                }
                Poll::Running => out.again_in(Duration::from_millis(100)),
                Poll::Lost => self.comp_job = None,
            }
        }
        if let Some(m) = comps_full {
            self.reduce_full(m);
        }
        if let Some(t) = &mut self.premaking {
            if matches!(t.poll(), Poll::Done(()) | Poll::Lost) {
                self.premaking = None;
            }
        }
        // PCA and NMF's matrix, made in the background once the data has settled; a new one only
        // when the last has finished. Making it can't be stopped, and two at once (Hot pixels
        // ticked, or the Cross dragged, while one was being made) each took a full copy, the
        // second finding the graphics card already full.
        if self.prepared.is_none() && self.premaking.is_none() && self.data_held.is_some() && self.reading.is_none() && self.prep_job.is_none() && self.comp_job.is_none() {
            self.premake();
        }
        // Each scan position's total, for big detectors, once for each held data read as is.
        if let Some(h) = self.held.clone().filter(|h| !h.is_rebuilt()) {
            let w = Arc::downgrade(&h);
            if let Some((jw, t)) = &mut self.totals_job {
                match t.poll() {
                    Poll::Done(t) => {
                        if jw.ptr_eq(&w) {
                            self.totals = Some((w.clone(), Arc::new(t)));
                        }
                        self.totals_job = None;
                    }
                    Poll::Running => out.again_in(Duration::from_millis(50)),
                    Poll::Lost => self.totals_job = None,
                }
            }
            let have = self.totals.as_ref().is_some_and(|(tw, _)| tw.ptr_eq(&w)) || self.totals_job.as_ref().is_some_and(|(jw, _)| jw.ptr_eq(&w));
            if !have && self.reading.is_none() {
                let t = Task::spawn(self.wake.get(), move |_| super::for_the_view(|| h.totals()));
                self.totals_job = Some((w, t));
            }
        }
        // A guess at the probe arriving: its settings filled in, then SSB with them.
        let mut run_ssb = false;
        if let Some(t) = &mut self.guess_job {
            match t.poll() {
                Poll::Done(Ok((o, prep, turn))) => {
                    self.defocus_nm = o.defocus;
                    self.astig = o.astig;
                    self.trefoil = o.trefoil;
                    self.cs_um = o.cs * 1e-3;
                    self.turn = Some(turn);
                    self.ssb_prep = Some(prep);
                    self.guess_job = None;
                    run_ssb = true;
                }
                Poll::Done(Err(e)) => {
                    self.ssb_note = Some(e);
                    self.guess_job = None;
                }
                Poll::Running => out.again_in(Duration::from_millis(100)),
                Poll::Lost => self.guess_job = None,
            }
        }
        if run_ssb {
            self.ssb();
            self.source = Source::Ssb;
        }
        // SSB arriving: binned, then made again from the full-size patterns.
        let mut ssb_full = late_ssb;
        if let Some(job) = &mut self.ssb_job {
            let (full, key) = (job.full, job.key);
            match job.task.poll() {
                Poll::Done(Ok((phase, _, prep))) if full => {
                    // The first step doesn't depend on the settings: kept either way.
                    self.ssb_prep_full = Some(prep);
                    if key == self.ssb_settings() {
                        self.ssb = Some(Arc::new(phase));
                        self.ssb_full = true;
                        self.ssb_shown = false;
                    }
                    self.ssb_job = None;
                }
                Poll::Done(Ok((phase, turn, prep))) => {
                    ssb_full = self.twin().is_some();
                    self.ssb_full = false;
                    self.ssb = Some(Arc::new(phase));
                    self.turn = Some(turn);
                    self.ssb_prep = Some(prep);
                    self.ssb_key = Some(key);
                    self.ssb_job = None;
                    self.ssb_note = None;
                    self.source = Source::Ssb;
                    self.ssb_shown = false;
                }
                Poll::Done(Err(e)) => {
                    self.ssb_note = Some(e);
                    self.ssb_job = None;
                }
                Poll::Running => out.again_in(Duration::from_millis(100)),
                Poll::Lost => self.ssb_job = None,
            }
        }
        if ssb_full {
            self.ssb_on(true);
        }
        // The data rebuilt from the first n components, in the held data's place: before the centre
        // of mass, DPC and SSB, which return early and were never given it.
        let want_rebuilt = match (&self.comps, self.rebuild) {
            (Some(r), true) => Some((r.id, self.rebuild_n.clamp(1, r.patterns.len().max(1)))),
            _ => None,
        };
        if want_rebuilt != self.rebuilt_for {
            self.held = match (want_rebuilt, &self.comps) {
                (Some((_, n)), Some(r)) => Some(Arc::new(r.rebuilt(n))),
                _ => self.data_held.clone(),
            };
            self.rebuilt_for = want_rebuilt;
            // SSB and Guess were working on the data as it was. (PCA and NMF use the data before
            // rebuilding, and the hot pixels are the detector's: both stay.)
            self.ssb_job = None;
            self.guess_job = None;
            drop_later(self.ssb_prep.take());
            drop_later(self.ssb_prep_full.take());
            self.ssb_key = None;
            self.ssb = None;
            if self.source == Source::Ssb {
                self.source = Source::Detector;
            }
            out.rebuilt = true;
        }
        out
    }

    /// Start SSB on the held data: the bright disc from the mean pattern, the turn as set or from
    /// the centre of mass over the disc.
    pub fn ssb(&mut self) {
        self.ssb_on(false);
    }

    /// SSB as [`Session::ssb`], on the full-size patterns when `full` (after the binned run).
    pub fn ssb_on(&mut self, full: bool) {
        let Some(held) = (if full { self.twin() } else { self.held.clone() }) else { return };
        self.ssb_job = None;
        // The full-size data's hot pixels are found on its own mean pattern: in the background.
        let mask = if full { None } else { self.mask(held.bin) };
        let twin_mask = full.then(|| (self.cube.clone(), self.cross.then_some(self.cross_width), self.hot));
        let (turn, kv, mrad, step_pm, df) = (self.turn, self.kv, self.mrad, self.step_pm, self.defocus_nm);
        let (astig, trefoil, cs_um) = (self.astig, self.trefoil, self.cs_um);
        let prepared = if full { self.ssb_prep_full.clone() } else { self.ssb_prep.clone() };
        let key = self.ssb_settings();
        let task = Task::spawn(self.wake.get(), move |cx| {
            let st = cx.stop();
            super::in_background_with(Some(cx.progress()), move || {
                let mask = match twin_mask {
                    Some((cube, cross, hot)) => cube.as_deref().and_then(|c| twin_mask_of(c, &held, cross, hot)),
                    None => mask,
                };
                let b = held.bin as f64;
                let (c, r) = super::bright_disc(&held.mean, held.det).ok_or("no bright disc in the mean pattern")?;
                let turn = match turn {
                    Some(t) => t,
                    None => {
                        let disc = Detector::ring(held.det, c[0], c[1], 0.0, r);
                        let cm = com::com(&held, &disc);
                        com::best_turn(&cm.x, &cm.y, held.scan)
                    }
                };
                let prep = match prepared {
                    Some(p) => p,
                    None => Arc::new(ssb::prepare(&held, [c[0] * b, c[1] * b], r * b, mask.as_deref(), &st)?),
                };
                let optics = ssb::Optics {
                    wavelength: ssb::wavelength_nm(kv * 1e3),
                    semi_angle: mrad * 1e-3,
                    step: step_pm * 1e-3,
                    turn,
                    defocus: df,
                    astig,
                    trefoil,
                    cs: cs_um * 1e3,
                };
                let obj = ssb::run(&prep, &optics, &st)?;
                Ok((obj.iter().map(|v| v.arg()).collect(), turn, prep))
            })
        });
        self.ssb_job = Some(SsbJob { task, key, full });
        self.ssb_note = None;
    }

    /// Make PCA and NMF's matrix in the background, so they don't wait for it (on the graphics
    /// card it takes some seconds to put the data there).
    pub fn premake(&mut self) {
        let Some(held) = self.data_held.clone() else { return };
        let mask = self.mask(held.bin);
        let cell = self.prepared.get_or_insert_with(Default::default).clone();
        // Stopped when the data it is made from changes, or the file is left: what it made then
        // would be thrown away.
        self.premaking = Some(Task::spawn(self.wake.get(), move |cx| {
            let st = cx.stop();
            super::in_background_with(Some(cx.progress()), move || {
                let _ = cell.get_or_init(|| reduce::prepare(&held, held.bin, mask.as_deref(), &st).map(Arc::new));
            })
        }));
    }

    /// Guess the probe's aberrations from the data, in the background.
    pub fn guess(&mut self) {
        let Some(held) = self.held.clone() else { return };
        self.guess_job = None;
        let mask = self.mask(held.bin);
        let (turn, kv, mrad, step_pm) = (self.turn, self.kv, self.mrad, self.step_pm);
        let (trefoil, cs_um) = (self.trefoil, self.cs_um);
        let prepared = self.ssb_prep.clone();
        self.guess_job = Some(Task::spawn(self.wake.get(), move |cx| {
            let st = cx.stop();
            super::in_background_with(Some(cx.progress()), move || {
                let b = held.bin as f64;
                let (c, r) = super::bright_disc(&held.mean, held.det).ok_or("no bright disc in the mean pattern")?;
                let turn = match turn {
                    Some(t) => t,
                    None => {
                        let disc = Detector::ring(held.det, c[0], c[1], 0.0, r);
                        let cm = com::com(&held, &disc);
                        com::best_turn(&cm.x, &cm.y, held.scan)
                    }
                };
                let prep = match prepared {
                    Some(p) => p,
                    None => Arc::new(ssb::prepare(&held, [c[0] * b, c[1] * b], r * b, mask.as_deref(), &st)?),
                };
                let optics = ssb::Optics { wavelength: ssb::wavelength_nm(kv * 1e3), semi_angle: mrad * 1e-3, step: step_pm * 1e-3, turn, defocus: 0.0, astig: (0.0, 0.0), trefoil, cs: cs_um * 1e3 };
                let found = ssb::guess(&prep, &optics, &st, &|fr| super::report(fr, "Guessing the probe"))?;
                Ok((found, prep, turn))
            })
        }));
        self.ssb_note = None;
    }

    /// Start PCA or NMF on the held data, `want` components.
    pub fn reduce(&mut self, method: Method) {
        let Some(held) = self.data_held.clone() else { return };
        self.comp_job = None;
        let mask = self.mask(held.bin);
        let cell = self.prepared.get_or_insert_with(Default::default).clone();
        let k = self.want.max(1);
        let task = Task::spawn(self.wake.get(), move |cx| {
            let st = cx.stop();
            super::in_background_with(Some(cx.progress()), move || {
                // At the data's own binning (binning is the Bin filter's choice); made here
                // unless the background making has it, or is making it (then this waits).
                let prep = cell.get_or_init(|| reduce::prepare(&held, held.bin, mask.as_deref(), &Stop::never()).map(Arc::new)).clone()?;
                let r = reduce::run(&prep, method, k, &st)?;
                Ok((prep, r))
            })
        });
        self.comp_job = Some(CompJob { method, full: None, task });
        self.comp_note = None;
    }

    /// PCA or NMF again on the full-size patterns, as many components as the binned run just
    /// made, to replace it.
    pub fn reduce_full(&mut self, method: Method) {
        let (Some(data), Some(comps)) = (self.data_held.clone(), self.comps.clone()) else { return };
        let Some(full) = self.full.clone().filter(|full| full.det != data.det) else { return };
        self.comp_job = None;
        let (cube, cross, hot) = (self.cube.clone(), self.cross.then_some(self.cross_width), self.hot);
        let k = comps.patterns.len().max(1);
        let slot = self.prep_full.clone();
        let task = Task::spawn(self.wake.get(), move |cx| {
            let st = cx.stop();
            super::in_background_with(Some(cx.progress()), move || {
                let mask = cube.as_deref().and_then(|c| twin_mask_of(c, &full, cross, hot));
                // Binned further only where its sums wouldn't fit in memory (a large detector on
                // many cores).
                let bin = full.bin * reduce::full_size_bin(&full, k);
                // The last one if it is for the same patterns; one for others is let go first,
                // as its room on the graphics card is wanted.
                let kept = {
                    let mut g = slot.lock().unwrap();
                    match g.as_ref() {
                        Some(p) if p.made_from(&full, bin, mask.as_deref()) => Some(p.clone()),
                        _ => {
                            drop(g.take());
                            None
                        }
                    }
                };
                let prep = match kept {
                    Some(p) => p,
                    None => {
                        let p = Arc::new(reduce::prepare(&full, bin, mask.as_deref(), &st)?);
                        *slot.lock().unwrap() = Some(p.clone());
                        p
                    }
                };
                let r = reduce::run(&prep, method, k, &st)?;
                Ok((prep, r))
            })
        });
        self.comp_job = Some(CompJob { method, full: Some(comps.id), task });
    }

    /// The work going on, for the bar under the image, in order; `full` (the full-size results the
    /// window is making) goes after the full-size copy.
    pub fn bars(&self, full: impl IntoIterator<Item = Bar>) -> Vec<Bar> {
        let mut jobs = Vec::new();
        if let Some(j) = &self.reading {
            let done = j.done.load(Ordering::Relaxed);
            jobs.push(Bar { frac: done as f32 / (2 * j.total).max(1) as f32, what: read_label(done, j.total, j.bin.load(Ordering::Relaxed)), stop: Some(j.task.flag()) });
        }
        if let Some(t) = &self.prep_job {
            let (frac, what) = t.progress();
            let what = if t.stopping() { "Stopping".to_string() } else { what };
            jobs.push(Bar { frac, what, stop: Some(t.flag()) });
        }
        if let Some(j) = &self.comp_job {
            let (frac, what) = j.task.progress();
            let name = if j.method == Method::Pca { "PCA" } else { "NMF" };
            let what = if what.is_empty() { name.into() } else { what };
            jobs.push(Bar { frac, what: if j.full.is_some() { format!("{what}, full size") } else { what }, stop: Some(j.task.flag()) });
        }
        if let Some(j) = &self.ssb_job {
            let (frac, what) = j.task.progress();
            let what = if what.is_empty() { "SSB".into() } else { what };
            jobs.push(Bar { frac, what: if j.full { format!("{what}, full size") } else { what }, stop: Some(j.task.flag()) });
        }
        if let Some((_, t)) = &self.twin_job {
            if self.prep_job.is_none() {
                jobs.push(Bar { frac: -1.0, what: "Making the full-size copy after the 4D filters".into(), stop: Some(t.flag()) });
            }
        }
        jobs.extend(full);
        if let Some(t) = &self.guess_job {
            let (frac, what) = t.progress();
            jobs.push(Bar { frac, what: if what.is_empty() { "Guessing the probe".into() } else { what }, stop: Some(t.flag()) });
        }
        if let Some(t) = &self.premaking {
            // Made by itself, for PCA and NMF to start at once: no Stop of its own (it stops when its
            // data changes or the file is left).
            let (frac, what) = t.progress();
            let what = if what.is_empty() { "Preparing PCA and NMF".to_string() } else { what };
            jobs.push(Bar { frac, what, stop: None });
        }
        jobs
    }

    /// Frames the reading had to leave at 0, and why reading, centring or binning, PCA or NMF, or
    /// SSB failed, in one line; none for a run the user stopped.
    pub fn failures(&self) -> Option<String> {
        let unread = self.raw_held.as_ref().filter(|h| h.unread.0 > 0).map(|h| {
            let n = h.unread.0;
            let first = h.unread.1.as_deref().map_or(String::new(), |e| format!(" ({e})"));
            format!("{n} {} couldn't be read and {} shown as 0{first}", if n == 1 { "frame" } else { "frames" }, if n == 1 { "is" } else { "are" })
        });
        failure_notes(&[unread, self.note.clone(), self.prep_note.clone(), self.comp_note.clone(), self.ssb_note.clone()])
    }
}

/// What went wrong, in one line: every note there is, but none for a run the user stopped.
fn failure_notes(notes: &[Option<String>]) -> Option<String> {
    let all: Vec<&str> = notes.iter().flatten().map(|n| n.as_str()).filter(|n| !n.is_empty() && *n != "stopped").collect();
    (!all.is_empty()).then(|| all.join(". "))
}

/// What the bar says while a 4D file is read: binning to fit in memory said, and "Finishing" once
/// every pattern is in (it sat at 100 % saying nothing while the mean and the card started).
fn read_label(done: usize, total: usize, bin: usize) -> String {
    if total > 0 && done >= 2 * total {
        return "Finishing".into();
    }
    match bin {
        b if b > 1 => format!("Reading patterns, binned {b} × {b} to fit in memory"),
        _ => "Reading patterns".into(),
    }
}

/// Open and hold a 4D file, binned to fit in half the free main memory (on Windows not counting
/// the page file, which `memory_room` does: a 16 GB PC would otherwise hold a 17 GB scan binned
/// 2 x 2 and page). The opened file goes into `slot` as soon as it is open.
fn hold_file(path: &PathBuf, done: &AtomicUsize, stop: &Arc<AtomicBool>, slot: &Mutex<Option<(Arc<Cube>, Microscope)>>, live: &[AtomicU32], binned: &AtomicUsize) -> Result<(Held, Option<Held>), String> {
    // The graphics card started beside the read, so PCA and NMF don't wait for it: after the
    // read, it held up the held data by 0.5-1 s.
    std::thread::spawn(|| {
        let _ = reduce::card();
    });
    let cube = Arc::new(super::open(path)?);
    // The microscope's record beside the file is read here too, not on the window's thread, where
    // a slow share froze the window. A damaged one is no record.
    let mic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::microscope(path))).unwrap_or_default();
    *slot.lock().unwrap() = Some((cube.clone(), mic));
    let room = crate::memory_free(0).map_or(u64::MAX, |r| r / 2);
    // Too large to hold as it is, it is held binned for following detectors as they move, with
    // every frame packed at full size beside it for the full-size results: binned more, if need
    // be, to leave the packed frames room (from a sample packed now).
    let packed = if cube.held_size(1) > room { cube.packed_size(64) } else { None };
    let (bin, _) = cube.bin_with_full(room, packed).ok_or("too large to hold in memory, even binned 16 × 16")?;
    // Test switch: hold binned this much (a small file, to test the full-size copy beside it).
    let bin = std::env::var("STEM_4D_BIN").ok().and_then(|v| v.trim().parse().ok()).filter(|b: &usize| *b >= 1).map_or(bin, |b| b.max(bin));
    binned.store(bin, Ordering::Relaxed);
    let live = (live.len() == cube.frames()).then_some(live);
    // Binned, the same read packs every frame at full size into what is left of that room, for
    // the full-size results; if they don't fit there, those read the file again.
    let keep = room.saturating_sub(cube.held_size(bin));
    let (held, parts) = cube.hold_keeping(bin, &Stop::flag(stop.clone()), done, live, Some(keep))?;
    let full = parts.map(|p| Held::full(cube.clone(), p));
    Ok((held, full))
}

/// The pattern pixels to leave out of full-size data `twin` of `cube`: the file's mask and the
/// cross (`cross` pixels wide) at its binning, and if `hot`, the hot pixels found on its own mean
/// pattern. Off the window's thread: finding hot pixels on a full-size pattern takes a moment.
pub fn twin_mask_of(cube: &Cube, twin: &Held, cross: Option<usize>, hot: bool) -> Option<Vec<bool>> {
    let file = cube.mask_binned(twin.bin, cross);
    let hot = hot.then(|| prep::hot_pixels(&twin.mean, twin.det, 5.0));
    match (file, hot) {
        (Some(f), Some(h)) if f.len() == h.len() => Some(f.iter().zip(&h).map(|(a, b)| *a || *b).collect()),
        (None, Some(h)) => Some(h),
        (f, _) => f,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn every_4d_failure_shows_under_the_image_but_not_a_stop() {
        assert_eq!(failure_notes(&[None, Some("no bright disc".into()), Some("stopped".into()), Some("PCA: out of memory".into())]).as_deref(), Some("no bright disc. PCA: out of memory"));
        assert_eq!(failure_notes(&[None, Some("stopped".into())]), None);
        assert_eq!(read_label(10, 5, 2), "Finishing");
        assert_eq!(read_label(3, 5, 2), "Reading patterns, binned 2 × 2 to fit in memory");
    }

    /// A task that waits until the sender given with it is dropped, then gives nothing.
    fn waiting<T: Send + 'static>() -> (Task<Result<T, String>>, mpsc::Sender<()>) {
        let (tx, rx) = mpsc::channel::<()>();
        (Task::spawn(|| {}, move |_| {
            let _ = rx.recv();
            Err("stopped".into())
        }), tx)
    }

    #[test]
    fn runs_stopped_by_a_new_mask_are_started_again() {
        let mut s = Session::default();
        let (t, _a) = waiting();
        s.comp_job = Some(CompJob { method: Method::Nmf, full: None, task: t });
        let (t, _b) = waiting();
        let flag = t.flag();
        s.guess_job = Some(t);
        s.mask_changed();
        assert_eq!(s.again, [Again::Reduce(Method::Nmf), Again::Guess]);
        assert!(s.comp_job.is_none() && s.guess_job.is_none() && flag.load(Ordering::Relaxed));
        // Nothing running: nothing to start.
        let mut g = Session::default();
        g.mask_changed();
        assert!(g.again.is_empty());
    }

    #[test]
    fn work_on_data_that_changes_is_stopped_and_never_arrives() {
        let mut s = Session::default();
        let (t, _a) = waiting();
        let comp = t.flag();
        s.comp_job = Some(CompJob { method: Method::Pca, full: None, task: t });
        let (t, _b) = waiting();
        let ssb = t.flag();
        s.ssb_job = Some(SsbJob { task: t, key: [0; 11], full: false });
        let (t, _c) = waiting();
        let guess = t.flag();
        s.guess_job = Some(t);
        s.source = Source::Ssb;
        s.forget_results();
        assert!(s.comp_job.is_none() && s.ssb_job.is_none() && s.guess_job.is_none());
        for f in [comp, ssb, guess] {
            assert!(f.load(Ordering::Relaxed));
        }
        assert_eq!(s.source, Source::Detector);
    }

    /// A Merlin file of an 8 x 8 scan of 16 x 16 patterns, each a bright disc of radius 4 at the
    /// middle on a faint background, with one hot pixel at (2, 3).
    fn tiny_file(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("stem_session_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scan.mib");
        let mut bytes = Vec::new();
        for f in 0..64u32 {
            let mut h = format!("MQ1,{:06},00064,01,0016,0016,U16,   1x1", f + 1).into_bytes();
            h.resize(64, b' ');
            bytes.extend(h);
            for p in 0..256u32 {
                let (x, y) = ((p % 16) as f64 + 0.5, (p / 16) as f64 + 0.5);
                let v: u16 = if p == 3 * 16 + 2 { 60000 } else if (x - 8.0).hypot(y - 8.0) < 4.0 { 1000 + (f % 7) as u16 * 10 } else { 5 + (p % 3) as u16 };
                bytes.extend(v.to_be_bytes());
            }
        }
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// Step until `done` says so, for at most 20 s; what the steps said changed, or'd together.
    fn step_until(s: &mut Session, done: impl Fn(&Session) -> bool) -> Step {
        let t = Instant::now();
        let mut all = Step::default();
        while !done(s) {
            assert!(t.elapsed() < Duration::from_secs(20), "it never happened");
            let st = s.step();
            all.read |= st.read;
            all.data |= st.data;
            all.mask |= st.mask;
            all.comps |= st.comps;
            all.rebuilt |= st.rebuilt;
            std::thread::sleep(Duration::from_millis(5));
        }
        all
    }

    #[test]
    fn a_file_is_read_filtered_decomposed_and_rebuilt() {
        let path = tiny_file("all");
        let woken = Arc::new(AtomicUsize::new(0));
        let w2 = woken.clone();
        let mut s = Session::open(&path, &[0.0; 64], 64, 0, move || { w2.fetch_add(1, Ordering::Relaxed); });
        assert_eq!(s.want, 8);
        let st = step_until(&mut s, |s| s.reading.is_none());
        assert!(st.read && s.note.is_none(), "{:?}", s.note);
        assert!(woken.load(Ordering::Relaxed) >= 1);
        let raw = s.held.clone().unwrap();
        assert_eq!((raw.scan, raw.det, raw.bin), ([8, 8], [16, 16], 1));
        assert!(Arc::ptr_eq(&raw, s.raw_held.as_ref().unwrap()) && Arc::ptr_eq(&raw, s.data_held.as_ref().unwrap()));
        assert_eq!(s.applied, (false, 1));
        // The totals for big detectors follow by themselves.
        step_until(&mut s, |s| s.totals.is_some());
        // Hot pixels: found on the mean pattern and left out by the mask.
        s.hot = true;
        let st = s.step();
        assert!(st.mask);
        assert!(s.mask(1).unwrap()[3 * 16 + 2]);
        assert!(s.hot_on(1));
        // Binned 2 x 2: a new held copy, and everything made from the old one forgotten.
        s.bin = 2;
        let st = step_until(&mut s, |s| s.applied == (false, 2));
        assert!(st.data);
        assert_eq!(s.held.as_ref().unwrap().det, [8, 8]);
        assert!(s.prep_note.is_none());
        // Back to not binned: the copy as read, at once.
        s.bin = 1;
        let st = s.step();
        assert!(st.data && Arc::ptr_eq(s.held.as_ref().unwrap(), &raw));
        // PCA: the first component's map becomes the image.
        s.want = 2;
        s.reduce(Method::Pca);
        let st = step_until(&mut s, |s| s.comps.is_some() && s.comp_job.is_none());
        assert!(st.comps, "{:?}", s.comp_note);
        assert_eq!(s.source, Source::Component(0));
        assert_eq!(s.comps.as_ref().unwrap().patterns.len(), 2);
        // Rebuilt from one component, in the held data's place; and back.
        (s.rebuild, s.rebuild_n) = (true, 1);
        let st = s.step();
        assert!(st.rebuilt && s.held.as_ref().unwrap().is_rebuilt() && s.rebuilt_for.is_some());
        s.rebuild = false;
        let st = s.step();
        assert!(st.rebuilt && Arc::ptr_eq(s.held.as_ref().unwrap(), &raw));
        s.stop_all();
        drop(s);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_stopped_read_says_nothing() {
        let path = tiny_file("stop");
        let mut s = Session::open(&path, &[], 64, 3, || {});
        assert_eq!(s.want, 3);
        s.stop_all();
        assert!(s.reading.is_none());
        let st = s.step();
        assert!(!st.read && s.held.is_none());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
