//! 4D-STEM in the window. A 4D file opens like any image: what is shown is the scan image of a
//! virtual detector (the summed counts until the frames are held), so the filters, measuring and
//! the FFT work on it as on any image. Beside it, on the left of the main area, is the
//! diffraction pattern. Each pane shows the sum until something is picked on the other: a click
//! on the scan image shows that position's pattern, a drag the sum of a rectangle of them; a
//! click on the pattern shows that pixel's scan image, a drag a rectangle's. The detectors are
//! drawn on the pattern; the chosen one makes the scan image, which follows it while it is
//! dragged.
//!
//! The frames are read into memory in the background as soon as the file is shown
//! (`fourd::Cube::hold`), binned if they don't fit in half the free memory; the summed image
//! sharpens while they are read. A detector change only adds and takes away the pattern pixels it
//! gains and loses.
//!
//! PCA and NMF (`fourd::reduce`) run on the held data as it is (after the 4D filters) in the
//! background. Choosing a component shows its map as the image and its pattern on the pattern
//! side. Rebuilding from n components puts the rebuilt data (`Reduced::rebuilt`) in the held
//! data's place, so detectors, centre of mass, SSB and the patterns all come from it.
//!
//! Centre of mass (`fourd::com`) over the chosen detector's area: x, y, its size, or integrated
//! (iCoM), turned into the scan's axes by the turn with the least curl unless set by hand.
//!
//! 4D filters (`fourd::prep`), in the right column where the image filters are: hot pixels
//! left out with the mask; patterns centred (descan) and binned 2 x 2 by making a new held copy
//! from the one as read, in the background.
//!
//! SSB (`fourd::ssb`) in the background: the bright disc from the mean pattern, the turn from the
//! centre of mass over it, the beam energy, convergence angle and scan step from the
//! microscope's file beside the data (`fourd::microscope`) or as set in the bar.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use std::sync::{Arc, mpsc};

use fsb_engine::fourd::com::{self, Com};
use fsb_engine::fourd::reduce::{self, Method, Prepared, Reduced};
use fsb_engine::fourd::{self, Cube, Detector, Held, Microscope, prep, ssb};
use fsb_engine::layers::Stop;
use fsb_engine::loader::{Loaded, loaded_from};
use fsb_engine::ResultId;
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};

use crate::{App, drop_later};
use crate::display::{FftLimits, Slot};
use crate::overlays::shapes::{self, ShapeKind, outline_colour};
use crate::pane::PanZoom;

/// Detector colours, in order.
const COLOURS: [Color32; 6] = [
    Color32::from_rgb(255, 196, 0),
    Color32::from_rgb(0, 200, 255),
    Color32::from_rgb(255, 80, 160),
    Color32::from_rgb(120, 255, 90),
    Color32::from_rgb(255, 120, 40),
    Color32::from_rgb(190, 140, 255),
];

/// How near a rim or handle, in points, grabs it.
const GRAB: f32 = 6.0;

/// `active` for the detector picked on the pattern: the pixel clicked or the rectangle dragged
/// out, or the whole pattern while nothing is picked (the first image after reading).
const PICKED: usize = usize::MAX;

/// A virtual detector's shape, in pattern pixels of the full patterns (x right, y down).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DetShape {
    /// Centre, inner and outer radius: a disc when the inner radius is 0.
    Ring { c: [f64; 2], r0: f64, r1: f64 },
    /// A rectangle or polygon, as the shape tools keep it.
    Region(ShapeKind, Vec<[f64; 2]>),
}

impl DetShape {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            DetShape::Ring { r0, .. } if *r0 <= 0.0 => "Disc",
            DetShape::Ring { .. } => "Ring",
            DetShape::Region(k, _) => k.name(),
        }
    }

    /// The pattern pixels it collects, on patterns `det` (binned `bin`) with `mask` pixels left out.
    pub(crate) fn pixels(&self, det: [usize; 2], bin: usize, mask: Option<&[bool]>) -> Detector {
        let b = bin.max(1) as f64;
        let mut d = match self {
            DetShape::Ring { c, r0, r1 } => Detector::ring(det, c[0] / b, c[1] / b, r0 / b, r1 / b),
            DetShape::Region(k, pts) => {
                let pts: Vec<[f64; 2]> = pts.iter().map(|p| [p[0] / b, p[1] / b]).collect();
                let bb = shapes::bounds(*k, &pts);
                let (x0, x1) = (bb[0].floor().max(0.0) as usize, (bb[2].ceil().max(0.0) as usize).min(det[1]));
                let (y0, y1) = (bb[1].floor().max(0.0) as usize, (bb[3].ceil().max(0.0) as usize).min(det[0]));
                let mut pixels = Vec::new();
                for y in y0..y1 {
                    for x in x0..x1 {
                        if shapes::contains(*k, &pts, [x as f64 + 0.5, y as f64 + 0.5]) {
                            pixels.push(((y * det[1] + x) as u32, 1.0));
                        }
                    }
                }
                Detector { pixels }
            }
        };
        if let Some(m) = mask {
            d.pixels.retain(|(p, _)| !m.get(*p as usize).copied().unwrap_or(false));
        }
        d
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Det {
    pub shape: DetShape,
    pub colour: usize,
}

/// What a click or drag on the pattern adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NewDet {
    Disc,
    Ring,
    Rect,
    Polygon,
}

impl NewDet {
    pub(crate) const ALL: [NewDet; 4] = [NewDet::Disc, NewDet::Ring, NewDet::Rect, NewDet::Polygon];
    fn name(self) -> &'static str {
        match self {
            NewDet::Disc => "+ Disc",
            NewDet::Ring => "+ Ring",
            NewDet::Rect => "+ Rectangle",
            NewDet::Polygon => "+ Polygon",
        }
    }
}

/// What a drag on the pattern has hold of.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// The whole detector, last at this pattern position.
    Move([f64; 2]),
    Inner,
    Outer,
    /// A ring being drawn out: its outer rim, with the hole at half its size.
    NewRing,
    /// A rectangle's or polygon's handle.
    Handle(usize),
}

/// The background reading of a file.
struct Job {
    /// Frames unpacked plus frames turned round: twice `total` when all are held.
    done: Arc<AtomicUsize>,
    total: usize,
    /// Patterns binned this many times each way to fit in memory, once known (0 before).
    bin: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    /// The held copy, and the full-size one when that is binned.
    rx: mpsc::Receiver<Result<(Held, Option<Held>), String>>,
    /// Each pattern's total as it is read (f32 bits), starting from the coarse image.
    live: Arc<Vec<AtomicU32>>,
    shown_at: Instant,
}

/// A PCA or NMF run in the background.
struct CompJob {
    method: Method,
    /// On the full-size patterns, after the binned run: the number of the components that run made.
    full: Option<ResultId>,
    stop: Arc<AtomicBool>,
    progress: Arc<fourd::Progress>,
    rx: mpsc::Receiver<Result<(Arc<Prepared>, Reduced), String>>,
}

/// What makes the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Source {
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

/// An SSB run in the background: the phase, the turn it used, and its first step for next time.
struct SsbJob {
    stop: Arc<AtomicBool>,
    progress: Arc<fourd::Progress>,
    rx: mpsc::Receiver<Result<(Vec<f32>, (f64, bool), Arc<ssb::Prepared>), String>>,
    /// The settings it ran with.
    key: SsbKey,
    /// On the full-size patterns, after the binned run.
    full: bool,
}

/// A guess at the probe's aberrations in the background: the optics found, SSB's first step, the
/// turn used.
type GuessJob = (Arc<AtomicBool>, mpsc::Receiver<Result<(ssb::Optics, Arc<ssb::Prepared>, (f64, bool)), String>>, Arc<fourd::Progress>);

/// A run stopped because the pixels left out changed, to start again on the new mask.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Again {
    Reduce(Method),
    Ssb,
    Guess,
}

/// The held data as PCA and NMF's matrix (on the graphics card when there is one), made once by
/// whichever comes first: the making in the background after reading, or a PCA or NMF.
type MatrixCell = Arc<std::sync::OnceLock<Result<Arc<Prepared>, String>>>;

/// The full-size patterns as PCA and NMF's matrix, kept for the next run: putting them on the
/// graphics card reads every frame. Shared with the run that makes it, which keeps it there.
type FullMatrix = Arc<std::sync::Mutex<Option<Arc<Prepared>>>>;

/// What an SSB image depends on beyond its first step: beam energy, semi-angle, step, defocus,
/// the turn and the other aberrations (as bits).
type SsbKey = [u64; 11];

/// What the chosen detector's pixels depend on: which detector, its shape, the held data, and
/// the mask (the cross, its width, hot pixels).
struct RegionFor {
    active: usize,
    shape: DetShape,
    held: std::sync::Weak<Held>,
    mask: (bool, usize, bool),
}

impl RegionFor {
    fn same(&self, o: &RegionFor) -> bool {
        self.active == o.active && self.shape == o.shape && self.held.ptr_eq(&o.held) && self.mask == o.mask
    }
}

/// A scan image being made off the window's thread: for which detector and held data.
struct ImageJob {
    active: usize,
    det: Arc<Detector>,
    held: std::sync::Weak<Held>,
    rx: mpsc::Receiver<Vec<f32>>,
}

/// The centre of mass being worked out off the window's thread: over which pixels, by quadrants
/// or not, of which held data; it sends the result and the turn with the least curl.
struct ComJob {
    region: Arc<Detector>,
    quadrants: bool,
    held: std::sync::Weak<Held>,
    rx: mpsc::Receiver<(Com, (f64, bool))>,
}

/// A result made again from the full-size patterns once things are still (`settled`), while
/// the held copy is binned: for what.
#[derive(Clone, Debug, PartialEq)]
enum FullKey {
    /// A detector's image: which detector, its shape, the mask (as `RegionFor`), the full-size
    /// data's number.
    Image { active: usize, shape: DetShape, mask: (bool, usize, bool), data: ResultId },
    /// The centre of mass (or DPC, by quadrants) over a detector's area.
    Com { shape: DetShape, quadrants: bool, mask: (bool, usize, bool), data: ResultId },
    /// The sum of the patterns at a rectangle of scan positions.
    Sum { r: [usize; 4], data: ResultId },
}

enum FullOut {
    Image(Vec<f32>),
    Com(Com),
    Sum(Vec<f64>),
    /// Stopped: not tried again for the same key.
    Stopped,
}

/// What the pattern picture was made from, by number, never by where it sits in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatternFrom {
    /// One pattern read from the file while the patterns are being held.
    File,
    /// The held data; a component of components; the full-size data; whether a rectangle's sum
    /// at full size was ready.
    Data { held: ResultId, comp: Option<(ResultId, usize)>, twin: Option<ResultId>, full_sum: bool },
}

/// A full-size result being made off the window's thread.
struct FullJob {
    key: FullKey,
    stop: Arc<AtomicBool>,
    rx: mpsc::Receiver<Result<FullOut, String>>,
}

/// How long nothing must change before results are made again at full size.
const SETTLE: Duration = Duration::from_millis(250);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ComKind {
    X,
    Y,
    Size,
    Integrated,
}

impl ComKind {
    const ALL: [ComKind; 4] = [ComKind::X, ComKind::Y, ComKind::Size, ComKind::Integrated];
    fn name(self) -> &'static str {
        match self {
            ComKind::X => "x",
            ComKind::Y => "y",
            ComKind::Size => "Size",
            ComKind::Integrated => "Integrated",
        }
    }
}

#[derive(Default)]
pub(crate) struct FourDUi {
    /// The 4D file this is for.
    key: Option<u64>,
    cube: Option<Arc<Cube>>,
    /// Where the reading thread puts the file once it is open.
    /// The file opened, and the microscope's record beside it, both read in the background.
    cube_slot: Option<Arc<std::sync::Mutex<Option<(Arc<Cube>, Microscope)>>>>,
    held: Option<Arc<Held>>,
    /// The held data as read, before the 4D filters that make a new copy.
    raw_held: Option<Arc<Held>>,
    /// When the held copy is binned, the scan at full size (`Held::full`: packed in memory, or
    /// read from the file), as read and after the 4D filters.
    raw_full: Option<Arc<Held>>,
    full: Option<Arc<Held>>,
    /// Full-size results, one for the image (0) and one for the pattern (1): the one being
    /// made, the last one made, and the one wanted now and since when (it is made once that has
    /// been still for `SETTLE`). And the image shown is the full-size one for this.
    full_job: [Option<FullJob>; 2],
    full_done: [Option<(FullKey, Arc<FullOut>)>; 2],
    full_want: [Option<(FullKey, Instant)>; 2],
    full_shown: Option<FullKey>,
    /// SSB's first step on the full-size patterns.
    ssb_prep_full: Option<Arc<ssb::Prepared>>,
    /// PCA and NMF's matrix of the full-size patterns.
    prep_full: FullMatrix,
    /// The full-size copy after the 4D filters being made, after the binned one: for which
    /// filters, and its Stop.
    twin_job: Option<((bool, usize), mpsc::Receiver<Option<Held>>, Arc<AtomicBool>)>,
    /// The full-size copy for filters whose binned copy is still being made: it takes the place
    /// of `twin_job` once that binned copy is accepted, so that one that fails or is stopped
    /// leaves the last filters' full-size copy being made.
    next_twin: Option<((bool, usize), mpsc::Receiver<Option<Held>>, Arc<AtomicBool>)>,
    /// The SSB phase shown is from the full-size patterns.
    ssb_full: bool,
    /// The 4D filters: hot pixels left out, patterns centred, patterns binned 2 x 2.
    pub hot: bool,
    pub centre: bool,
    /// Patterns binned b x b (1: not binned).
    pub bin: usize,
    /// Centring and binning as the held data has them.
    applied: (bool, usize),
    /// The held data after the 4D filters, before any rebuilding from components.
    data_held: Option<Arc<Held>>,
    /// Rebuild the data from the first `rebuild_n` components.
    pub rebuild: bool,
    pub rebuild_n: usize,
    /// What the held data is rebuilt from now: the components' number and how many.
    rebuilt_for: Option<(ResultId, usize)>,
    /// Hot pixels of the held data, worked out once for it; and of data rebuilt from full-size
    /// components, at their binning.
    hot_mask: Option<(usize, Vec<bool>)>,
    hot_extra: Option<(usize, Vec<bool>)>,
    prep_job: Option<(Arc<AtomicBool>, mpsc::Receiver<Result<(Held, Option<Held>, (bool, usize)), String>>, Arc<fourd::Progress>)>,
    job: Option<Job>,
    note: Option<String>,
    /// The summed image the file opened with, whose description the detector images share.
    base: Option<Arc<Loaded>>,
    pub dets: Vec<Det>,
    /// The detector that makes the scan image.
    pub active: usize,
    pub tool: Option<NewDet>,
    /// A polygon being clicked out: which detector.
    open_poly: Option<usize>,
    /// The detector pixels the image shown was made with, and from which detector.
    made: Option<(usize, Arc<Detector>)>,
    /// The chosen detector's pixels, kept while nothing they depend on changes.
    region: Option<(RegionFor, Arc<Detector>)>,
    image_job: Option<ImageJob>,
    /// Each scan position's sum over the whole pattern, for detectors covering most of it; of
    /// which held data. Made once off the window's thread.
    totals: Option<(std::sync::Weak<Held>, Arc<Vec<f32>>)>,
    totals_job: Option<(std::sync::Weak<Held>, mpsc::Receiver<Vec<f32>>)>,
    com_job: Option<ComJob>,
    image: Vec<f32>,
    version: u64,
    pub pz: PanZoom,
    tex: Option<egui::TextureHandle>,
    /// What the pattern texture shows: the scan positions picked (or all), what it was made from,
    /// the look (as a hash).
    tex_for: Option<(Option<[usize; 4]>, PatternFrom, u64)>,
    /// The scan positions whose patterns are summed on the pattern pane, clicked or dragged out on
    /// the scan image (rows `pick[0]..pick[2]`, columns `pick[1]..pick[3]`); `None` for all.
    pub pick: Option<[usize; 4]>,
    /// A drag on the scan image: where it started, in scan positions.
    scan_drag: Option<Vec2>,
    /// The pattern pixels picked on the pattern, clicked or dragged out: [x0, y0, x1, y1] in full
    /// pattern pixels; `None` for the whole pattern. They make the image while `active` is PICKED.
    pub pat_pick: Option<[f64; 4]>,
    /// A drag on the pattern: where it started, in full pattern pixels.
    pat_drag: Option<[f64; 2]>,
    /// The sum of the patterns picked (when more than one), of which held data, kept as the start
    /// for the next as a rectangle is dragged out; and one being made.
    pick_sum: Option<([usize; 4], std::sync::Weak<Held>, Arc<Vec<f64>>)>,
    pick_job: Option<([usize; 4], std::sync::Weak<Held>, mpsc::Receiver<Vec<f64>>)>,
    /// While the patterns are being read: the one picked on the scan image, read from the file
    /// (row, column), and one being read.
    early: Option<([usize; 2], Vec<f32>)>,
    early_job: Option<([usize; 2], mpsc::Receiver<Result<Vec<f32>, String>>)>,
    /// The scan image being drawn is the 4D view's scan pane.
    pub scan_pane: bool,
    grab: Option<(usize, Part)>,
    pub source: Source,
    /// The histogram of the pattern shown, over its automatic range, for its contrast control.
    pub pat_hist: Vec<u32>,
    /// What the image shown was made from, when it was a component.
    shown_comp: Option<usize>,
    /// The held data as a matrix, kept for further runs.
    prepared: Option<MatrixCell>,
    /// The matrix being made in the background: done yet, and how far it has got.
    premaking: Option<(Arc<AtomicBool>, Arc<fourd::Progress>, Arc<AtomicBool>)>,
    comps: Option<Arc<Reduced>>,
    comp_job: Option<CompJob>,
    comp_note: Option<String>,
    /// Components asked for.
    pub want: usize,
    /// The components' pattern pictures, for the strip in the bar.
    comp_tex: Vec<egui::TextureHandle>,
    /// The image filters are shown and run on the virtual image.
    pub filters: bool,
    /// Measuring is on the pattern pane (the last pane pressed), not the scan image.
    pub on_pattern: bool,
    /// Whether the right column was open before the 4D file, to put back after it.
    col_was: Option<bool>,
    /// The bright disc's radius in full pattern pixels, for measuring in mrad.
    pub disc_r: Option<f64>,
    /// The Merlin Quad's cross left out, and its half-width in pixels.
    pub cross: bool,
    pub cross_width: usize,
    /// The centre of mass, and the detector pixels it was made over.
    com: Option<(Arc<Detector>, bool, Com)>,
    /// The turn (degrees) and mirroring from the pattern's axes to the scan's; found when `None`.
    pub turn: Option<(f64, bool)>,
    /// What the CoM image shown was made with.
    com_shown: Option<(ComKind, bool, u64, u64, bool)>,
    /// iCoM or iDPC being integrated off the window's thread (three FFTs: 0.2-0.4 s at 1024²),
    /// for that `com_shown` key.
    int_job: Option<((ComKind, bool, u64, u64, bool), mpsc::Receiver<Vec<f32>>)>,
    /// The microscope's record, and the beam energy (kV), convergence semi-angle (mrad) and scan
    /// step (pm) SSB uses, filled in from it.
    mic: Microscope,
    pub kv: f64,
    pub mrad: f64,
    pub step_pm: f64,
    pub defocus_nm: f64,
    /// Two-fold astigmatism (nm, degrees), three-fold astigmatism (nm, degrees), spherical
    /// aberration (µm).
    pub astig: (f64, f64),
    pub trefoil: (f64, f64),
    pub cs_um: f64,
    ssb: Option<Arc<Vec<f32>>>,
    /// SSB's first step, kept while the held data and mask stay the same.
    ssb_prep: Option<Arc<ssb::Prepared>>,
    /// The settings the SSB image was made with.
    ssb_key: Option<SsbKey>,
    ssb_job: Option<SsbJob>,
    /// The mask changed while the SSB phase was shown: it is made again.
    ssb_again: bool,
    /// Why centring or binning couldn't be done, shown where its bar was.
    prep_note: Option<String>,
    guess_job: Option<GuessJob>,
    ssb_note: Option<String>,
    /// Runs to start again on the new mask (`mask_changed`).
    again: Vec<Again>,
    ssb_shown: bool,
}

impl FourDUi {
    /// Stop PCA, NMF, SSB and the probe guess, which work on the held data and its mask, so that
    /// what they make from data that has since changed never arrives.
    fn stop_data_jobs(&mut self) {
        let stops = [self.comp_job.take().map(|j| j.stop), self.ssb_job.take().map(|j| j.stop), self.guess_job.take().map(|j| j.0)];
        for s in stops.into_iter().flatten() {
            s.store(true, Ordering::Relaxed);
        }
    }

    /// The pixels left out changed (hot pixels, the cross): PCA, NMF and SSB's first steps are made
    /// again without them, and an SSB phase on screen is made again rather than staying as if
    /// current.
    /// One running is started again on the new mask: a first run was stopped without a word.
    fn mask_changed(&mut self) {
        self.again.extend(self.comp_job.as_ref().map(|j| Again::Reduce(j.method)));
        self.again.extend(self.ssb_job.as_ref().map(|_| Again::Ssb));
        self.again.extend(self.guess_job.as_ref().map(|_| Again::Guess));
        self.again.dedup();
        self.stop_data_jobs();
        self.stop_premaking();
        self.made = None;
        drop_later(self.prepared.take());
        drop_later(self.ssb_prep.take());
        drop_later(self.ssb_prep_full.take());
        drop_later(self.prep_full.lock().unwrap().take());
        self.ssb_key = None;
        self.ssb_again = self.source == Source::Ssb && !self.again.contains(&Again::Ssb);
    }

    /// Stop the full-size result being made: what it is for has changed or gone.
    fn stop_full_job(&mut self) {
        for slot in 0..2 {
            self.stop_full_slot(slot);
        }
    }

    /// Stop the full-size result being made in `slot`, if any.
    fn stop_full_slot(&mut self, slot: usize) {
        if let Some(j) = self.full_job[slot].take() {
            j.stop.store(true, Ordering::Relaxed);
        }
    }

    /// The full-size result for `key` in `slot` (0 for the image, 1 for the pattern): made, or
    /// made off the window's thread by `make` once `key` has been wanted, with nothing being
    /// dragged, for `SETTLE`; `None` until then, or if it was stopped.
    fn full_result(&mut self, slot: usize, key: FullKey, ctx: &egui::Context, make: impl FnOnce(Stop) -> Result<FullOut, String> + Send + 'static) -> Option<Arc<FullOut>> {
        if let Some(job) = &self.full_job[slot] {
            match job.rx.try_recv() {
                Ok(r) => {
                    // Stopped, or failed: not tried again until something changes.
                    self.full_done[slot] = Some((job.key.clone(), Arc::new(r.unwrap_or(FullOut::Stopped))));
                    self.full_job[slot] = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(50)),
                // It ended without a result (it failed): not tried again for this key.
                Err(mpsc::TryRecvError::Disconnected) => {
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
            if let Some(j) = self.full_job[slot].take() {
                j.stop.store(true, Ordering::Relaxed);
            }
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
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let (st, c2) = (Stop::flag(stop.clone()), ctx.clone());
        std::thread::spawn(move || {
            let r = fourd::for_the_view(|| make(st));
            let _ = tx.send(r);
            c2.request_repaint();
        });
        self.full_job[slot] = Some(FullJob { key, stop, rx });
        None
    }

    /// The full-size data that goes with the held data, when the held data is binned and is not
    /// rebuilt from components.
    fn twin(&self) -> Option<Arc<Held>> {
        let h = self.held.as_ref()?;
        self.full.clone().filter(|f| self.rebuilt_for.is_none() && !h.is_rebuilt() && f.det != h.det)
    }

    /// Stop making PCA and NMF's matrix in the background: its data has changed or gone. It stays
    /// listed until it has stopped, so that two are never made at once.
    fn stop_premaking(&mut self) {
        if let Some((_, _, s)) = &self.premaking {
            s.store(true, Ordering::Relaxed);
        }
    }

    /// Forget everything made from the held data, which has just changed.
    fn forget_results(&mut self) {
        self.stop_full_job();
        self.full_done = Default::default();
        self.full_shown = None;
        drop_later(self.ssb_prep_full.take());
        drop_later(self.prep_full.lock().unwrap().take());
        self.stop_data_jobs();
        self.stop_premaking();
        self.rebuild = false;
        self.rebuilt_for = None;
        self.hot_mask = None;
        self.hot_extra = None;
        self.made = None;
        self.region = None;
        self.image_job = None;
        self.com_job = None;
        drop_later(self.prepared.take());
        self.comps = None;
        self.comp_tex.clear();
        self.com = None;
        self.com_shown = None;
        drop_later(self.ssb_prep.take());
        self.ssb_key = None;
        self.ssb = None;
        self.tex_for = None;
        if !matches!(self.source, Source::Detector | Source::Com(_) | Source::Dpc(_)) {
            self.source = Source::Detector;
        }
    }

    /// The chosen detector's pattern pixels on the held data, the mask's left out; worked out
    /// again only when the detector, the held data or the mask changes.
    fn region(&mut self) -> Option<Arc<Detector>> {
        let held = self.held.clone()?;
        let shape = self.chosen_shape()?;
        let hot_on = self.hot && [&self.hot_mask, &self.hot_extra].into_iter().flatten().any(|(b, _)| *b == held.bin);
        let key = RegionFor { active: self.active, shape: shape.clone(), held: Arc::downgrade(&held), mask: (self.cross, self.cross_width, hot_on) };
        if let Some((k, r)) = &self.region {
            if k.same(&key) {
                return Some(r.clone());
            }
        }
        let mask = self.mask(held.bin);
        let r = Arc::new(shape.pixels(held.det, held.bin, mask.as_deref()));
        self.region = Some((key, r.clone()));
        Some(r)
    }

    /// The chosen detector's shape: a listed one, or (PICKED) the pattern pixels picked, the
    /// whole pattern while none are.
    fn chosen_shape(&self) -> Option<DetShape> {
        if self.active != PICKED {
            return self.dets.get(self.active).map(|d| d.shape.clone());
        }
        let h = self.held.as_ref()?;
        let [x0, y0, x1, y1] = self.pat_pick.unwrap_or([0.0, 0.0, (h.det[1] * h.bin) as f64, (h.det[0] * h.bin) as f64]);
        Some(DetShape::Region(ShapeKind::Rect, vec![[x0, y0], [x1, y1]]))
    }

    /// The image shows each pattern's sum: the whole pattern picked, as after reading.
    fn shows_sum(&self) -> bool {
        self.source == Source::Detector && self.active == PICKED && self.pat_pick.is_none()
    }

    /// What the pattern pixels picked are called: the sum, one pixel, or a rectangle of them.
    fn pick_label(&self) -> String {
        let bin = self.held.as_ref().map_or(1, |h| h.bin) as f64;
        match self.pat_pick {
            None => "Sum".into(),
            Some([x0, y0, x1, y1]) if x1 - x0 <= bin && y1 - y0 <= bin => format!("Pixel ({x0}, {y0})"),
            Some([x0, y0, x1, y1]) => format!("Pixels {x0}–{}, {y0}–{}", x1 - 1.0, y1 - 1.0),
        }
    }

    /// Take detector `i` away. The picked pixels make the image if it was the chosen one.
    fn remove_det(&mut self, i: usize) {
        if i >= self.dets.len() {
            return;
        }
        self.dets.remove(i);
        self.made = None;
        self.open_poly = None;
        if self.active == i {
            self.active = PICKED;
        } else if self.active != PICKED && self.active > i {
            self.active -= 1;
        }
    }

    /// The sum of the patterns at scan positions `r` of `held`, once made: off the window's
    /// thread, from the last sum made (a rectangle being dragged out changes a strip at a time).
    fn pick_pattern(&mut self, held: &Arc<Held>, r: [usize; 4], ctx: &egui::Context) -> Option<Arc<Vec<f64>>> {
        let w = Arc::downgrade(held);
        if let Some((jr, jw, rx)) = &self.pick_job {
            match rx.try_recv() {
                Ok(sum) => {
                    if jw.ptr_eq(&w) {
                        self.pick_sum = Some((*jr, jw.clone(), Arc::new(sum)));
                    }
                    self.pick_job = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(16)),
                Err(mpsc::TryRecvError::Disconnected) => self.pick_job = None,
            }
        }
        let ready = self.pick_sum.as_ref().filter(|(pr, pw, _)| *pr == r && pw.ptr_eq(&w)).map(|(_, _, s)| s.clone());
        if ready.is_none() && self.pick_job.is_none() {
            let from = self.pick_sum.as_ref().filter(|(_, pw, _)| pw.ptr_eq(&w)).map(|(pr, _, s)| (*pr, s.clone()));
            let (tx, rx) = mpsc::channel();
            let (h2, c2) = (held.clone(), ctx.clone());
            std::thread::spawn(move || {
                let sum = fourd::for_the_view(|| h2.patterns_sum(r, from.as_ref().map(|(pr, s)| (*pr, s.as_slice()))));
                let _ = tx.send(sum);
                c2.request_repaint();
            });
            self.pick_job = Some((r, w, rx));
            // A full-size sum for the last rectangle would hold the cores up.
            self.stop_full_slot(1);
        }
        ready
    }

    /// What an SSB image made now would depend on, beyond its first step.
    fn ssb_settings(&self) -> SsbKey {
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
    fn mask(&self, bin: usize) -> Option<Vec<bool>> {
        let file = self.cube.as_ref()?.mask_binned(bin, self.cross.then_some(self.cross_width));
        let hot = [&self.hot_mask, &self.hot_extra].into_iter().flatten().find(|(b, _)| *b == bin && self.hot).map(|(_, m)| m);
        match (file, hot) {
            (Some(f), Some(h)) if f.len() == h.len() => Some(f.iter().zip(h).map(|(a, b)| *a || *b).collect()),
            (None, Some(h)) => Some(h.clone()),
            (f, _) => f,
        }
    }
}

/// Whether a loaded image is a 4D-STEM file's: its only channel is the summed counts.
pub(crate) fn is_4d(l: &Loaded) -> bool {
    let ext = l.path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
    matches!(ext.as_deref(), Some("mib" | "hdf5" | "h5" | "hspy")) && l.meta.channels == ["Sum"]
}

/// A first bright-field disc and annular dark-field ring from the mean pattern's bright disc
/// (`fourd::bright_disc`): the disc on it, the ring from 1.5 to 4 times its radius.
fn first_detectors(mean: &[f32], det: [usize; 2], bin: usize) -> Vec<Det> {
    let (c, r) = fourd::bright_disc(mean, det).unwrap_or(([det[1] as f64 / 2.0, det[0] as f64 / 2.0], (det[0].min(det[1]) as f64 / 8.0).max(2.0)));
    let b = bin.max(1) as f64;
    let (c, r) = ([c[0] * b, c[1] * b], r.max(2.0) * b);
    vec![Det { shape: DetShape::Ring { c, r0: 0.0, r1: r }, colour: 0 }, Det { shape: DetShape::Ring { c, r0: r * 1.5, r1: r * 4.0 }, colour: 1 }]
}

impl App {
    /// Once a frame: start reading a newly shown 4D file, take in what was read, and keep the
    /// scan image in step with the chosen detector.
    pub(crate) fn fourd_step(&mut self, ctx: &egui::Context) {
        let shown = self.shown.clone().filter(|s| self.sel_entry().is_some_and(|e| e.key == s.key));
        let Some(s) = shown.filter(|s| is_4d(s) || self.fourd.key == Some(s.key)) else {
            self.fourd_forget();
            return;
        };
        if self.fourd.key != Some(s.key) {
            self.fourd_forget();
            self.fourd.col_was = Some(self.col.open);
            self.col.open = false;
            let f = &mut self.fourd;
            f.key = Some(s.key);
            f.base = Some(s.clone());
            f.pz = PanZoom::default();
            let (path, done, stop) = (s.path.clone(), Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
            let (tx, rx) = mpsc::channel();
            let total = s.meta.w * s.meta.h;
            let live: Arc<Vec<AtomicU32>> = Arc::new(s.data.iter().take(total).map(|v| AtomicU32::new(v.to_bits())).collect());
            let (d2, s2, c2, l2) = (done.clone(), stop.clone(), ctx.clone(), live.clone());
            let bin = Arc::new(AtomicUsize::new(0));
            let b2 = bin.clone();
            let cube_slot = Arc::new(std::sync::Mutex::new(None::<(Arc<Cube>, Microscope)>));
            let slot2 = cube_slot.clone();
            std::thread::spawn(move || fourd::in_background(move || {
                let r = hold_file(&path, &d2, &s2, &slot2, &l2, &b2);
                let _ = tx.send(r);
                c2.request_repaint();
            }));
            f.job = Some(Job { done, total, bin, stop, rx, live, shown_at: Instant::now() });
            if f.want == 0 {
                f.want = 8;
            }
            (f.kv, f.mrad, f.step_pm) = (200.0, 20.0, 50.0);
            f.cube_slot = Some(cube_slot);
            return;
        }
        let f = &mut self.fourd;
        if f.cube.is_none() {
            if let Some((c, mic)) = f.cube_slot.as_ref().and_then(|m| m.lock().unwrap().clone()) {
                // A Merlin Quad's raw frames have no mask of their own: the cross is left out.
                (f.cross, f.cross_width) = (c.quad && c.mask.is_none(), 1);
                f.mic = mic;
                f.kv = f.mic.volts.map_or(f.kv, |v| v / 1e3);
                f.mrad = f.mic.semi_angle.map_or(f.mrad, |a| a * 1e3);
                f.step_pm = f.mic.step_m.or(c.scan_step.as_ref().filter(|s| s.unit == "nm").map(|s| s.size * 1e-9)).map_or(f.step_pm, |m| m * 1e12);
                f.defocus_nm = f.mic.defocus_m.map_or(0.0, |d| d * 1e9);
                f.cube = Some(c);
            }
        }
        if let Some(job) = &mut f.job {
            if job.shown_at.elapsed() > Duration::from_millis(250) && job.done.load(Ordering::Relaxed) > 0 {
                job.shown_at = Instant::now();
                let sums: Vec<f32> = job.live.iter().map(|v| f32::from_bits(v.load(Ordering::Relaxed))).collect();
                self.fourd_show(sums);
                return;
            }
        }
        let f = &mut self.fourd;
        if let Some(job) = &f.job {
            match job.rx.try_recv() {
                Ok(Ok((held, full))) => {
                    f.raw_full = full.map(Arc::new);
                    f.full = f.raw_full.clone();
                    if f.dets.is_empty() {
                        f.dets = first_detectors(&held.mean, held.det, held.bin);
                        f.active = PICKED;
                    }
                    let held = Arc::new(held);
                    f.disc_r = fourd::bright_disc(&held.mean, held.det).map(|(_, r)| r * held.bin as f64);
                    f.raw_held = Some(held.clone());
                    f.data_held = Some(held.clone());
                    f.held = Some(held);
                    f.applied = (false, 1);
                    f.rebuilt_for = None;
                    f.job = None;
                    f.made = None;
                }
                Ok(Err(e)) => {
                    f.note = Some(e);
                    f.job = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(100)),
                Err(mpsc::TryRecvError::Disconnected) => f.job = None,
            }
        }
        // The 4D filters: hot pixels for the held data, and a new copy when centring or binning
        // changes.
        if let Some(h) = f.data_held.clone() {
            // Found when switched on; when switched off, PCA, NMF and SSB are made again with
            // the hot pixels back in.
            let stale = if f.hot { f.hot_mask.as_ref().is_none_or(|(b, m)| *b != h.bin || m.len() != h.det[0] * h.det[1]) } else { f.hot_mask.is_some() };
            if stale {
                f.hot_mask = f.hot.then(|| (h.bin, prep::hot_pixels(&h.mean, h.det, 5.0)));
                f.mask_changed();
            }
        }
        // Data rebuilt from full-size components is at another binning: its hot pixels, from the
        // full-size patterns' mean, without starting PCA, NMF and SSB again (which the change
        // of binning did each time Rebuild was switched on or off).
        let other = f.held.clone().filter(|h| f.hot && f.data_held.as_ref().is_some_and(|d| d.bin != h.bin));
        match other {
            Some(h) if f.hot_extra.as_ref().is_none_or(|(b, m)| *b != h.bin || m.len() != h.det[0] * h.det[1]) => {
                let mean = f.full.as_ref().filter(|t| t.bin == h.bin && t.det == h.det).map_or(&h.mean, |t| &t.mean);
                f.hot_extra = Some((h.bin, prep::hot_pixels(mean, h.det, 5.0)));
            }
            None => f.hot_extra = None,
            _ => {}
        }
        for a in std::mem::take(&mut self.fourd.again) {
            match a {
                Again::Reduce(m) => self.fourd_reduce(m),
                Again::Ssb => self.fourd_ssb(),
                Again::Guess => self.fourd_guess(),
            }
        }
        let f = &mut self.fourd;
        // Stop on centring or binning: the filters go back to what the data has at once. The copy
        // being made stops within moments; nothing new starts until it has (two copies at once
        // could take twice the memory), and what it sends is thrown away.
        let stopping = f.prep_job.as_ref().is_some_and(|(s, _, _)| s.load(Ordering::Relaxed));
        if stopping {
            (f.centre, f.bin) = f.applied;
        }
        if let Some((_, rx, _)) = &f.prep_job {
            match rx.try_recv() {
                Ok(_) if stopping => {
                    f.prep_job = None;
                    f.next_twin = None;
                }
                Ok(Ok((held, _, applied))) => {
                    let held = Arc::new(held);
                    // The full-size copy to go with it follows (`twin_job`).
                    if let Some((_, _, s)) = f.twin_job.take() {
                        s.store(true, Ordering::Relaxed);
                    }
                    f.twin_job = f.next_twin.take();
                    f.full = None;
                    f.data_held = Some(held.clone());
                    f.held = Some(held);
                    f.rebuilt_for = None;
                    f.applied = applied;
                    f.prep_job = None;
                    f.forget_results();
                }
                Ok(Err(e)) => {
                    // Said where the bar was; the filter goes back, so that it isn't tried again
                    // every frame.
                    f.prep_note = Some(e);
                    (f.centre, f.bin) = f.applied;
                    f.prep_job = None;
                    f.next_twin = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(100)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    (f.centre, f.bin) = f.applied;
                    f.prep_job = None;
                    f.next_twin = None;
                }
            }
        } else if let Some(raw) = f.raw_held.clone().filter(|_| (f.centre, f.bin.max(1)) != f.applied) {
            let want = (f.centre, f.bin.max(1));
            if want == (false, 1) {
                // Nothing to make: back to the copy as read.
                if let Some((_, _, s)) = f.twin_job.take() {
                    s.store(true, Ordering::Relaxed);
                }
                f.full = f.raw_full.clone();
                f.data_held = Some(raw.clone());
                f.held = Some(raw);
                f.rebuilt_for = None;
                f.applied = want;
                f.forget_results();
            } else {
                let stop = Arc::new(AtomicBool::new(false));
                let st = Stop::flag(stop.clone());
                f.prep_note = None;
                // The pixels left out (hot pixels, the cross) don't count where each pattern's
                // disc is: a raw Merlin Quad's cross through it under-corrected the drift.
                let mask = f.mask(raw.bin);
                let raw_full = f.raw_full.clone();
                let (tx, rx) = mpsc::channel();
                let (ftx, frx) = mpsc::channel();
                let progress = fourd::Progress::new();
                let pg = progress.clone();
                let c2 = ctx.clone();
                std::thread::spawn(move || fourd::in_background_with(Some(pg), move || {
                    let mut shift: Option<Vec<(f64, f64)>> = None;
                    let r = (|| -> Result<(Held, Option<Held>, (bool, usize)), String> {
                        let mut h: Option<Held> = None;
                        if want.0 {
                            fourd::report(0.0, "Centring patterns");
                            let (c, r) = fourd::bright_disc(&raw.mean, raw.det).ok_or("Centre patterns: no bright disc found to centre on")?;
                            let disc = Detector::ring(raw.det, c[0], c[1], 0.0, r).without(mask.as_deref());
                            let s = prep::descan(&raw, &disc);
                            // Centred and binned in one pass, without a centred copy.
                            h = Some(raw.shifted_binned_while(&s, want.1, &st).ok_or("stopped")?);
                            shift = Some(s);
                        } else if want.1 > 1 {
                            fourd::report(0.5, "Binning patterns");
                            h = Some(raw.binned_while(want.1, &st).ok_or("stopped")?);
                        }
                        Ok((h.ok_or("nothing to do")?, None, want))
                    })();
                    let ok = r.is_ok();
                    let _ = tx.send(r);
                    c2.request_repaint();
                    // Then the full-size copy, sent once made: its frames are moved and binned as
                    // they are read, so only its mean pattern is made again (a pass over every
                    // frame, which the binned copy doesn't wait for).
                    let Some(rf) = raw_full.filter(|_| ok) else { return };
                    let hf = (|| -> Option<Held> {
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
                    })();
                    let _ = ftx.send(hf);
                    c2.request_repaint();
                }));
                f.next_twin = Some((want, frx, stop.clone()));
                f.prep_job = Some((stop, rx, progress));
            }
        }
        // The full-size copy after the 4D filters, once made: the full-size results start again
        // from it.
        // PCA, NMF or SSB that finished binned before it came are then made again at full size.
        let (mut late_comps, mut late_ssb) = (None, false);
        if let Some((want, rx, _)) = &f.twin_job {
            match rx.try_recv() {
                Ok(hf) => {
                    if *want == f.applied {
                        f.full = hf.map(Arc::new);
                        f.stop_full_job();
                        f.full_done = Default::default();
                        f.full_shown = None;
                        if f.twin().is_some() {
                            let data = f.data_held.as_ref();
                            late_comps = f.comps.as_ref().filter(|c| f.comp_job.is_none() && data.is_some_and(|d| c.det == d.det && c.bin == d.bin)).map(|c| c.method);
                            late_ssb = f.ssb.is_some() && !f.ssb_full && f.ssb_job.is_none() && f.ssb_key == Some(f.ssb_settings());
                        }
                    }
                    f.twin_job = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => f.twin_job = None,
            }
        }
        // Components arriving: binned, then made again from the full-size patterns, which replace
        // the binned ones while those are still the ones shown.
        let mut comps_full = late_comps;
        if let Some(job) = &f.comp_job {
            match job.rx.try_recv() {
                Ok(Ok((_prep, r))) if job.full.is_some() => {
                    let follows = job.full.zip(f.comps.as_ref()).is_some_and(|(from, c)| from == c.id);
                    if follows {
                        f.comp_tex.clear();
                        f.tex_for = None;
                        f.comps = Some(Arc::new(r));
                        f.shown_comp = None;
                    }
                    f.comp_job = None;
                }
                Ok(Ok((_prep, r))) => {
                    comps_full = Some(r.method);
                    f.comp_tex.clear();
                    f.tex_for = None;
                    f.comps = Some(Arc::new(r));
                    f.comp_job = None;
                    f.comp_note = None;
                    f.source = Source::Component(0);
                    f.shown_comp = None;
                }
                Ok(Err(e)) => {
                    f.comp_note = Some(e);
                    f.comp_job = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(100)),
                Err(mpsc::TryRecvError::Disconnected) => f.comp_job = None,
            }
        }
        if let Some(m) = comps_full {
            self.fourd_reduce_full(m);
        }
        let f = &mut self.fourd;
        if f.premaking.as_ref().is_some_and(|(d, _, _)| d.load(Ordering::Relaxed)) {
            f.premaking = None;
        }
        // PCA and NMF's matrix, made in the background once the data has settled; a new one only
        // when the last has finished. Making it can't be stopped, and two at once (Hot pixels
        // ticked, or the Cross dragged, while one was being made) each took a full copy, the
        // second finding the graphics card already full.
        if f.prepared.is_none() && f.premaking.is_none() && f.data_held.is_some() && f.job.is_none() && f.prep_job.is_none() && f.comp_job.is_none() {
            self.fourd_premake();
        }
        let f = &mut self.fourd;
        // Each scan position's total, for big detectors, once for each held data read as is.
        if let Some(h) = f.held.clone().filter(|h| !h.is_rebuilt()) {
            let w = Arc::downgrade(&h);
            if let Some((jw, rx)) = &f.totals_job {
                match rx.try_recv() {
                    Ok(t) => {
                        if jw.ptr_eq(&w) {
                            f.totals = Some((w.clone(), Arc::new(t)));
                        }
                        f.totals_job = None;
                    }
                    Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(50)),
                    Err(mpsc::TryRecvError::Disconnected) => f.totals_job = None,
                }
            }
            let have = f.totals.as_ref().is_some_and(|(tw, _)| tw.ptr_eq(&w)) || f.totals_job.as_ref().is_some_and(|(jw, _)| jw.ptr_eq(&w));
            if !have && f.job.is_none() {
                let (tx, rx) = mpsc::channel();
                let c2 = ctx.clone();
                std::thread::spawn(move || {
                    let t = fourd::for_the_view(|| h.totals());
                    let _ = tx.send(t);
                    c2.request_repaint();
                });
                f.totals_job = Some((w, rx));
            }
        }
        // A guess at the probe arriving: its settings filled in, then SSB with them.
        let mut run_ssb = false;
        if let Some((_, rx, _)) = &f.guess_job {
            match rx.try_recv() {
                Ok(Ok((o, prep, turn))) => {
                    f.defocus_nm = o.defocus;
                    f.astig = o.astig;
                    f.trefoil = o.trefoil;
                    f.cs_um = o.cs * 1e-3;
                    f.turn = Some(turn);
                    f.ssb_prep = Some(prep);
                    f.guess_job = None;
                    run_ssb = true;
                }
                Ok(Err(e)) => {
                    f.ssb_note = Some(e);
                    f.guess_job = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(100)),
                Err(mpsc::TryRecvError::Disconnected) => f.guess_job = None,
            }
        }
        if run_ssb {
            self.fourd_ssb();
            self.fourd.source = Source::Ssb;
        }
        let f = &mut self.fourd;
        // SSB arriving: binned, then made again from the full-size patterns.
        let mut ssb_full = late_ssb;
        if let Some(job) = &f.ssb_job {
            match job.rx.try_recv() {
                Ok(Ok((phase, _, prep))) if job.full => {
                    // The first step doesn't depend on the settings: kept either way.
                    f.ssb_prep_full = Some(prep);
                    if job.key == f.ssb_settings() {
                        f.ssb = Some(Arc::new(phase));
                        f.ssb_full = true;
                        f.ssb_shown = false;
                    }
                    f.ssb_job = None;
                }
                Ok(Ok((phase, turn, prep))) => {
                    ssb_full = f.twin().is_some();
                    f.ssb_full = false;
                    f.ssb = Some(Arc::new(phase));
                    f.turn = Some(turn);
                    f.ssb_prep = Some(prep);
                    f.ssb_key = Some(job.key);
                    f.ssb_job = None;
                    f.ssb_note = None;
                    f.source = Source::Ssb;
                    f.ssb_shown = false;
                }
                Ok(Err(e)) => {
                    f.ssb_note = Some(e);
                    f.ssb_job = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(100)),
                Err(mpsc::TryRecvError::Disconnected) => f.ssb_job = None,
            }
        }
        if ssb_full {
            self.fourd_ssb_on(true);
        }
        let f = &mut self.fourd;
        // The data rebuilt from the first n components, in the held data's place: before the centre
        // of mass, DPC and SSB, which return early and were never given it.
        let want_rebuilt = match (&f.comps, f.rebuild) {
            (Some(r), true) => Some((r.id, f.rebuild_n.clamp(1, r.patterns.len().max(1)))),
            _ => None,
        };
        if want_rebuilt != f.rebuilt_for {
            f.held = match (want_rebuilt, &f.comps) {
                (Some((_, n)), Some(r)) => Some(Arc::new(r.rebuilt(n))),
                _ => f.data_held.clone(),
            };
            f.rebuilt_for = want_rebuilt;
            // SSB and Guess were working on the data as it was. (PCA and NMF use the data before
            // rebuilding, and the hot pixels are the detector's: both stay.)
            for s in [f.ssb_job.take().map(|j| j.stop), f.guess_job.take().map(|j| j.0)].into_iter().flatten() {
                s.store(true, Ordering::Relaxed);
            }
            f.made = None;
            f.region = None;
            f.image_job = None;
            f.com_job = None;
            f.com = None;
            f.com_shown = None;
            drop_later(f.ssb_prep.take());
            drop_later(f.ssb_prep_full.take());
            f.stop_full_job();
            f.full_shown = None;
            f.ssb_key = None;
            f.ssb = None;
            f.tex_for = None;
            if f.source == Source::Ssb {
                f.source = Source::Detector;
            }
        }
        if let (Source::Ssb, Some(phase)) = (f.source, f.ssb.clone()) {
            // Settings changed since: run step two again (a tenth of a second); the mask: both.
            // A full-size run going on for other settings gives way to a binned run for these.
            let busy = f.ssb_job.as_ref().is_some_and(|j| !j.full || j.key == f.ssb_settings());
            if !busy && (f.ssb_again || f.ssb_key.is_some_and(|k| k != f.ssb_settings())) {
                f.ssb_again = false;
                self.fourd_ssb();
                return;
            }
            let f = &mut self.fourd;
            if !f.ssb_shown {
                f.ssb_shown = true;
                f.made = None;
                f.shown_comp = None;
                f.com_shown = None;
                self.fourd_show((*phase).clone());
            }
            return;
        }
        let f = &mut self.fourd;
        f.ssb_shown = false;
        // The centre of mass over the chosen detector's area.
        let field = match f.source {
            Source::Com(k) => Some((k, false)),
            Source::Dpc(k) => Some((k, true)),
            _ => None,
        };
        if let (Some((kind, quadrants)), Some(held)) = (field, f.held.clone()) {
            let Some(region) = f.region() else { return };
            let Some(shape) = f.chosen_shape() else { return };
            let w = Arc::downgrade(&held);
            // A centre of mass finished off the window's thread.
            if let Some(job) = &f.com_job {
                match job.rx.try_recv() {
                    Ok((c, turn)) => {
                        if job.held.ptr_eq(&w) {
                            f.com = Some((job.region.clone(), job.quadrants, c));
                            if f.turn.is_none() {
                                f.turn = Some(turn);
                            }
                            f.com_shown = None;
                        }
                        f.com_job = None;
                    }
                    Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(Duration::from_millis(16)),
                    Err(mpsc::TryRecvError::Disconnected) => f.com_job = None,
                }
            }
            let fresh = f.com.as_ref().is_some_and(|(r, q, _)| (Arc::ptr_eq(r, &region) || **r == *region) && *q == quadrants) && f.turn.is_some();
            if !fresh && f.com_job.is_none() {
                // The quadrants meet at the detector's centre (a ring's), else at the bright disc's.
                let b = held.bin as f64;
                let centre = match &shape {
                    DetShape::Ring { c, .. } => [c[0] / b, c[1] / b],
                    _ => fourd::bright_disc(&held.mean, held.det).map_or([held.det[1] as f64 / 2.0, held.det[0] as f64 / 2.0], |(c, _)| c),
                };
                let (tx, rx) = mpsc::channel();
                let (h2, r2, c2) = (held.clone(), region.clone(), ctx.clone());
                std::thread::spawn(move || {
                    let out = fourd::for_the_view(|| {
                        let c = if quadrants { com::dpc(&h2, &r2, centre) } else { com::com(&h2, &r2) };
                        let turn = com::best_turn(&c.x, &c.y, h2.scan);
                        (c, turn)
                    });
                    let _ = tx.send(out);
                    c2.request_repaint();
                });
                f.com_job = Some(ComJob { region, quadrants, held: w, rx });
                f.stop_full_slot(0);
            }
            // Made again from the full-size patterns once still, when the held copy is binned.
            let mut full_com: Option<Arc<FullOut>> = None;
            if fresh && f.com_job.is_none() {
                if let (Some(twin), Some(cube)) = (f.twin(), f.cube.clone()) {
                    let key = FullKey::Com { shape: shape.clone(), quadrants, mask: (f.cross, f.cross_width, f.hot), data: twin.id() };
                    let (cross, hot, sh) = (f.cross.then_some(f.cross_width), f.hot, shape.clone());
                    full_com = f.full_result(0, key, ctx, move |st| {
                        let mask = twin_mask_of(&cube, &twin, cross, hot);
                        let det = sh.pixels(twin.det, twin.bin, mask.as_deref());
                        let b = twin.bin as f64;
                        let centre = match &sh {
                            DetShape::Ring { c, .. } => [c[0] / b, c[1] / b],
                            _ => fourd::bright_disc(&twin.mean, twin.det).map_or([twin.det[1] as f64 / 2.0, twin.det[0] as f64 / 2.0], |(c, _)| c),
                        };
                        let c = if quadrants { com::dpc_while(&twin, &det, centre, &st) } else { com::com_while(&twin, &det, &st) };
                        c.map(FullOut::Com)
                    });
                }
            }
            // Until then, the last one stays.
            let full = matches!(full_com.as_deref(), Some(FullOut::Com(_)));
            let c = match (full_com.as_deref(), &f.com) {
                (Some(FullOut::Com(c)), _) => c,
                (_, Some((_, _, c))) => c,
                _ => return,
            };
            let Some((deg, flip)) = f.turn else { return };
            // The full-size one marked in the pixel count's top bits.
            let key = (kind, quadrants, f.com.as_ref().map_or(0, |(r, _, _)| r.pixels.len() as u64) | (full as u64) << 40, deg.to_bits(), flip);
            if f.com_shown != Some(key) {
                let (x, y) = com::turned(&c.x, &c.y, deg, flip);
                if kind == ComKind::Integrated {
                    // Integrated off the window's thread; the image shown stays until it is done.
                    // One at a time: while the turn is dragged, the latest waits for the one going.
                    let done = match &f.int_job {
                        Some((_, rx)) => match rx.try_recv() {
                            Ok(img) => Some(img),
                            Err(mpsc::TryRecvError::Empty) => return,
                            Err(mpsc::TryRecvError::Disconnected) => None,
                        },
                        None => None,
                    };
                    let was = f.int_job.take().map(|j| j.0);
                    match done {
                        Some(img) if was == Some(key) => {
                            f.com_shown = Some(key);
                            f.made = None;
                            f.shown_comp = None;
                            self.fourd_show(img);
                        }
                        _ => {
                            let (tx, rx) = mpsc::channel();
                            let (scan, c2) = (held.scan, ctx.clone());
                            std::thread::spawn(move || {
                                let _ = tx.send(fourd::for_the_view(|| com::integrate(&x, &y, scan)));
                                c2.request_repaint();
                            });
                            f.int_job = Some((key, rx));
                        }
                    }
                    return;
                }
                let img = match kind {
                    ComKind::X => x,
                    ComKind::Y => y,
                    ComKind::Size => x.iter().zip(&y).map(|(a, b)| a.hypot(*b)).collect(),
                    ComKind::Integrated => unreachable!("integrated above"),
                };
                f.com_shown = Some(key);
                f.made = None;
                f.shown_comp = None;
                self.fourd_show(img);
            }
            return;
        }
        let f = &mut self.fourd;
        // A component's map as the image.
        if let (Source::Component(c), Some(r)) = (f.source, f.comps.clone()) {
            if f.shown_comp != Some(c) {
                if let Some(m) = r.maps.get(c) {
                    f.shown_comp = Some(c);
                    f.made = None;
                    f.com_shown = None;
                    self.fourd_show(m.clone());
                }
            }
            return;
        }
        // The scan image follows the chosen detector. It is made off the window's thread; the
        // image shown stays until the new one is ready, and changes meanwhile wait for it.
        let (Some(held), Some(_)) = (f.held.clone(), f.base.clone()) else { return };
        let Some(want) = f.region() else { return };
        let w = Arc::downgrade(&held);
        let n = held.scan[0] * held.scan[1];
        if let Some(job) = &f.image_job {
            match job.rx.try_recv() {
                Ok(img) => {
                    let (active, det, ok) = (job.active, job.det.clone(), job.held.ptr_eq(&w) && img.len() == n);
                    f.image_job = None;
                    if ok {
                        f.image = img;
                        f.full_shown = None;
                        f.made = Some((active, det));
                        f.shown_comp = None;
                        f.com_shown = None;
                        let img = f.image.clone();
                        self.fourd_show(img);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ctx.request_repaint_after(Duration::from_millis(16));
                    return;
                }
                Err(mpsc::TryRecvError::Disconnected) => f.image_job = None,
            }
        }
        let f = &mut self.fourd;
        let same = f.made.as_ref().is_some_and(|(i, m)| *i == f.active && (Arc::ptr_eq(m, &want) || **m == *want));
        if f.image_job.is_some() {
            return;
        }
        if same {
            // Made again from the full-size patterns once still, when the held copy is binned.
            let (Some(twin), Some(shape), Some(cube)) = (f.twin(), f.chosen_shape(), f.cube.clone()) else { return };
            let key = FullKey::Image { active: f.active, shape: shape.clone(), mask: (f.cross, f.cross_width, f.hot), data: twin.id() };
            if f.full_shown.as_ref() == Some(&key) {
                return;
            }
            let (cross, hot) = (f.cross.then_some(f.cross_width), f.hot);
            let out = f.full_result(0, key.clone(), ctx, move |st| {
                let mask = twin_mask_of(&cube, &twin, cross, hot);
                let det = shape.pixels(twin.det, twin.bin, mask.as_deref());
                // The whole pattern: each pattern's total, quicker than adding its pixels one by one;
                // most of it (the whole less hot pixels, the cross): the totals less what it leaves
                // out (at full size 0.3 s against 0.9).
                let all = twin.det[0] * twin.det[1];
                if det.pixels.len() * 2 > all && det.pixels.iter().all(|(_, w)| *w == 1.0) {
                    let totals = twin.totals_while(&st)?;
                    if det.pixels.len() == all {
                        return Ok(FullOut::Image(totals));
                    }
                    let mut inside = vec![false; all];
                    for (p, _) in &det.pixels {
                        inside[*p as usize] = true;
                    }
                    let out: Vec<(u32, f32)> = (0..all as u32).filter(|p| !inside[*p as usize]).map(|p| (p, 1.0)).collect();
                    let left = twin.images_while(&[&out], &st)?.remove(0);
                    return Ok(FullOut::Image(totals.iter().zip(&left).map(|(t, l)| t - l).collect()));
                }
                twin.images_while(&[&det.pixels], &st).map(|mut v| FullOut::Image(v.remove(0)))
            });
            if let Some(FullOut::Image(img)) = out.as_deref().filter(|o| matches!(o, FullOut::Image(i) if i.len() == n)) {
                f.full_shown = Some(key);
                let img = img.clone();
                self.fourd_show(img);
            }
            return;
        }
        // From the image shown when it is a detector's (any detector's: only the pixels that
        // differ are read), or from the totals, whichever reads less.
        let from = f.made.as_ref().filter(|_| f.image.len() == n).map(|(_, d)| (d.clone(), f.image.clone()));
        let totals = f.totals.as_ref().filter(|(tw, _)| tw.ptr_eq(&w)).map(|(_, t)| t.clone());
        // The whole pattern is quickest from the totals, being made now: the summed image shown
        // while reading stays until then.
        if f.shows_sum() && totals.is_none() && !held.is_rebuilt() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let (h2, d2, c2) = (held.clone(), want.clone(), ctx.clone());
        std::thread::spawn(move || {
            let img = fourd::for_the_view(|| h2.image_of(&d2, from.as_ref().map(|(d, i)| (&**d, i.as_slice())), totals.as_deref().map(|t| t.as_slice())));
            let _ = tx.send(img);
            c2.request_repaint();
        });
        f.image_job = Some(ImageJob { active: f.active, det: want, held: w, rx });
        // A full-size image for the last detector would hold the cores up.
        f.stop_full_slot(0);
    }

    /// Show `data` (one value per scan position) as the file's image, as a new version of it,
    /// with the pixel size set by hand on the file if there is one (it was left off).
    pub(crate) fn fourd_show(&mut self, data: Vec<f32>) {
        let f = &mut self.fourd;
        let Some(base) = f.base.clone() else { return };
        if data.len() != base.meta.w * base.meta.h {
            return;
        }
        f.version += 1;
        let mut meta = base.meta.clone();
        if meta.scale.is_none() && f.step_pm > 0.0 && f.mic.step_m.is_some() {
            (meta.scale, meta.unit) = (Some(f.step_pm / 1000.0), "nm".into());
        }
        let l = loaded_from(base.key, base.channel, base.path.clone(), meta, data, 1, f.version);
        let l = Arc::new(match self.hand_scales.of(&base) {
            Some(nm) => l.with_pixel_size(nm),
            None => l,
        });
        self.gpu.offer_first(&l);
        self.shown = Some(l);
    }

    /// Start SSB on the held data: the bright disc from the mean pattern, the turn as set or from
    /// the centre of mass over the disc.
    fn fourd_ssb(&mut self) {
        self.fourd_ssb_on(false);
    }

    /// SSB as [`App::fourd_ssb`], on the full-size patterns when `full` (after the binned run).
    fn fourd_ssb_on(&mut self, full: bool) {
        let f = &mut self.fourd;
        let Some(held) = (if full { f.twin() } else { f.held.clone() }) else { return };
        if let Some(j) = f.ssb_job.take() {
            j.stop.store(true, Ordering::Relaxed);
        }
        // The full-size data's hot pixels are found on its own mean pattern: in the background.
        let mask = if full { None } else { f.mask(held.bin) };
        let twin_mask = full.then(|| (f.cube.clone(), f.cross.then_some(f.cross_width), f.hot));
        let (turn, kv, mrad, step_pm, df) = (f.turn, f.kv, f.mrad, f.step_pm, f.defocus_nm);
        let (astig, trefoil, cs_um) = (f.astig, f.trefoil, f.cs_um);
        let prepared = if full { f.ssb_prep_full.clone() } else { f.ssb_prep.clone() };
        let key = f.ssb_settings();
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let s2 = stop.clone();
        let progress = fourd::Progress::new();
        let pg = progress.clone();
        std::thread::spawn(move || fourd::in_background_with(Some(pg), move || {
            let r = (|| {
                let st = Stop::flag(s2);
                let mask = match twin_mask {
                    Some((cube, cross, hot)) => cube.as_deref().and_then(|c| twin_mask_of(c, &held, cross, hot)),
                    None => mask,
                };
                let b = held.bin as f64;
                let (c, r) = fourd::bright_disc(&held.mean, held.det).ok_or("no bright disc in the mean pattern")?;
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
            })();
            let _ = tx.send(r);
        }));
        f.ssb_job = Some(SsbJob { stop, rx, key, progress, full });
        f.ssb_note = None;
    }

    /// Make PCA and NMF's matrix in the background, so they don't wait for it (on the graphics
    /// card it takes some seconds to put the data there).
    fn fourd_premake(&mut self) {
        let f = &mut self.fourd;
        let Some(held) = f.data_held.clone() else { return };
        let mask = f.mask(held.bin);
        let cell = f.prepared.get_or_insert_with(Default::default).clone();
        let done = Arc::new(AtomicBool::new(false));
        let d2 = done.clone();
        let progress = fourd::Progress::new();
        let pg = progress.clone();
        // Stopped when the data it is made from changes, or the file is left: what it made then
        // would be thrown away.
        let stop = Arc::new(AtomicBool::new(false));
        let st = Stop::flag(stop.clone());
        std::thread::spawn(move || fourd::in_background_with(Some(pg), move || {
            let _ = cell.get_or_init(|| reduce::prepare(&held, held.bin, mask.as_deref(), &st).map(Arc::new));
            d2.store(true, Ordering::Relaxed);
        }));
        f.premaking = Some((done, progress, stop));
    }

    /// Guess the probe's aberrations from the data, in the background.
    fn fourd_guess(&mut self) {
        let f = &mut self.fourd;
        let Some(held) = f.held.clone() else { return };
        if let Some((s, _, _)) = f.guess_job.take() {
            s.store(true, Ordering::Relaxed);
        }
        let mask = f.mask(held.bin);
        let (turn, kv, mrad, step_pm) = (f.turn, f.kv, f.mrad, f.step_pm);
        let (trefoil, cs_um) = (f.trefoil, f.cs_um);
        let prepared = f.ssb_prep.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let s2 = stop.clone();
        let progress = fourd::Progress::new();
        let pg = progress.clone();
        std::thread::spawn(move || fourd::in_background_with(Some(pg), move || {
            let r = (|| {
                let st = Stop::flag(s2);
                let b = held.bin as f64;
                let (c, r) = fourd::bright_disc(&held.mean, held.det).ok_or("no bright disc in the mean pattern")?;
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
                let found = ssb::guess(&prep, &optics, &st, &|fr| fourd::report(fr, "Guessing the probe"))?;
                Ok((found, prep, turn))
            })();
            let _ = tx.send(r);
        }));
        f.guess_job = Some((stop, rx, progress));
        f.ssb_note = None;
    }

    /// Start PCA or NMF on the held data, `want` components.
    fn fourd_reduce(&mut self, method: Method) {
        let f = &mut self.fourd;
        let Some(held) = f.data_held.clone() else { return };
        if let Some(j) = f.comp_job.take() {
            j.stop.store(true, Ordering::Relaxed);
        }
        let mask = f.mask(held.bin);
        let cell = f.prepared.get_or_insert_with(Default::default).clone();
        let (k, stop) = (f.want.max(1), Arc::new(AtomicBool::new(false)));
        let (tx, rx) = mpsc::channel();
        let s2 = stop.clone();
        let progress = fourd::Progress::new();
        let pg = progress.clone();
        std::thread::spawn(move || fourd::in_background_with(Some(pg), move || {
            let st = Stop::flag(s2);
            let r = (|| {
                // At the data's own binning (binning is the Bin filter's choice); made here
                // unless the background making has it, or is making it (then this waits).
                let prep = cell.get_or_init(|| reduce::prepare(&held, held.bin, mask.as_deref(), &Stop::never()).map(Arc::new)).clone()?;
                let r = reduce::run(&prep, method, k, &st)?;
                Ok((prep, r))
            })();
            let _ = tx.send(r);
        }));
        f.comp_job = Some(CompJob { method, full: None, stop, rx, progress });
        f.comp_note = None;
    }

    /// PCA or NMF again on the full-size patterns, as many components as the binned run just
    /// made, to replace it.
    fn fourd_reduce_full(&mut self, method: Method) {
        let f = &mut self.fourd;
        let (Some(data), Some(comps)) = (f.data_held.clone(), f.comps.clone()) else { return };
        let Some(full) = f.full.clone().filter(|full| full.det != data.det) else { return };
        if let Some(j) = f.comp_job.take() {
            j.stop.store(true, Ordering::Relaxed);
        }
        let (cube, cross, hot) = (f.cube.clone(), f.cross.then_some(f.cross_width), f.hot);
        let (k, stop) = (comps.patterns.len().max(1), Arc::new(AtomicBool::new(false)));
        let (tx, rx) = mpsc::channel();
        let s2 = stop.clone();
        let progress = fourd::Progress::new();
        let pg = progress.clone();
        let slot = f.prep_full.clone();
        std::thread::spawn(move || fourd::in_background_with(Some(pg), move || {
            let st = Stop::flag(s2);
            let r = (|| {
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
            })();
            let _ = tx.send(r);
        }));
        f.comp_job = Some(CompJob { method, full: Some(comps.id), stop, rx, progress });
    }

    /// Drop everything held for the last 4D file, stopping its reading.
    fn fourd_forget(&mut self) {
        let f = &mut self.fourd;
        if f.key.is_none() {
            return;
        }
        if let Some(j) = f.job.take() {
            j.stop.store(true, Ordering::Relaxed);
        }
        if let Some(j) = f.comp_job.take() {
            j.stop.store(true, Ordering::Relaxed);
        }
        if let Some(j) = f.ssb_job.take() {
            j.stop.store(true, Ordering::Relaxed);
        }
        if let Some((s, _, _)) = f.prep_job.take() {
            s.store(true, Ordering::Relaxed);
        }
        if let Some((_, _, s)) = f.twin_job.take() {
            s.store(true, Ordering::Relaxed);
        }
        f.next_twin = None;
        if let Some((s, _, _)) = f.guess_job.take() {
            s.store(true, Ordering::Relaxed);
        }
        f.stop_premaking();
        if let Some(open) = f.col_was.take() {
            self.col.open = open;
        }
        let f = &mut self.fourd;
        f.stop_full_job();
        drop_later((f.held.take(), f.raw_held.take(), f.data_held.take(), f.prepared.take(), f.comps.take(), f.ssb_prep.take(), f.cube.take()));
        drop_later((f.raw_full.take(), f.full.take(), f.ssb_prep_full.take(), f.prep_full.lock().unwrap().take()));
        *f = FourDUi { want: f.want, ..FourDUi::default() };
    }

    /// What the image shows: the chosen detector, or the summed counts until the patterns are held.
    pub(crate) fn fourd_image_name(&self) -> Option<String> {
        let f = &self.fourd;
        // Made from binned patterns, said: the full-size result follows once things are still.
        let binned = |b: usize| if b > 1 { format!("  ·  binned {b} × {b}") } else { String::new() };
        let size = |full: bool| binned(if full { f.full.as_ref().map_or(1, |t| t.bin) } else { f.held.as_ref().map_or(1, |h| h.bin) });
        if f.source == Source::Ssb && f.ssb_shown {
            return Some(format!("SSB phase{}", size(f.ssb_full)));
        }
        let com_full = f.com_shown.is_some_and(|k| k.2 >> 40 == 1);
        if let (Source::Com(k), Some(_)) = (f.source, f.com_shown) {
            let name = match k {
                ComKind::Integrated => "iCoM".into(),
                k => format!("CoM {}", k.name().to_lowercase()),
            };
            return Some(format!("{name}{}", size(com_full)));
        }
        if let (Source::Dpc(k), Some(_)) = (f.source, f.com_shown) {
            let name = match k {
                ComKind::Integrated => "iDPC".into(),
                k => format!("DPC {}", k.name().to_lowercase()),
            };
            return Some(format!("{name}{}", size(com_full)));
        }
        if let (Some(c), Some(r)) = (f.shown_comp, &f.comps) {
            let m = if r.method == Method::Pca { "PCA" } else { "NMF" };
            return Some(format!("{m} {}{}", c + 1, binned(r.bin)));
        }
        let from = f.rebuilt_for.map_or(String::new(), |(_, n)| format!("  ·  rebuilt from {n}"));
        let name = match f.made.as_ref().map(|(i, _)| *i) {
            Some(PICKED) => Some(f.pick_label()),
            Some(i) => f.dets.get(i).map(|d| d.shape.name().to_string()),
            None => None,
        };
        match (&f.held, name) {
            (Some(_), Some(n)) => Some(format!("{n}{from}{}", size(f.full_shown.is_some()))),
            _ => Some("Sum".into()),
        }
    }

    /// The image filters are hidden and not run: a 4D file is shown and its Filters switch is off.
    pub(crate) fn filters_hidden(&self) -> bool {
        self.fourd_on() && !self.fourd.filters
    }

    /// There are components to show in the strip.
    pub(crate) fn fourd_has_components(&self) -> bool {
        self.fourd.comps.is_some()
    }

    /// The 4D view is on: a 4D file is shown, as a plain image (not split or swapped).
    /// The right-hand column as the user left it (`column_as_left`).
    pub(crate) fn column_setting(&self) -> bool {
        column_as_left(self.col.open, self.fourd.col_was)
    }

    pub(crate) fn fourd_on(&self) -> bool {
        self.fourd.key.is_some() && self.shown.as_ref().is_some_and(|s| Some(s.key) == self.fourd.key)
    }

    /// The pattern pane, in `rect`: the pattern, the detectors on it, and their dragging.
    pub(crate) fn fourd_pattern(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let (look, map) = (self.disp.pattern, self.disp.shown(Slot::Pattern));
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);
        let f = &mut self.fourd;
        let Some(held) = f.held.clone() else {
            // While the patterns are read, one clicked on the scan image comes from the file.
            if f.note.is_none() && self.fourd_early_pattern(ui, &resp, rect) {
                return;
            }
            let f = &mut self.fourd;
            let text = match (&f.note, &f.job) {
                (Some(e), _) => format!("Can't read the patterns: {e}"),
                // How far, in the bar at the bottom left.
                (None, Some(_)) if f.pick.is_some() => "A rectangle's sum shows once the patterns are read".to_string(),
                (None, Some(_)) => "Click the scan image".to_string(),
                _ => String::new(),
            };
            painter.text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(13.0), p.text2);
            return;
        };
        let full = [held.det[0] * held.bin, held.det[1] * held.bin];
        f.pz.apply_fit(rect, full[1] as f32, full[0] as f32);
        // The pattern: under the pointer on the scan image, or the chosen component's, or the mean.
        let comp = match (f.source, &f.comps) {
            // The components themselves, not a copy of the pattern every frame.
            (Source::Component(c), Some(r)) if f.pick.is_none() && c < r.patterns.len() => Some((r.clone(), c)),
            _ => None,
        };
        let lim = look.limits();
        let look_key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (look.log, lim.lo.to_bits(), lim.hi.to_bits(), lim.gamma.to_bits(), map).hash(&mut h);
            h.finish()
        };
        // A rectangle of scan positions: their patterns' sum, made off the window's thread; the
        // last picture stays until it is ready.
        let several = f.pick.filter(|r| comp.is_none() && r[2].saturating_sub(r[0]) * r[3].saturating_sub(r[1]) > 1);
        let summed = several.and_then(|r| f.pick_pattern(&held, r, ui.ctx()));
        let waiting = several.is_some() && summed.is_none() && f.tex.is_some();
        // At full size when the held copy is binned: one pattern and the mean at once (a pattern
        // is one frame unpacked), a rectangle's sum once it has been still a moment.
        let twin = f.twin().filter(|_| comp.is_none());
        // Read from the file (the packed frames didn't fit), one pattern comes off the window's
        // thread too, like a rectangle's sum: a slow share would freeze the window.
        let from_file = twin.as_ref().is_some_and(|t| t.full_from_file() == Some(true));
        let one = f.pick.filter(|r| comp.is_none() && from_file && r[2].saturating_sub(r[0]) * r[3].saturating_sub(r[1]) == 1);
        let full_sum = match (several.or(one), &twin, several.is_none() || summed.is_some()) {
            (Some(r), Some(t), true) => {
                let t2 = t.clone();
                f.full_result(1, FullKey::Sum { r, data: t.id() }, ui.ctx(), move |st| t2.patterns_sum_while(r, &st).map(FullOut::Sum))
            }
            _ => None,
        };
        let full_sum = full_sum.filter(|o| matches!(**o, FullOut::Sum(_)));
        let src = PatternFrom::Data { held: held.id(), comp: comp.as_ref().map(|(r, c)| (r.id, *c)), twin: twin.as_ref().map(|t| t.id()), full_sum: full_sum.is_some() };
        let key = (f.pick, src, look_key);
        if (f.tex_for != Some(key) || f.tex.is_none()) && !waiting {
            let (img, hist) = match comp {
                Some((r, c)) => pattern_picture(&r.patterns[c], r.det, if r.method == Method::Pca { Spread::Signed } else { Spread::Unsigned }, lim, map),
                None => {
                    let (pat, det) = match (f.pick, full_sum.as_deref(), summed, &twin) {
                        (_, Some(FullOut::Sum(s)), _, Some(t)) => (s.iter().map(|v| *v as f32).collect(), t.det),
                        (_, _, Some(s), _) => (s.iter().map(|v| *v as f32).collect(), held.det),
                        (Some([y, x, ..]), _, None, Some(t)) if !from_file => (t.pattern(y, x), t.det),
                        (Some([y, x, ..]), _, None, _) => (held.pattern(y, x), held.det),
                        (None, _, _, Some(t)) => (t.mean.clone(), t.det),
                        (None, _, _, None) => (held.mean.clone(), held.det),
                    };
                    pattern_picture(&pat, det, Spread::Counts { log: look.log }, lim, map)
                }
            };
            f.pat_hist = hist;
            match &mut f.tex {
                Some(t) => t.set(img, egui::TextureOptions::NEAREST),
                None => f.tex = Some(ui.ctx().load_texture("4d pattern", img, egui::TextureOptions::NEAREST)),
            }
            f.tex_for = Some(key);
        }
        let pz = f.pz;
        let to_scr = |q: [f64; 2]| pz.to_screen(rect, Vec2::new(q[0] as f32, q[1] as f32));
        let to_pat = |q: Pos2| {
            let v = pz.to_image(rect, q);
            [v.x as f64, v.y as f64]
        };
        if let Some(t) = &f.tex {
            let r = Rect::from_min_max(to_scr([0.0, 0.0]), to_scr([full[1] as f64, full[0] as f64]));
            painter.image(t.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        // The detectors.
        for (i, d) in f.dets.iter().enumerate() {
            let c = COLOURS[d.colour % COLOURS.len()];
            let w = if i == f.active { 2.2 } else { 1.3 };
            match &d.shape {
                DetShape::Ring { c: cen, r0, r1 } => {
                    for r in [*r0, *r1].into_iter().filter(|r| *r > 0.0) {
                        let rs = r as f32 * pz.zoom;
                        painter.circle_stroke(to_scr(*cen), rs, Stroke::new(w + 2.0, outline_colour(c)));
                        painter.circle_stroke(to_scr(*cen), rs, Stroke::new(w, c));
                    }
                    let q = to_scr(*cen);
                    painter.line_segment([q - Vec2::new(4.0, 0.0), q + Vec2::new(4.0, 0.0)], Stroke::new(1.2, c));
                    painter.line_segment([q - Vec2::new(0.0, 4.0), q + Vec2::new(0.0, 4.0)], Stroke::new(1.2, c));
                }
                DetShape::Region(k, pts) => shapes::draw(&painter, *k, pts, &to_scr, c, w, f.open_poly == Some(i), i == f.active),
            }
        }
        if let (PICKED, Some([x0, y0, x1, y1])) = (f.active, f.pat_pick) {
            outline(&painter, Rect::from_min_max(to_scr([x0, y0]), to_scr([x1, y1])));
        }
        let label = match (f.pick, f.source, &f.comps) {
            (Some([y, x, y1, x1]), _, _) if y1.saturating_sub(y) * x1.saturating_sub(x) == 1 => format!("({x}, {y})"),
            (Some([y, x, y1, x1]), _, _) => format!("Sum of {x}–{}, {y}–{}", x1.saturating_sub(1), y1.saturating_sub(1)),
            (None, Source::Component(c), Some(r)) => format!("{} {}", if r.method == Method::Pca { "PCA" } else { "NMF" }, c + 1),
            _ => "Sum".into(),
        };
        painter.text(rect.left_top() + Vec2::new(8.0, 30.0), egui::Align2::LEFT_TOP, label, egui::FontId::proportional(12.0), Color32::WHITE);
        // Measuring, as on the image: the pattern's own measurements, and a measuring tool out
        // takes presses before the detectors do.
        let zoom = pz.zoom;
        self.measure_draw_pattern(ui, rect, zoom, &to_scr);
        if self.measure_input_pattern(ui, &resp, &to_pat, &to_scr) {
            if !self.measure.took_right {
                self.fourd_pattern_menu(&resp);
            }
            return;
        }
        let f = &mut self.fourd;
        let (det, bin) = (held.det, held.bin);
        // What a press can take hold of: a detector's rim or handle, or the inside of the one
        // making the image. Anywhere else a click or drag picks pattern pixels.
        let grabbable = |hit: Option<(usize, Part)>, source: Source, active: usize| {
            hit.filter(|(i, part)| !matches!(part, Part::Move(_)) || (matches!(source, Source::Detector | Source::Com(_) | Source::Dpc(_)) && active == *i))
        };
        // A right-click on one of those takes the detector away; anywhere else it opens the menu.
        let right_hit = resp.interact_pointer_pos().filter(|_| resp.secondary_clicked()).and_then(|q| grabbable(det_at(&f.dets, q, &to_scr, pz.zoom), f.source, f.active));
        // Dragging.
        let press = ui.input(|i| i.pointer.press_origin());
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(q) = press.filter(|q| rect.contains(*q)) {
                let at = to_pat(q);
                f.grab = match f.tool {
                    Some(NewDet::Polygon) | None => grabbable(det_at(&f.dets, q, &to_scr, pz.zoom), f.source, f.active).map(|(i, part)| {
                        // The centre of mass, or DPC, follows its detector while it is dragged.
                        if !(matches!(f.source, Source::Com(_) | Source::Dpc(_)) && f.active == i) {
                            f.source = Source::Detector;
                        }
                        f.active = i;
                        (i, if let Part::Move(_) = part { Part::Move(at) } else { part })
                    }),
                    Some(t) => {
                        let shape = match t {
                            NewDet::Disc => DetShape::Ring { c: at, r0: 0.0, r1: 1.0 },
                            NewDet::Ring => DetShape::Ring { c: at, r0: 0.5, r1: 1.0 },
                            _ => DetShape::Region(ShapeKind::Rect, vec![at, at]),
                        };
                        let part = match t {
                            NewDet::Disc => Part::Outer,
                            NewDet::Ring => Part::NewRing,
                            _ => Part::Handle(2),
                        };
                        f.dets.push(Det { shape, colour: next_colour(&f.dets) });
                        f.active = f.dets.len() - 1;
                        f.source = Source::Detector;
                        f.tool = None;
                        Some((f.dets.len() - 1, part))
                    }
                };
                if f.grab.is_none() && f.tool.is_none() && f.open_poly.is_none() {
                    f.pat_drag = Some(at);
                }
            }
        }
        if let Some(a) = f.pat_drag {
            // A rectangle of pattern pixels being dragged out: its image follows.
            if let Some(q) = resp.interact_pointer_pos() {
                f.pat_pick = Some(pattern_cells(a, to_pat(q), det, bin));
                f.active = PICKED;
                f.source = Source::Detector;
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.pat_drag = None;
            }
        } else if let Some((i, part)) = f.grab {
            if let (Some(q), Some(d)) = (resp.interact_pointer_pos(), f.dets.get_mut(i)) {
                let at = to_pat(q);
                match (&mut d.shape, part) {
                    (DetShape::Ring { c, .. }, Part::Move(last)) => {
                        *c = [c[0] + at[0] - last[0], c[1] + at[1] - last[1]];
                        f.grab = Some((i, Part::Move(at)));
                    }
                    (DetShape::Ring { c, r0, r1 }, Part::Outer) => {
                        let r = (at[0] - c[0]).hypot(at[1] - c[1]).max(0.5);
                        *r0 = r0.min(r - 0.5).max(0.0);
                        *r1 = r;
                    }
                    (DetShape::Ring { c, r0, r1 }, Part::NewRing) => {
                        let r = (at[0] - c[0]).hypot(at[1] - c[1]).max(1.0);
                        (*r0, *r1) = (r * 0.5, r);
                    }
                    (DetShape::Ring { c, r0, r1 }, Part::Inner) => *r0 = (at[0] - c[0]).hypot(at[1] - c[1]).min(*r1 - 0.5).max(0.0),
                    (DetShape::Region(_, pts), Part::Move(last)) => {
                        shapes::translate(pts, [at[0] - last[0], at[1] - last[1]]);
                        f.grab = Some((i, Part::Move(at)));
                    }
                    (DetShape::Region(k, pts), Part::Handle(h)) => shapes::move_handle(*k, pts, h, at),
                    _ => {}
                }
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.grab = None;
            }
        } else if resp.clicked() {
            if let Some(q) = resp.interact_pointer_pos() {
                let at = to_pat(q);
                match (f.tool, f.open_poly) {
                    (Some(NewDet::Polygon), None) => {
                        f.dets.push(Det { shape: DetShape::Region(ShapeKind::Polygon, vec![at]), colour: next_colour(&f.dets) });
                        f.open_poly = Some(f.dets.len() - 1);
                    }
                    (_, Some(i)) => {
                        if let Some(DetShape::Region(_, pts)) = f.dets.get_mut(i).map(|d| &mut d.shape) {
                            let closes = pts.len() >= 3 && to_scr(pts[0]).distance(q) <= GRAB * 1.5;
                            if closes {
                                f.open_poly = None;
                                f.tool = None;
                                f.active = i;
                                f.source = Source::Detector;
                            } else {
                                pts.push(at);
                            }
                        }
                    }
                    _ => {
                        // A detector's rim chooses it; elsewhere on the pattern a click picks that
                        // pixel, and off the pattern the whole of it.
                        match det_at(&f.dets, q, &to_scr, pz.zoom) {
                            Some((i, part)) if !matches!(part, Part::Move(_)) => f.active = i,
                            _ => {
                                let on = at[0] >= 0.0 && at[1] >= 0.0 && at[0] < full[1] as f64 && at[1] < full[0] as f64;
                                f.pat_pick = on.then(|| pattern_cells(at, at, det, bin));
                                f.active = PICKED;
                            }
                        }
                        f.source = Source::Detector;
                    }
                }
            }
        } else if let Some((i, _)) = right_hit {
            f.remove_det(i);
        }
        if resp.double_clicked() && f.open_poly.is_some() {
            f.open_poly = None;
            f.tool = None;
        }
        // Wheel to zoom, a right or middle drag to pan (a left drag picks), double-click to fit.
        if f.grab.is_none() && f.tool.is_none() {
            f.pz.input(ui, &resp, rect, false);
        }
        let over = resp.hover_pos().and_then(|q| grabbable(det_at(&f.dets, q, &to_scr, pz.zoom), f.source, f.active));
        match over.map(|o| o.1) {
            Some(Part::Inner | Part::Outer | Part::NewRing | Part::Handle(_)) => ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal),
            Some(Part::Move(_)) => ui.ctx().set_cursor_icon(egui::CursorIcon::Grab),
            None if resp.hovered() => ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair),
            None => {}
        }
        if right_hit.is_none() && !self.measure.took_right {
            self.fourd_pattern_menu(&resp);
        }
    }

    /// While the patterns are being read: the pattern at the one scan position picked, read
    /// from the file off the window's thread. False when there is none to show yet.
    fn fourd_early_pattern(&mut self, ui: &mut egui::Ui, resp: &egui::Response, rect: Rect) -> bool {
        let (look, map) = (self.disp.pattern, self.disp.shown(Slot::Pattern));
        let f = &mut self.fourd;
        let (Some(cube), Some([y, x, y1, x1])) = (f.cube.clone(), f.pick) else { return false };
        if y1.saturating_sub(y) * x1.saturating_sub(x) != 1 {
            return false;
        }
        if let Some((at, rx)) = &f.early_job {
            match rx.try_recv() {
                Ok(r) => {
                    if let Ok(pat) = r {
                        f.early = Some((*at, pat));
                    }
                    f.early_job = None;
                }
                Err(mpsc::TryRecvError::Empty) => ui.ctx().request_repaint_after(Duration::from_millis(16)),
                Err(mpsc::TryRecvError::Disconnected) => f.early_job = None,
            }
        }
        if f.early.as_ref().is_none_or(|e| e.0 != [y, x]) && f.early_job.is_none() {
            let (tx, rx) = mpsc::channel();
            let (c2, ctx) = (cube.clone(), ui.ctx().clone());
            std::thread::spawn(move || {
                let _ = tx.send(c2.pattern(y, x));
                ctx.request_repaint();
            });
            f.early_job = Some(([y, x], rx));
        }
        let Some((at, pat)) = &f.early else { return false };
        let lim = look.limits();
        let look_key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (look.log, lim.lo.to_bits(), lim.hi.to_bits(), lim.gamma.to_bits(), map).hash(&mut h);
            h.finish()
        };
        // Keyed apart from any held data's, which replaces it once read.
        let key = (Some([at[0], at[1], at[0] + 1, at[1] + 1]), PatternFrom::File, look_key);
        if f.tex_for != Some(key) || f.tex.is_none() {
            let (img, hist) = pattern_picture(pat, cube.det, Spread::Counts { log: look.log }, lim, map);
            f.pat_hist = hist;
            match &mut f.tex {
                Some(t) => t.set(img, egui::TextureOptions::NEAREST),
                None => f.tex = Some(ui.ctx().load_texture("4d pattern", img, egui::TextureOptions::NEAREST)),
            }
            f.tex_for = Some(key);
        }
        f.pz.apply_fit(rect, cube.det[1] as f32, cube.det[0] as f32);
        f.pz.input(ui, resp, rect, false);
        let pz = f.pz;
        let painter = ui.painter_at(rect);
        if let Some(t) = &f.tex {
            let r = Rect::from_min_max(pz.to_screen(rect, Vec2::ZERO), pz.to_screen(rect, Vec2::new(cube.det[1] as f32, cube.det[0] as f32)));
            painter.image(t.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        painter.text(rect.left_top() + Vec2::new(8.0, 30.0), egui::Align2::LEFT_TOP, format!("({}, {})", at[1], at[0]), egui::FontId::proportional(12.0), Color32::WHITE);
        true
    }

    /// The pattern's right-click menu: its contrast, colour map and view.
    fn fourd_pattern_menu(&mut self, resp: &egui::Response) {
        let config = egui::Popup::context_menu(resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        config.show(|ui| {
            ui.set_min_width(210.0);
            ui.set_max_width(270.0);
            let p = self.pal;
            ui.label(RichText::new("Contrast").size(11.0).color(p.text3));
            self.pattern_display(ui, true, false);
            ui.label(RichText::new("Colour map").size(11.0).color(p.text3));
            let now = self.disp.pattern.cmap;
            egui::ComboBox::from_id_salt("pattern colour map").selected_text(now.name()).show_ui(ui, |ui| {
                for (group, maps) in fsb_engine::Colormap::grouped(Slot::Pattern.family()) {
                    ui.label(RichText::new(group).size(11.0).color(p.text3));
                    for m in maps {
                        let m = m.with_reversed(now.is_reversed());
                        if ui.selectable_label(m == now, m.name()).clicked() {
                            self.disp.pattern.cmap = m;
                        }
                    }
                }
            });
            let mut inverted = self.disp.inverted(Slot::Pattern);
            if ui.checkbox(&mut inverted, "Reverse").changed() {
                self.disp.toggle_reverse(Slot::Pattern);
            }
            ui.separator();
            if ui.button("Reset view").clicked() {
                self.fourd.pz.fit = true;
                ui.close();
            }
        });
    }

    /// The patterns' display settings, in the Display section and the pattern's right-click menu.
    /// Short, only the histogram with its handles; full, also Normal or Log and gamma; with
    /// `with_map`, the colour map first.
    pub(crate) fn pattern_display(&mut self, ui: &mut egui::Ui, full: bool, with_map: bool) {
        let p = self.pal;
        if with_map {
            crate::cmap_picker::show(ui, &p, &mut self.picker, &mut self.disp, Slot::Pattern);
            ui.add_space(4.0);
        }
        if full {
            ui.horizontal(|ui| {
                if ui.selectable_label(!self.disp.pattern.log, "Normal").clicked() {
                    self.disp.pattern.log = false;
                }
                if ui.selectable_label(self.disp.pattern.log, "Log").clicked() {
                    self.disp.pattern.log = true;
                }
            });
        }
        if !self.fourd.pat_hist.is_empty() {
            let l = self.disp.pattern.limits();
            let strip = crate::display::Strip { map: self.disp.shown(Slot::Pattern), gamma: l.gamma, value: crate::display::even };
            let id = if self.disp.pattern.log { "pattern log" } else { "pattern" };
            let e = crate::display::histogram(ui, &p, id, &self.fourd.pat_hist, [l.lo, l.hi], Some(strip));
            let t = self.disp.pattern.limits_mut();
            if e.reset {
                (t.lo, t.hi) = (0.0, 1.0);
            } else if let Some(q) = e.moved {
                (t.lo, t.hi) = (q[0], q[1]);
            }
        }
        if !full {
            return;
        }
        let t = self.disp.pattern.limits_mut();
        let inverted = if t.hi < t.lo { "  ·  inverted" } else { "" };
        ui.label(RichText::new(format!("Black {:.3}  ·  white {:.3}{inverted}", t.lo, t.hi)).size(11.0).color(p.text3));
        crate::display::gamma_row(ui, &p, &mut t.gamma, 0.1..=3.0);
    }

    /// On the scan image (`rect`, pan and zoom `view`): a click picks that position, whose pattern
    /// the pattern pane shows; a drag a rectangle of positions, whose patterns it sums; a click off
    /// the image all of them. True while a drag is picking.
    pub(crate) fn fourd_scan_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, view: &PanZoom) -> bool {
        let f = &mut self.fourd;
        // From the file's own shape while the patterns are being read.
        let Some(scan) = f.held.as_ref().map(|h| h.scan).or(f.cube.as_ref().map(|c| c.scan)) else { return false };
        let at = |q: Pos2| view.to_image(rect, q);
        if resp.drag_started_by(egui::PointerButton::Primary) {
            f.scan_drag = ui.input(|i| i.pointer.press_origin()).filter(|q| rect.contains(*q)).map(at);
        }
        if let Some(a) = f.scan_drag {
            if let Some(q) = resp.interact_pointer_pos() {
                f.pick = Some(scan_cells(a, at(q), scan));
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.scan_drag = None;
            }
            return true;
        }
        if resp.clicked() {
            if let Some(v) = resp.interact_pointer_pos().map(at) {
                let on = v.x >= 0.0 && v.y >= 0.0 && v.x < scan[1] as f32 && v.y < scan[0] as f32;
                f.pick = on.then(|| scan_cells(v, v, scan));
            }
        }
        false
    }

    /// The scan positions picked, outlined on the scan image in `rect` (pan and zoom `pz`).
    pub(crate) fn fourd_scan_draw(&self, ui: &egui::Ui, rect: Rect, pz: &PanZoom) {
        let Some([y0, x0, y1, x1]) = self.fourd.pick else { return };
        let r = Rect::from_min_max(pz.to_screen(rect, Vec2::new(x0 as f32, y0 as f32)), pz.to_screen(rect, Vec2::new(x1 as f32, y1 as f32)));
        outline(&ui.painter_at(rect), r);
    }

    /// The scale for measuring on the patterns: mrad a pixel when the bright disc and the
    /// convergence angle give it, else pixels.
    pub(crate) fn fourd_pattern_scale(&self) -> fsb_engine::measure::Scale {
        match self.fourd.disc_r.filter(|r| *r > 0.0 && self.fourd.mrad > 0.0) {
            Some(r) => fsb_engine::measure::Scale::square(self.fourd.mrad / r, "mrad"),
            None => fsb_engine::measure::Scale::pixels(),
        }
    }

    /// The 4D menus on the tools bar, where the image filters' menus are: Detectors, Decompose,
    /// Phase and 4D filters. Laid out from the right-hand edge.
    pub(crate) fn fourd_menus(&mut self, ui: &mut egui::Ui) {
        ui.menu_button("4D filters", |ui| self.fourd_filters_menu(ui));
        ui.menu_button("Phase", |ui| self.fourd_phase_menu(ui));
        ui.menu_button("Decompose", |ui| self.fourd_decompose_menu(ui));
        ui.menu_button("Detectors", |ui| self.fourd_detectors_menu(ui));
    }

    fn fourd_detectors_menu(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let f = &mut self.fourd;
        ui.set_min_width(280.0);
        let ready = f.held.is_some();
        ui.horizontal(|ui| {
            for t in NewDet::ALL {
                if ui.add_enabled(ready, egui::Button::selectable(f.tool == Some(t), t.name())).clicked() {
                    f.tool = if f.tool == Some(t) { None } else { Some(t) };
                    f.open_poly = None;
                    ui.close();
                }
            }
        });
        if !f.dets.is_empty() {
            ui.separator();
        }
        let mut remove = None;
        for (i, d) in f.dets.iter().enumerate() {
            ui.horizontal(|ui| {
                let c = COLOURS[d.colour % COLOURS.len()];
                let (r, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), Sense::hover());
                ui.painter().circle_filled(r.center(), 5.0, c);
                if ui.selectable_label(f.active == i && f.source == Source::Detector, d.shape.name()).clicked() {
                    f.active = i;
                    f.source = Source::Detector;
                }
                if let DetShape::Ring { r0, r1, .. } = &d.shape {
                    let text = if *r0 > 0.0 { format!("{r0:.1} – {r1:.1} px") } else { format!("{r1:.1} px") };
                    ui.label(RichText::new(text).color(p.text2));
                }
                if ui.small_button("×").on_hover_text("Delete").clicked() {
                    remove = Some(i);
                }
            });
        }
        if let Some(i) = remove {
            f.remove_det(i);
        }
        ui.separator();
        ui.label(RichText::new("Centre of mass").color(p.text3));
        ui.horizontal(|ui| {
            for k in ComKind::ALL {
                if ui.add_enabled(ready, egui::Button::selectable(f.source == Source::Com(k), k.name())).clicked() {
                    f.source = Source::Com(k);
                }
            }
        });
        ui.label(RichText::new("DPC, four quadrants").color(p.text3));
        ui.horizontal(|ui| {
            for k in ComKind::ALL {
                if ui.add_enabled(ready, egui::Button::selectable(f.source == Source::Dpc(k), k.name())).clicked() {
                    f.source = Source::Dpc(k);
                }
            }
        });
        let mut auto = false;
        if let Some((deg, flip)) = &mut f.turn {
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(deg).range(0.0..=360.0).speed(0.2).fixed_decimals(1).prefix("Turn ").suffix("°"));
                ui.checkbox(flip, "Mirror");
                auto = ui.small_button("Auto").clicked();
            });
        }
        if auto {
            f.turn = None;
        }
    }

    fn fourd_decompose_menu(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let f = &mut self.fourd;
        ui.set_min_width(260.0);
        let ready = f.data_held.is_some() && f.comp_job.is_none();
        let mut run = None;
        ui.horizontal(|ui| {
            if ui.add_enabled(ready, egui::Button::new("PCA")).clicked() {
                run = Some(Method::Pca);
                ui.close();
            }
            if ui.add_enabled(ready, egui::Button::new("NMF")).clicked() {
                run = Some(Method::Nmf);
                ui.close();
            }
            ui.add(egui::DragValue::new(&mut f.want).range(1..=32).suffix(" components"));
        });
        if let (None, Some(e)) = (&f.comp_job, &f.comp_note) {
            ui.label(RichText::new(e).color(p.warn));
        }
        if let Some(r) = f.comps.clone() {
            let m = if r.method == Method::Pca { "PCA" } else { "NMF" };
            let fit = r.misfit.map_or(String::new(), |m| format!("  ·  misfit {:.1} %", m * 100.0));
            ui.label(RichText::new(format!("{m}  ·  {} × {} patterns{fit}", r.det[1], r.det[0])).color(p.text3));
            ui.horizontal(|ui| {
                ui.checkbox(&mut f.rebuild, "Rebuild from");
                if f.rebuild_n == 0 {
                    f.rebuild_n = r.patterns.len();
                }
                ui.add(egui::DragValue::new(&mut f.rebuild_n).range(1..=r.patterns.len().max(1)).suffix(" components"));
            });
        }
        if let Some(m) = run {
            self.fourd_reduce(m);
        }
    }

    fn fourd_phase_menu(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let f = &mut self.fourd;
        ui.set_min_width(300.0);
        let ready = f.held.is_some() && f.ssb_job.is_none() && f.guess_job.is_none();
        let mut run = false;
        let mut guess = false;
        ui.horizontal(|ui| {
            run = ui.add_enabled(ready, egui::Button::new("SSB")).clicked();
            guess = ui.add_enabled(ready, egui::Button::new("Guess")).clicked();
            if f.ssb.is_some() && ui.selectable_label(f.source == Source::Ssb, "Show phase").clicked() {
                f.source = Source::Ssb;
            }
        });
        if let (None, Some(e)) = (&f.ssb_job, &f.ssb_note) {
            ui.label(RichText::new(e).color(p.warn));
        }
        ui.separator();
        egui::Grid::new("ssb settings").num_columns(3).spacing([8.0, 4.0]).show(ui, |ui| {
            ui.label("Beam");
            ui.add(egui::DragValue::new(&mut f.kv).range(10.0..=1000.0).speed(1.0).suffix(" kV"));
            ui.end_row();
            ui.label("Convergence");
            ui.add(egui::DragValue::new(&mut f.mrad).range(1.0..=100.0).speed(0.1).fixed_decimals(2).suffix(" mrad"));
            ui.end_row();
            ui.label("Scan step");
            ui.add(egui::DragValue::new(&mut f.step_pm).range(1.0..=10000.0).speed(0.5).fixed_decimals(2).suffix(" pm"));
            ui.end_row();
            ui.label("Defocus");
            ui.add(egui::DragValue::new(&mut f.defocus_nm).range(-1000.0..=1000.0).speed(0.1).fixed_decimals(1).suffix(" nm"));
            ui.end_row();
            ui.label("A1");
            ui.add(egui::DragValue::new(&mut f.astig.0).range(-1000.0..=1000.0).speed(0.1).fixed_decimals(1).suffix(" nm"));
            ui.add(egui::DragValue::new(&mut f.astig.1).range(-180.0..=180.0).speed(0.5).fixed_decimals(0).suffix("°"));
            ui.end_row();
            ui.label("A2");
            ui.add(egui::DragValue::new(&mut f.trefoil.0).range(-10000.0..=10000.0).speed(1.0).fixed_decimals(0).suffix(" nm"));
            ui.add(egui::DragValue::new(&mut f.trefoil.1).range(-180.0..=180.0).speed(0.5).fixed_decimals(0).suffix("°"));
            ui.end_row();
            ui.label("Cs");
            ui.add(egui::DragValue::new(&mut f.cs_um).range(-10000.0..=10000.0).speed(0.5).fixed_decimals(1).suffix(" µm"));
            ui.end_row();
        });
        if run {
            self.fourd_ssb();
            ui.close();
        }
        if guess {
            self.fourd_guess();
            ui.close();
        }
    }

    fn fourd_filters_menu(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let f = &mut self.fourd;
        ui.set_min_width(240.0);
        let ready = f.raw_held.is_some() && f.prep_job.is_none();
        ui.add_enabled(ready, egui::Checkbox::new(&mut f.hot, "Hot pixels"));
        if let (true, Some((_, m))) = (f.hot, &f.hot_mask) {
            ui.label(RichText::new(format!("{} found", m.iter().filter(|v| **v).count())).color(p.text3));
        }
        ui.add_enabled(ready, egui::Checkbox::new(&mut f.centre, "Centre patterns"));
        ui.horizontal(|ui| {
            ui.label("Bin");
            for (b, name) in [(1usize, "Off"), (2, "2 × 2"), (4, "4 × 4")] {
                if ui.add_enabled(ready, egui::Button::selectable(f.bin.max(1) == b, name)).clicked() {
                    f.bin = b;
                }
            }
        });
        let before = (f.cross, f.cross_width);
        ui.horizontal(|ui| {
            ui.checkbox(&mut f.cross, "Cross");
            if f.cross {
                ui.add(egui::DragValue::new(&mut f.cross_width).range(1..=8).suffix(" px"));
            }
        });
        if (f.cross, f.cross_width) != before {
            f.mask_changed();
        }
        ui.separator();
        ui.checkbox(&mut f.filters, "Image filters on the virtual image");
    }

    /// Work going on in the background, at the bottom left of `rect`: how far it has got, with a
    /// Stop button each.
    pub(crate) fn fourd_jobs(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let f = &mut self.fourd;
        let mut jobs: Vec<(f32, String, Option<Arc<AtomicBool>>)> = Vec::new();
        if let Some(j) = &f.job {
            let done = j.done.load(Ordering::Relaxed);
            jobs.push((done as f32 / (2 * j.total).max(1) as f32, read_label(done, j.total, j.bin.load(Ordering::Relaxed)), Some(j.stop.clone())));
        }
        if let Some((stop, _, pg)) = &f.prep_job {
            let (fr, what) = pg.get();
            let what = if stop.load(Ordering::Relaxed) { "Stopping".to_string() } else { what };
            jobs.push((fr, what, Some(stop.clone())));
        }
        if let Some(j) = &f.comp_job {
            let (fr, what) = j.progress.get();
            let name = if j.method == Method::Pca { "PCA" } else { "NMF" };
            let what = if what.is_empty() { name.into() } else { what };
            jobs.push((fr, if j.full.is_some() { format!("{what}, full size") } else { what }, Some(j.stop.clone())));
        }
        if let Some(j) = &f.ssb_job {
            let (fr, what) = j.progress.get();
            let what = if what.is_empty() { "SSB".into() } else { what };
            jobs.push((fr, if j.full { format!("{what}, full size") } else { what }, Some(j.stop.clone())));
        }
        if let Some((_, _, stop)) = &f.twin_job {
            if f.prep_job.is_none() {
                jobs.push((-1.0, "Making the full-size copy after the 4D filters".into(), Some(stop.clone())));
            }
        }
        // Full-size results being made: no fraction to show.
        for (j, what) in f.full_job.iter().zip(["Making the image at full size", "Summing the patterns at full size"]) {
            if let Some(j) = j {
                jobs.push((-1.0, what.to_string(), Some(j.stop.clone())));
            }
        }
        if let Some((stop, _, pg)) = &f.guess_job {
            let (fr, what) = pg.get();
            jobs.push((fr, if what.is_empty() { "Guessing the probe".into() } else { what }, Some(stop.clone())));
        }
        if let Some((_, pg, _)) = &f.premaking {
            // Made by itself, for PCA and NMF to start at once: no Stop of its own (it stops when its
            // data changes or the file is left).
            let (fr, what) = pg.get();
            let what = if what.is_empty() { "Preparing PCA and NMF".to_string() } else { what };
            jobs.push((fr, what, None));
        }
        // Frames the reading had to leave at 0, and why centring or binning couldn't be done.
        let unread = f.raw_held.as_ref().filter(|h| h.unread.0 > 0).map(|h| {
            let n = h.unread.0;
            let first = h.unread.1.as_deref().map_or(String::new(), |e| format!(" ({e})"));
            format!("{n} {} couldn't be read and {} shown as 0{first}", if n == 1 { "frame" } else { "frames" }, if n == 1 { "is" } else { "are" })
        });
        // And why reading, PCA or NMF, or SSB failed: those showed only inside the menus.
        let note = failure_notes(&[unread, f.note.clone(), f.prep_note.clone(), f.comp_note.clone(), f.ssb_note.clone()]);
        if jobs.is_empty() && note.is_none() {
            return;
        }
        let busy = !jobs.is_empty();
        let h = 26.0 * jobs.len() as f32 + 8.0 + if note.is_some() { 34.0 } else { 0.0 };
        let area = Rect::from_min_size(Pos2::new(rect.left() + 8.0, rect.bottom() - h - 8.0), egui::vec2(360.0_f32.min(rect.width() - 16.0), h));
        ui.painter().rect_filled(area, 4.0, Color32::from_black_alpha(170));
        ui.scope_builder(egui::UiBuilder::new().max_rect(area.shrink(4.0)), |ui| {
            if let Some(n) = &note {
                ui.add(egui::Label::new(RichText::new(n).size(11.0).color(p.warn)).wrap());
            }
            for (fr, what, stop) in jobs {
                ui.horizontal(|ui| {
                    let bar = if fr < 0.0 {
                        egui::ProgressBar::new(0.0).animate(true).text(RichText::new(what).size(11.5))
                    } else {
                        egui::ProgressBar::new(fr).text(RichText::new(format!("{what}  {:.0} %", fr * 100.0)).size(11.5))
                    };
                    ui.add(bar.desired_width(ui.available_width() - 50.0));
                    if let Some(stop) = stop.filter(|s| !s.load(Ordering::Relaxed)) {
                        if ui.small_button("Stop").clicked() {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        if busy {
            ui.ctx().request_repaint_after(Duration::from_millis(150));
        }
    }

    /// The components as a strip in `rect`, scrolling left and right: each one's pattern, number
    /// and share. Clicking one shows its map and pattern.
    pub(crate) fn fourd_strip(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let f = &mut self.fourd;
        let Some(r) = f.comps.clone() else { return };
        ui.painter().rect_filled(rect, 0.0, p.bg2);
        if f.comp_tex.len() != r.patterns.len() {
            f.comp_tex = r.patterns.iter().enumerate().map(|(i, pat)| ui.ctx().load_texture(format!("4d comp {i}"), component_picture(pat, r.det, r.method == Method::Pca), egui::TextureOptions::LINEAR)).collect();
        }
        let side = (rect.height() - 22.0).max(24.0);
        ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink2(egui::vec2(8.0, 3.0))), |ui| {
            egui::ScrollArea::horizontal().id_salt("4d comps").auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (i, t) in f.comp_tex.iter().enumerate() {
                        let on = f.source == Source::Component(i);
                        ui.vertical(|ui| {
                            let (sq, resp) = ui.allocate_exact_size(egui::vec2(side, side), Sense::click());
                            ui.painter().image(t.id(), sq, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                            if on {
                                ui.painter().rect_stroke(sq, 0.0, Stroke::new(2.0, p.accent), egui::StrokeKind::Outside);
                            }
                            if resp.clicked() {
                                f.source = Source::Component(i);
                            }
                            ui.label(RichText::new(format!("{}  {:.1} %", i + 1, r.weight.get(i).copied().unwrap_or(0.0) * 100.0)).size(10.5).color(if on { p.text } else { p.text2 }));
                        });
                    }
                });
            });
        });
    }

    /// A pane's own Fit and 1:1 (and Log, for the pattern), at its top right.
    pub(crate) fn fourd_corner(&mut self, ui: &mut egui::Ui, rect: Rect, pattern: bool) {
        // The scan pane's buttons sit left of Swap, which is drawn in the main area's top right
        // corner: under it, a click on 1:1 swapped in the FFT.
        let right = if pattern { rect.right() } else { rect.right() - 52.0 };
        let width = if pattern { 196.0 } else { 136.0 };
        let area = Rect::from_min_size(Pos2::new(right - width, rect.top() + 6.0), egui::vec2(width - 6.0, 22.0));
        let ppp = ui.ctx().pixels_per_point();
        ui.scope_builder(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
            if pattern {
                ui.toggle_value(&mut self.disp.pattern.log, "Log");
            }
            if ui.small_button("1:1").clicked() {
                if pattern {
                    self.fourd.pz.actual_pixels(ppp);
                } else {
                    self.im.actual_pixels(ppp);
                }
            }
            if ui.small_button("Fit").clicked() {
                if pattern {
                    self.fourd.pz.fit = true;
                } else {
                    self.im.fit = true;
                }
            }
            // Back to the sum, when something picked on the other pane is shown.
            let f = &mut self.fourd;
            let sum = if pattern { f.pick.is_some() } else { f.held.is_some() && !f.shows_sum() };
            if sum && ui.small_button("Sum").on_hover_text(if pattern { "The sum of all the patterns" } else { "Each pattern's sum" }).clicked() {
                if pattern {
                    f.pick = None;
                } else {
                    (f.active, f.pat_pick, f.source) = (PICKED, None, Source::Detector);
                }
            }
        });
    }
}

/// Open and hold a 4D file, binned to fit in half the free main memory (on Windows not counting
/// the page file, which `memory_room` does: a 16 GB PC would otherwise hold a 17 GB scan binned
/// 2 x 2 and page). The opened file goes into `slot` as soon as it is open.
/// The column as the user left it, `open` now: a 4D file folds it away while it is shown (`was`
/// what it was before), and the fold was saved as the user's setting.
fn column_as_left(open: bool, was: Option<bool>) -> bool {
    was.unwrap_or(open)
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

fn hold_file(path: &PathBuf, done: &AtomicUsize, stop: &Arc<AtomicBool>, slot: &std::sync::Mutex<Option<(Arc<Cube>, Microscope)>>, live: &[AtomicU32], binned: &AtomicUsize) -> Result<(Held, Option<Held>), String> {
    // The graphics card started beside the read, so PCA and NMF don't wait for it: after the
    // read, it held up the held data by 0.5-1 s.
    std::thread::spawn(|| {
        let _ = fourd::reduce::card();
    });
    let cube = Arc::new(fourd::open(path)?);
    // The microscope's record beside the file is read here too, not on the window's thread, where
    // a slow share froze the window. A damaged one is no record.
    let mic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fourd::microscope(path))).unwrap_or_default();
    *slot.lock().unwrap() = Some((cube.clone(), mic));
    let room = fsb_engine::memory_free(0).map_or(u64::MAX, |r| r / 2);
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
fn twin_mask_of(cube: &Cube, twin: &Held, cross: Option<usize>, hot: bool) -> Option<Vec<bool>> {
    let file = cube.mask_binned(twin.bin, cross);
    let hot = hot.then(|| prep::hot_pixels(&twin.mean, twin.det, 5.0));
    match (file, hot) {
        (Some(f), Some(h)) if f.len() == h.len() => Some(f.iter().zip(&h).map(|(a, b)| *a || *b).collect()),
        (None, Some(h)) => Some(h),
        (f, _) => f,
    }
}

/// The colour not yet used by a detector, or the next in turn.
/// The rectangle of held pattern pixels between pattern points `a` and `b` (full pattern pixels,
/// x then y, both included) on patterns `det` binned `bin`: [x0, y0, x1, y1] in full pattern
/// pixels, on the held pixels' edges.
fn pattern_cells(a: [f64; 2], b: [f64; 2], det: [usize; 2], bin: usize) -> [f64; 4] {
    let s = bin.max(1) as f64;
    let cell = |v: f64, n: usize| ((v / s).floor().max(0.0) as usize).min(n.saturating_sub(1));
    let (x0, x1) = (cell(a[0].min(b[0]), det[1]), cell(a[0].max(b[0]), det[1]));
    let (y0, y1) = (cell(a[1].min(b[1]), det[0]), cell(a[1].max(b[1]), det[0]));
    [x0 as f64 * s, y0 as f64 * s, (x1 + 1) as f64 * s, (y1 + 1) as f64 * s]
}

/// The rectangle of scan positions between image points `a` and `b` (both included) on a scan of
/// `scan` positions: rows `[0]..[2]`, columns `[1]..[3]`.
fn scan_cells(a: Vec2, b: Vec2, scan: [usize; 2]) -> [usize; 4] {
    let cell = |v: f32, n: usize| (v.floor().max(0.0) as usize).min(n.saturating_sub(1));
    let (x0, x1) = (cell(a.x.min(b.x), scan[1]), cell(a.x.max(b.x), scan[1]));
    let (y0, y1) = (cell(a.y.min(b.y), scan[0]), cell(a.y.max(b.y), scan[0]));
    [y0, x0, y1 + 1, x1 + 1]
}

/// A picked rectangle's outline, white on a dark edge, at least a few points across so that one
/// position or pixel shows when zoomed out.
fn outline(painter: &egui::Painter, r: Rect) {
    let r = Rect::from_center_size(r.center(), r.size().max(Vec2::splat(5.0)));
    painter.rect_stroke(r, 0.0, Stroke::new(3.0, Color32::from_black_alpha(160)), egui::StrokeKind::Middle);
    painter.rect_stroke(r, 0.0, Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Middle);
}

fn next_colour(dets: &[Det]) -> usize {
    (0..COLOURS.len()).find(|c| !dets.iter().any(|d| d.colour == *c)).unwrap_or(dets.len() % COLOURS.len())
}

/// The detector under screen point `q`, and which part: a rim or handle first, then inside.
fn det_at(dets: &[Det], q: Pos2, to_scr: &dyn Fn([f64; 2]) -> Pos2, zoom: f32) -> Option<(usize, Part)> {
    // Rims and handles of every detector come before insides, so a small detector inside a
    // ring can still be reached; of those, the nearest.
    let mut best: Option<(f32, usize, Part)> = None;
    // A small detector's rims grab less, so its middle still moves it.
    let mut offer = |d: f32, band: f32, i: usize, part: Part| {
        if d <= band && best.is_none_or(|b| d < b.0) {
            best = Some((d, i, part));
        }
    };
    for (i, d) in dets.iter().enumerate() {
        match &d.shape {
            DetShape::Ring { c, r0, r1 } => {
                let dist = q.distance(to_scr(*c));
                let (s0, s1) = (*r0 as f32 * zoom, *r1 as f32 * zoom);
                offer((dist - s1).abs(), GRAB.min((s1 - s0) * 0.35).max(1.5), i, Part::Outer);
                if *r0 > 0.0 {
                    offer((dist - s0).abs(), GRAB.min((s1 - s0) * 0.35).max(1.5), i, Part::Inner);
                }
            }
            DetShape::Region(k, pts) => {
                for (h, p) in shapes::handles(*k, pts).iter().enumerate() {
                    offer(to_scr(*p).distance(q), GRAB, i, Part::Handle(h));
                }
            }
        }
    }
    if let Some((_, i, part)) = best {
        return Some((i, part));
    }
    for (i, d) in dets.iter().enumerate().rev() {
        let inside = match &d.shape {
            // A ring's hole isn't inside it: a press there reaches the disc within.
            DetShape::Ring { c, r0, r1 } => (*r0 as f32 * zoom..*r1 as f32 * zoom).contains(&q.distance(to_scr(*c))),
            DetShape::Region(k, pts) => {
                let s: Vec<[f64; 2]> = pts.iter().map(|p| {
                    let v = to_scr(*p);
                    [v.x as f64, v.y as f64]
                }).collect();
                s.len() >= 2 && shapes::contains(*k, &s, [q.x as f64, q.y as f64])
            }
        };
        if inside {
            return Some((i, Part::Move([0.0, 0.0])));
        }
    }
    None
}

/// How a pattern's values make its automatic range, 0 to 1, before black and white are set.
#[derive(Clone, Copy, Debug)]
enum Spread {
    /// Counts: 0 to the 99.9th percentile, of their log if asked.
    Counts { log: bool },
    /// A PCA component's: minus to plus its largest size, zero in the middle.
    Signed,
    /// An NMF component's: its lowest to its highest.
    Unsigned,
}

/// Bars in a pattern's histogram.
const PATTERN_BARS: usize = 128;

/// A pattern as a picture: its values on their automatic range (`spread`), black and white at
/// `lim`'s fractions of it, bent by its gamma, through `map`. Also the histogram of the values
/// over the automatic range, for the contrast control.
fn pattern_picture(pat: &[f32], det: [usize; 2], spread: Spread, lim: FftLimits, map: fsb_engine::Colormap) -> (egui::ColorImage, Vec<u32>) {
    let t: Vec<f32> = match spread {
        Spread::Counts { log } => {
            let v: Vec<f32> = pat.iter().map(|x| if log { x.max(0.0).ln_1p() } else { *x }).collect();
            let mut s: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
            let top = if s.is_empty() {
                1.0
            } else {
                let k = ((s.len() - 1) as f64 * 0.999) as usize;
                *s.select_nth_unstable_by(k, f32::total_cmp).1
            };
            let top = if top > 0.0 { top } else { 1.0 };
            v.iter().map(|x| x / top).collect()
        }
        Spread::Signed => {
            let m = pat.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-30);
            pat.iter().map(|v| 0.5 + 0.5 * v / m).collect()
        }
        Spread::Unsigned => {
            let (lo, hi) = pat.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
            let span = (hi - lo).max(1e-30);
            pat.iter().map(|v| (v - lo) / span).collect()
        }
    };
    // Black to white through the map, as a table: the same steps as the histogram's strip.
    const STEPS: usize = 1024;
    let lut: Vec<Color32> = (0..STEPS)
        .map(|i| {
            let f = (i as f32 / (STEPS - 1) as f32).powf(lim.gamma.max(0.01));
            let c = map.rgb((f * (map.len() - 1) as f32).round() as usize);
            Color32::from_rgb(c[0], c[1], c[2])
        })
        .collect();
    let span = lim.hi - lim.lo;
    let span = if span >= 0.0 { span.max(1e-6) } else { span.min(-1e-6) };
    let mut hist = vec![0u32; PATTERN_BARS];
    let pixels = t
        .iter()
        .map(|x| {
            if x.is_finite() {
                hist[((x.clamp(0.0, 1.0) * PATTERN_BARS as f32) as usize).min(PATTERN_BARS - 1)] += 1;
            }
            let f = (x - lim.lo) / span;
            let f = if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) };
            lut[(f * (STEPS - 1) as f32) as usize]
        })
        .collect();
    (egui::ColorImage::new([det[1], det[0]], pixels), hist)
}

/// A component's pattern as a grey picture: from its lowest to its highest value, or for a
/// signed (PCA) one, zero in the middle grey.
fn component_picture(pat: &[f32], det: [usize; 2], signed: bool) -> egui::ColorImage {
    let (lo, hi) = pat.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
    let gray: Vec<u8> = if signed {
        let m = lo.abs().max(hi.abs()).max(1e-30);
        pat.iter().map(|v| (128.0 + v / m * 127.0).clamp(0.0, 255.0) as u8).collect()
    } else {
        let span = (hi - lo).max(1e-30);
        pat.iter().map(|v| ((v - lo) / span * 255.0).clamp(0.0, 255.0) as u8).collect()
    };
    egui::ColorImage::from_gray([det[1], det[0]], &gray)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_4d_failure_shows_under_the_image_but_not_a_stop() {
        assert_eq!(failure_notes(&[None, Some("no bright disc".into()), Some("stopped".into()), Some("PCA: out of memory".into())]).as_deref(), Some("no bright disc. PCA: out of memory"));
        assert_eq!(failure_notes(&[None, Some("stopped".into())]), None);
    }

    #[test]
    fn runs_stopped_by_a_new_mask_are_started_again() {
        let mut f = FourDUi::default();
        let (_a, rx) = mpsc::channel();
        f.comp_job = Some(CompJob { method: Method::Nmf, full: None, stop: Arc::new(AtomicBool::new(false)), progress: fourd::Progress::new(), rx });
        let stop = Arc::new(AtomicBool::new(false));
        let (_b, rx) = mpsc::channel();
        f.guess_job = Some((stop.clone(), rx, fourd::Progress::new()));
        f.mask_changed();
        assert_eq!(f.again, [Again::Reduce(Method::Nmf), Again::Guess]);
        assert!(f.comp_job.is_none() && f.guess_job.is_none() && stop.load(Ordering::Relaxed));
        // Nothing running: nothing to start.
        let mut g = FourDUi::default();
        g.mask_changed();
        assert!(g.again.is_empty());
    }

    #[test]
    fn work_on_data_that_changes_is_stopped_and_never_arrives() {
        let mut f = FourDUi::default();
        let (comp_stop, ssb_stop, guess_stop) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (_ctx, crx) = mpsc::channel();
        f.comp_job = Some(CompJob { method: Method::Pca, full: None, stop: comp_stop.clone(), progress: fourd::Progress::new(), rx: crx });
        let (_stx, srx) = mpsc::channel();
        f.ssb_job = Some(SsbJob { stop: ssb_stop.clone(), progress: fourd::Progress::new(), rx: srx, key: [0; 11], full: false });
        let (_gtx, grx) = mpsc::channel();
        f.guess_job = Some((guess_stop.clone(), grx, fourd::Progress::new()));
        f.forget_results();
        assert!(f.comp_job.is_none() && f.ssb_job.is_none() && f.guess_job.is_none());
        for s in [comp_stop, ssb_stop, guess_stop] {
            assert!(s.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn a_pattern_is_coloured_between_its_black_and_white() {
        // 1000 pixels 0 to 999: the automatic white is the 99.9th percentile, 998.
        let pat: Vec<f32> = (0..1000).map(|v| v as f32).collect();
        let grey = fsb_engine::Colormap::GREY;
        let full = FftLimits { lo: 0.0, hi: 1.0, gamma: 1.0 };
        let (img, hist) = pattern_picture(&pat, [10, 100], Spread::Counts { log: false }, full, grey);
        assert_eq!(hist.iter().sum::<u32>(), 1000);
        assert_eq!(img.pixels[0], Color32::from_rgb(grey.rgb(0)[0], grey.rgb(0)[1], grey.rgb(0)[2]));
        let top = grey.rgb(grey.len() - 1);
        assert_eq!(img.pixels[999], Color32::from_rgb(top[0], top[1], top[2]));
        // White at half the range: everything above it is white; inverted, black.
        let (img, _) = pattern_picture(&pat, [10, 100], Spread::Counts { log: false }, FftLimits { lo: 0.0, hi: 0.5, gamma: 1.0 }, grey);
        assert_eq!(img.pixels[600], img.pixels[999]);
        let (img, _) = pattern_picture(&pat, [10, 100], Spread::Counts { log: false }, FftLimits { lo: 1.0, hi: 0.0, gamma: 1.0 }, grey);
        assert_eq!(img.pixels[999], Color32::from_rgb(grey.rgb(0)[0], grey.rgb(0)[1], grey.rgb(0)[2]));
        // A PCA component: zero in the middle of the map.
        let (img, _) = pattern_picture(&[-2.0, 0.0, 2.0], [1, 3], Spread::Signed, full, grey);
        let mid = grey.rgb(((grey.len() - 1) as f32 * 0.5).round() as usize);
        let d = (img.pixels[1].r() as i32 - mid[0] as i32).abs();
        assert!(d <= 1, "{:?} vs {mid:?}", img.pixels[1]);
    }

    #[test]
    fn the_first_detectors_sit_on_the_bright_disc() {
        // A 40 x 40 mean pattern with a bright disc of radius 5 at (25, 15).
        let det = [40, 40];
        let mean: Vec<f32> = (0..1600).map(|i| {
            let (x, y) = ((i % 40) as f64 + 0.5, (i / 40) as f64 + 0.5);
            if (x - 25.0).hypot(y - 15.0) < 5.0 { 100.0 } else { 1.0 }
        }).collect();
        let d = first_detectors(&mean, det, 2);
        let DetShape::Ring { c, r0, r1 } = d[0].shape else { panic!() };
        // In full pattern pixels: twice the binned ones. The faint background pulls the centre of
        // mass a little toward the middle.
        assert!((c[0] - 50.0).abs() < 4.0 && (c[1] - 30.0).abs() < 4.0, "{c:?}");
        assert!(r0 == 0.0 && (r1 - 10.0).abs() < 1.0, "{r1}");
        assert!(matches!(d[1].shape, DetShape::Ring { r0, .. } if r0 > r1));
    }

    #[test]
    fn detectors_collect_the_pixels_inside_and_leave_masked_ones_out() {
        let det = [10, 10];
        let rect = DetShape::Region(ShapeKind::Rect, vec![[2.0, 3.0], [5.0, 5.0]]);
        // Pixel centres from 2.5 to 4.5 across, 3.5 and 4.5 down: 3 x 2.
        assert_eq!(rect.pixels(det, 1, None).pixels.len(), 6);
        let mut mask = vec![false; 100];
        mask[3 * 10 + 2] = true;
        assert_eq!(rect.pixels(det, 1, Some(&mask)).pixels.len(), 5);
        // Binned 2 x 2, the same rectangle covers fewer, larger pixels.
        let disc = DetShape::Ring { c: [10.0, 10.0], r0: 0.0, r1: 4.0 };
        assert_eq!(disc.pixels([10, 10], 2, None), Detector::ring([10, 10], 5.0, 5.0, 0.0, 2.0));
    }

    #[test]
    fn picks_are_whole_cells_inside_the_data() {
        // A drag either way gives the same rectangle, ends included, cut to the scan.
        assert_eq!(scan_cells(Vec2::new(5.5, 2.2), Vec2::new(1.1, 7.9), [10, 20]), [2, 1, 8, 6]);
        assert_eq!(scan_cells(Vec2::new(-3.0, 4.0), Vec2::new(99.0, 99.0), [10, 20]), [4, 0, 10, 20]);
        assert_eq!(scan_cells(Vec2::new(f32::NAN, 0.5), Vec2::new(0.5, 0.5), [10, 20]), [0, 0, 1, 1]);
        // Pattern pixels on binned patterns: whole held pixels, in full pattern pixels.
        assert_eq!(pattern_cells([5.0, 3.0], [5.0, 3.0], [8, 8], 2), [4.0, 2.0, 6.0, 4.0]);
        assert_eq!(pattern_cells([40.0, -1.0], [2.5, 1.0], [8, 8], 2), [2.0, 0.0, 16.0, 2.0]);
        // The pixels a picked rectangle collects: the pixel clicked, or the rectangle dragged.
        let one = DetShape::Region(ShapeKind::Rect, vec![[4.0, 2.0], [6.0, 4.0]]);
        // Full pattern pixels 4-5 across and 2-3 down are held pixel 2 across, 1 down.
        assert_eq!(one.pixels([8, 8], 2, None).pixels, vec![(8 + 2, 1.0)]);
        let all = DetShape::Region(ShapeKind::Rect, vec![[0.0, 0.0], [16.0, 16.0]]);
        assert_eq!(all.pixels([8, 8], 2, None).pixels.len(), 64);
    }

    #[test]
    fn rims_are_grabbed_before_insides() {
        let dets = vec![Det { shape: DetShape::Ring { c: [50.0, 50.0], r0: 10.0, r1: 30.0 }, colour: 0 }, Det { shape: DetShape::Ring { c: [50.0, 50.0], r0: 0.0, r1: 5.0 }, colour: 1 }];
        let to_scr = |p: [f64; 2]| Pos2::new(p[0] as f32, p[1] as f32);
        assert_eq!(det_at(&dets, Pos2::new(80.0, 50.0), &to_scr, 1.0), Some((0, Part::Outer)));
        assert_eq!(det_at(&dets, Pos2::new(60.0, 50.0), &to_scr, 1.0), Some((0, Part::Inner)));
        assert_eq!(det_at(&dets, Pos2::new(52.0, 50.0), &to_scr, 1.0), Some((1, Part::Move([0.0, 0.0]))));
        assert_eq!(det_at(&dets, Pos2::new(70.0, 50.0), &to_scr, 1.0), Some((0, Part::Move([0.0, 0.0]))));
        // In a ring's hole, away from its rim and outside the disc: neither.
        let wide = vec![Det { shape: DetShape::Ring { c: [50.0, 50.0], r0: 20.0, r1: 40.0 }, colour: 0 }, dets[1].clone()];
        assert_eq!(det_at(&wide, Pos2::new(61.0, 50.0), &to_scr, 1.0), None);
        assert_eq!(det_at(&wide, Pos2::new(52.0, 50.0), &to_scr, 1.0), Some((1, Part::Move([0.0, 0.0]))));
        assert_eq!(det_at(&dets, Pos2::new(95.0, 50.0), &to_scr, 1.0), None);
    }
}

/// `--bench-4d`: the 4D tools on the file opened, each timed from asking to the binned result
/// shown and to the full-size one (with `STEM_4D_BIN` to hold a small file binned). With no
/// full-size copy (the scan held whole, or no room for one), the first result is the last: each
/// tool's time is then noted once, as `<tool>_s`.
#[cfg(feature = "dev")]
pub(crate) struct FourDBench {
    out: PathBuf,
    step: usize,
    t: Instant,
    res: serde_json::Map<String, serde_json::Value>,
    /// No full-size copy beside the held data, as found once the data is held.
    whole: bool,
}

#[cfg(feature = "dev")]
impl FourDBench {
    pub(crate) fn new(out: PathBuf) -> FourDBench {
        FourDBench { out, step: 0, t: Instant::now(), res: Default::default(), whole: false }
    }
}

#[cfg(feature = "dev")]
impl App {
    pub(crate) fn bench_4d_step(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.fourd_bench.take() else { return };
        ctx.request_repaint();
        let el = b.t.elapsed().as_secs_f64();
        let note = |b: &mut FourDBench, k: &str, v: serde_json::Value| {
            b.res.insert(k.into(), v);
        };
        let f = &mut self.fourd;
        let next = |b: &mut FourDBench| {
            b.step += 1;
            b.t = Instant::now();
        };
        let mut done = false;
        let full_det = f.full.as_ref().map(|h| h.det);
        let whole = b.whole;
        match b.step {
            0 if f.held.is_some() && f.job.is_none() => {
                let h = f.held.as_ref().unwrap();
                note(&mut b, "held", serde_json::json!({"s": el, "bin": h.bin, "det": h.det}));
                let full = f.full.as_ref().map(|h| serde_json::json!({"det": h.det, "packed_bytes": h.bytes(), "from_file": h.full_from_file()}));
                b.whole = full.is_none();
                note(&mut b, "full_copy", full.unwrap_or(serde_json::Value::Null));
                next(&mut b);
            }
            1 if b.whole || f.full_shown.is_some() => {
                if !b.whole {
                    note(&mut b, "sum_image_full_s", el.into());
                }
                (f.active, f.source, f.pat_pick) = (0, Source::Detector, None);
                next(&mut b);
            }
            2 => {
                let shown = f.made.as_ref().is_some_and(|(i, _)| *i == 0);
                if shown && !b.whole && !b.res.contains_key("bright_field_binned_s") {
                    note(&mut b, "bright_field_binned_s", el.into());
                }
                if b.whole && shown || matches!(f.full_shown, Some(FullKey::Image { active: 0, .. })) {
                    note(&mut b, if whole { "bright_field_s" } else { "bright_field_full_s" }, el.into());
                    let [sh, sw] = f.held.as_ref().unwrap().scan;
                    f.pick = Some([sh / 4, sw / 4, sh / 2, sw / 2]);
                    next(&mut b);
                }
            }
            3 => {
                if f.pick_sum.is_some() && !b.whole && !b.res.contains_key("rectangle_sum_binned_s") {
                    note(&mut b, "rectangle_sum_binned_s", el.into());
                }
                if b.whole && f.pick_sum.is_some() || f.full_done[1].as_ref().is_some_and(|(k, o)| matches!(k, FullKey::Sum { .. }) && matches!(**o, FullOut::Sum(_))) {
                    note(&mut b, if whole { "rectangle_sum_s" } else { "rectangle_sum_full_s" }, el.into());
                    f.pick = Some([3, 3, 4, 4]);
                    f.source = Source::Com(ComKind::X);
                    next(&mut b);
                }
            }
            4 => {
                if f.com_shown.is_some() && !b.whole && !b.res.contains_key("com_binned_s") {
                    note(&mut b, "com_binned_s", el.into());
                }
                if b.whole && f.com_shown.is_some() || f.com_shown.is_some_and(|k| k.2 >> 40 == 1) {
                    note(&mut b, if whole { "com_s" } else { "com_full_s" }, el.into());
                    f.source = Source::Detector;
                    next(&mut b);
                    self.fourd_reduce(Method::Pca);
                }
            }
            5 | 6 => {
                let m = if b.step == 5 { "pca" } else { "nmf" };
                let f = &self.fourd;
                if !b.whole && f.comps.as_ref().is_some_and(|r| Some(r.det) != full_det) && !b.res.contains_key(&format!("{m}_binned_s")) {
                    let r = f.comps.as_ref().unwrap();
                    note(&mut b, &format!("{m}_binned_s"), serde_json::json!({"s": el, "det": r.det, "weights": r.weight}));
                }
                if f.comp_job.is_none() && f.comps.as_ref().is_some_and(|r| b.whole || Some(r.det) == full_det) {
                    let r = f.comps.as_ref().unwrap();
                    let key = if b.whole { format!("{m}_s") } else { format!("{m}_full_s") };
                    note(&mut b, &key, serde_json::json!({"s": el, "det": r.det, "on": r.on, "weights": r.weight, "misfit": r.misfit}));
                    next(&mut b);
                    if b.step == 6 {
                        self.fourd_reduce(Method::Nmf);
                    } else {
                        self.fourd_ssb();
                    }
                }
            }
            7 => {
                let f = &self.fourd;
                if f.ssb.is_some() && !b.whole && !b.res.contains_key("ssb_binned_s") {
                    note(&mut b, "ssb_binned_s", el.into());
                }
                if let Some(e) = &f.ssb_note {
                    note(&mut b, "ssb_error", e.clone().into());
                    next(&mut b);
                } else if f.ssb_job.is_none() && (f.ssb_full || b.whole && f.ssb.is_some()) {
                    note(&mut b, if whole { "ssb_s" } else { "ssb_full_s" }, el.into());
                    next(&mut b);
                }
                if b.step == 8 {
                    // The 4D filters: centred and binned 2 x 2, then the bright field again.
                    let f = &mut self.fourd;
                    (f.source, f.active, f.pick) = (Source::Detector, 0, None);
                    (f.centre, f.bin) = (true, 2);
                }
            }
            8 => {
                let f = &self.fourd;
                if f.applied == (true, 2) && !b.res.contains_key("centred_binned_s") {
                    let fd = f.full.as_ref().map(|h| (h.det, h.bin));
                    note(&mut b, "centred_binned_s", serde_json::json!({"s": el, "held": f.held.as_ref().map(|h| (h.det, h.bin)), "full": fd}));
                }
                if let Some(e) = &f.prep_note {
                    note(&mut b, "prep_error", e.clone().into());
                    done = true;
                } else if f.applied == (true, 2) && (b.whole && f.made.as_ref().is_some_and(|(i, _)| *i == 0) || matches!(f.full_shown, Some(FullKey::Image { active: 0, .. }))) {
                    note(&mut b, if whole { "centred_bright_field_s" } else { "centred_bright_field_full_s" }, el.into());
                    done = true;
                }
            }
            _ => {}
        }
        if b.t.elapsed().as_secs_f64() > 300.0 {
            let msg = format!("step {} did not finish", b.step);
            note(&mut b, "error", msg.into());
            done = true;
        }
        if done {
            let text = serde_json::to_string_pretty(&serde_json::Value::Object(b.res.clone())).unwrap();
            let _ = std::fs::write(&b.out, &text);
            println!("{text}");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        self.fourd_bench = Some(b);
    }
}
