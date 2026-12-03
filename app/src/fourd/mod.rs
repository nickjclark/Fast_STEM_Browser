//! 4D-STEM in the window. A 4D file opens like any image: what is shown is the scan image of a
//! virtual detector (the summed counts until the frames are held), so the filters, measuring and
//! the FFT work on it as on any image. Beside it, on the left of the main area, is the
//! diffraction pattern. Each pane shows the sum until something is picked on the other: a click
//! on the scan image shows that position's pattern, a drag the sum of a rectangle of them; a
//! click on the pattern shows that pixel's scan image, a drag a rectangle's. The detectors are
//! drawn on the pattern; the chosen one makes the scan image, which follows it while it is
//! dragged.
//!
//! The data side (reading the file, the held data and its versions, the 4D filters, PCA and NMF,
//! SSB, and which results go stale) is `fsb_engine::fourd::session`; the window keeps the
//! detectors, the picks, the image shown and the full-size results made from what is on screen.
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
//!
//! Files: `detectors.rs` (shapes, what a press grabs), `pattern.rs` (the pattern pane and its
//! menu), `scan.rs` (picking on the scan image), `menus.rs` (the 4D menus), `bar.rs` (the work
//! going on, the components' strip, the panes' buttons, laid out by `picture/side_view.rs`), `full.rs` (results made again at full
//! size), `bench.rs` (`--bench-4d`, dev build).

use std::sync::Arc;
use std::time::Duration;

use eframe::egui;
use fsb_engine::fourd::com::{self, Com};
use fsb_engine::fourd::reduce::Method;
use fsb_engine::fourd::session::{ComKind, Session, Source, twin_mask_of};
use fsb_engine::fourd::{self, Detector, Held};
use fsb_engine::loader::{Loaded, loaded_from};
use fsb_engine::task::{Poll, Task};
use fsb_engine::ResultId;

use crate::{App, drop_later};
use crate::picture::pane::PanZoom;

mod bar;
#[cfg(feature = "dev")]
pub(crate) mod bench;
mod detectors;
mod full;
mod menus;
mod pattern;
mod scan;

pub(crate) use detectors::{Det, DetShape, NewDet};
use detectors::RegionKind;
use detectors::{Part, first_detectors};
use full::{FullJob, FullKey, FullOut};

/// `active` for the detector picked on the pattern: the pixel clicked or the rectangle dragged
/// out, or the whole pattern while nothing is picked (the first image after reading).
const PICKED: usize = usize::MAX;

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
    task: Task<Vec<f32>>,
}

/// The centre of mass being worked out off the window's thread: over which pixels, by quadrants
/// or not, of which held data; it sends the result and the turn with the least curl.
struct ComJob {
    region: Arc<Detector>,
    quadrants: bool,
    held: std::sync::Weak<Held>,
    task: Task<(Com, (f64, bool))>,
}

/// The pattern a profile is of: the scan positions picked and what it was made from.
type ProfileFrom = (Option<[usize; 4]>, PatternFrom);
/// What a pattern's profile sums depend on: the pattern, the centre, and the mask (the cross, its
/// width, hot pixels).
type ProfileKey = (ProfileFrom, [u64; 2], (bool, usize, bool));

/// What the pattern picture was made from, by number, never by where it sits in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatternFrom {
    /// One pattern read from the file while the patterns are being held.
    File,
    /// The held data; a component of components; the full-size data; whether a rectangle's sum
    /// at full size was ready.
    Data { held: ResultId, comp: Option<(ResultId, usize)>, twin: Option<ResultId>, full_sum: bool },
}

#[derive(Default)]
pub(crate) struct FourDUi {
    /// The 4D file this is for, and its channel (a NumPy file's 3-D array can be read several ways,
    /// one channel each, 4D-STEM among them).
    key: Option<u64>,
    channel: usize,
    /// The file's data, its versions, the 4D filters and the work on them.
    pub s: Session,
    /// Full-size results, one for the image (0) and one for the pattern (1): the one being
    /// made, the last one made, and the one wanted now and since when (it is made once that has
    /// been still for `SETTLE`). And the image shown is the full-size one for this.
    full_job: [Option<FullJob>; 2],
    full_done: [Option<(FullKey, Arc<FullOut>)>; 2],
    full_want: [Option<(FullKey, std::time::Instant)>; 2],
    full_shown: Option<FullKey>,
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
    scan_drag: Option<egui::Vec2>,
    /// The pattern pixels picked on the pattern, clicked or dragged out: [x0, y0, x1, y1] in full
    /// pattern pixels; `None` for the whole pattern. They make the image while `active` is PICKED.
    pub pat_pick: Option<[f64; 4]>,
    /// A drag on the pattern: where it started, in full pattern pixels.
    pat_drag: Option<[f64; 2]>,
    /// The sum of the patterns picked (when more than one), of which held data, kept as the start
    /// for the next as a rectangle is dragged out; and one being made.
    pick_sum: Option<([usize; 4], std::sync::Weak<Held>, Arc<Vec<f64>>)>,
    pick_job: Option<([usize; 4], std::sync::Weak<Held>, Task<Vec<f64>>)>,
    /// While the patterns are being read: the one picked on the scan image, read from the file
    /// (row, column), and one being read.
    early: Option<([usize; 2], Vec<f32>)>,
    early_job: Option<([usize; 2], Task<Result<Vec<f32>, String>>)>,
    grab: Option<(usize, Part)>,
    /// The histogram of the pattern shown, over its automatic range, for its contrast control.
    pub pat_hist: Vec<u32>,
    /// What the image shown was made from, when it was a component.
    shown_comp: Option<usize>,
    /// The components' pattern pictures, for the strip in the bar.
    comp_tex: Vec<egui::TextureHandle>,
    /// The image filters are shown and run on the virtual image.
    pub filters: bool,
    /// Measuring is on the pattern pane (the last pane pressed), not the scan image.
    pub on_pattern: bool,
    /// Whether the right column was open before the 4D file, to put back after it.
    col_was: Option<bool>,
    /// The bright disc's radius in full pattern pixels, for measuring in mrad, and its centre.
    pub disc_r: Option<f64>,
    pub disc_c: Option<[f64; 2]>,
    /// The radial and angle profiles are shown under the pattern.
    pub profiles: bool,
    /// The pattern shown, for its profiles: its values, size, whether it is signed (a PCA
    /// component), and the scan positions and data it was made from.
    shown_pat: Option<(Arc<Vec<f32>>, [usize; 2], bool, ProfileFrom)>,
    /// Its sums by ring and degree, for that pattern, centre and mask.
    prof: Option<(ProfileKey, Arc<fourd::profile::PatternPolar>)>,
    /// The bands each profile averages the other over: degrees, and full pattern pixels from the
    /// centre.
    prof_bands: [Option<(f64, f64)>; 2],
    /// The centre of mass, and the detector pixels it was made over.
    com: Option<(Arc<Detector>, bool, Com)>,
    /// What the CoM image shown was made with.
    com_shown: Option<(ComKind, bool, u64, u64, bool)>,
    /// iCoM or iDPC being integrated off the window's thread (three FFTs: 0.2-0.4 s at 1024²),
    /// for that `com_shown` key.
    int_job: Option<((ComKind, bool, u64, u64, bool), Task<Vec<f32>>)>,
}

impl FourDUi {
    /// The 4D file and channel this is for is `s`'s.
    pub(crate) fn shows(&self, s: &Loaded) -> bool {
        self.key == Some(s.key) && self.channel == s.channel
    }

    /// The pixels left out changed (hot pixels, the cross): see `Session::mask_changed`. The image
    /// is made again with the new mask.
    fn mask_changed(&mut self) {
        self.s.mask_changed();
        self.made = None;
    }

    /// Forget everything made from the held data, which has just changed.
    fn forget_results(&mut self) {
        self.stop_full_job();
        self.full_done = Default::default();
        self.full_shown = None;
        self.made = None;
        self.region = None;
        self.image_job = None;
        self.com_job = None;
        self.comp_tex.clear();
        self.com = None;
        self.com_shown = None;
        self.tex_for = None;
    }

    /// Take in what `Session::step` says changed.
    fn data_changed(&mut self, step: &fourd::session::Step) {
        if step.read {
            if let Some(held) = self.s.held.clone() {
                if self.dets.is_empty() {
                    self.dets = first_detectors(&held.mean, held.det, held.bin);
                    self.active = PICKED;
                }
                let disc = fourd::bright_disc(&held.mean, held.det);
                self.disc_r = disc.map(|(_, r)| r * held.bin as f64);
                self.disc_c = disc.map(|(c, _)| [c[0] * held.bin as f64, c[1] * held.bin as f64]);
            }
            self.made = None;
        }
        if step.mask {
            self.made = None;
        }
        if step.data {
            self.forget_results();
        }
        if step.full {
            self.stop_full_job();
            self.full_done = Default::default();
            self.full_shown = None;
        }
        if step.comps {
            self.comp_tex.clear();
            self.tex_for = None;
            self.shown_comp = None;
        }
        if step.rebuilt {
            self.made = None;
            self.region = None;
            self.image_job = None;
            self.com_job = None;
            self.com = None;
            self.com_shown = None;
            self.stop_full_job();
            self.full_shown = None;
            self.tex_for = None;
        }
    }

    /// The chosen detector's pattern pixels on the held data, the mask's left out; worked out
    /// again only when the detector, the held data or the mask changes.
    pub(super) fn region(&mut self) -> Option<Arc<Detector>> {
        let held = self.s.held.clone()?;
        let shape = self.chosen_shape()?;
        let hot_on = self.s.hot_on(held.bin);
        let key = RegionFor { active: self.active, shape: shape.clone(), held: Arc::downgrade(&held), mask: (self.s.cross, self.s.cross_width, hot_on) };
        if let Some((k, r)) = &self.region {
            if k.same(&key) {
                return Some(r.clone());
            }
        }
        let mask = self.s.mask(held.bin);
        let r = Arc::new(shape.pixels(held.det, held.bin, mask.as_deref()));
        self.region = Some((key, r.clone()));
        Some(r)
    }

    /// The chosen detector's shape: a listed one, or (PICKED) the pattern pixels picked, the
    /// whole pattern while none are.
    pub(super) fn chosen_shape(&self) -> Option<DetShape> {
        if self.active != PICKED {
            return self.dets.get(self.active).map(|d| d.shape.clone());
        }
        let h = self.s.held.as_ref()?;
        let [x0, y0, x1, y1] = self.pat_pick.unwrap_or([0.0, 0.0, (h.det[1] * h.bin) as f64, (h.det[0] * h.bin) as f64]);
        Some(DetShape::Region(RegionKind::Rect, vec![[x0, y0], [x1, y1]]))
    }

    /// The image shows each pattern's sum: the whole pattern picked, as after reading.
    pub(super) fn shows_sum(&self) -> bool {
        self.s.source == Source::Detector && self.active == PICKED && self.pat_pick.is_none()
    }

    /// What the pattern pixels picked are called: the sum, one pixel, or a rectangle of them.
    pub(super) fn pick_label(&self) -> String {
        let bin = self.s.held.as_ref().map_or(1, |h| h.bin) as f64;
        match self.pat_pick {
            None => "Sum".into(),
            Some([x0, y0, x1, y1]) if x1 - x0 <= bin && y1 - y0 <= bin => format!("Pixel ({x0}, {y0})"),
            Some([x0, y0, x1, y1]) => format!("Pixels {x0}–{}, {y0}–{}", x1 - 1.0, y1 - 1.0),
        }
    }

    /// Take detector `i` away. The picked pixels make the image if it was the chosen one.
    pub(super) fn remove_det(&mut self, i: usize) {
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
    pub(super) fn pick_pattern(&mut self, held: &Arc<Held>, r: [usize; 4], ctx: &egui::Context) -> Option<Arc<Vec<f64>>> {
        let w = Arc::downgrade(held);
        if let Some((jr, jw, t)) = &mut self.pick_job {
            match t.poll() {
                Poll::Done(sum) => {
                    if jw.ptr_eq(&w) {
                        self.pick_sum = Some((*jr, jw.clone(), Arc::new(sum)));
                    }
                    self.pick_job = None;
                }
                Poll::Running => ctx.request_repaint_after(Duration::from_millis(16)),
                Poll::Lost => self.pick_job = None,
            }
        }
        let ready = self.pick_sum.as_ref().filter(|(pr, pw, _)| *pr == r && pw.ptr_eq(&w)).map(|(_, _, s)| s.clone());
        if ready.is_none() && self.pick_job.is_none() {
            let from = self.pick_sum.as_ref().filter(|(_, pw, _)| pw.ptr_eq(&w)).map(|(pr, _, s)| (*pr, s.clone()));
            let h2 = held.clone();
            let t = Task::spawn(crate::repaint(ctx), move |_| fourd::for_the_view(|| h2.patterns_sum(r, from.as_ref().map(|(pr, s)| (*pr, s.as_slice())))));
            self.pick_job = Some((r, w, t));
            // A full-size sum for the last rectangle would hold the cores up.
            self.stop_full_slot(1);
        }
        ready
    }
}

/// Whether a loaded image is a 4D-STEM file's: its only channel is the summed counts, or (a NumPy
/// file's 3-D array) the channel shown is its reading as 4D-STEM.
pub(crate) fn is_4d(l: &Loaded) -> bool {
    use fsb_engine::formats::{self, FourD};
    use fsb_engine::reader::npy::FOURD_CHANNEL;
    formats::of(&l.path).is_some_and(|f| f.fourd() != FourD::No) && (l.meta.channels == ["Sum"] || l.meta.channels.get(l.channel).is_some_and(|c| c == FOURD_CHANNEL))
}

impl App {
    /// Nothing is being read, prepared or made for the 4D view, at the held size or again at
    /// full size, and the image is the one chosen (for `--screenshot`).
    #[cfg(feature = "dev")]
    pub(crate) fn fourd_settled(&self) -> bool {
        let f = &self.fourd;
        let Some(s) = self.shown.as_ref().filter(|s| self.sel_entry().is_some_and(|e| e.key == s.key)) else { return true };
        if !f.shows(s) {
            // A 4D file just shown is opened on the next frame.
            return !is_4d(s);
        }
        if !f.s.settled() || f.image_job.is_some() || f.com_job.is_some() || f.int_job.is_some() || f.pick_job.is_some() || f.early_job.is_some() || f.full_job.iter().any(|j| j.is_some()) {
            return false;
        }
        // Nothing held: the file couldn't be read, and says so.
        if f.s.held.is_none() {
            return true;
        }
        let (image, field) = match f.s.source {
            Source::Detector => (f.made.as_ref().is_some_and(|(i, _)| *i == f.active), true),
            Source::Com(_) | Source::Dpc(_) => (f.com_shown.is_some(), true),
            Source::Component(c) => (f.shown_comp == Some(c), false),
            Source::Ssb => (f.s.ssb_shown, false),
        };
        // Beside a binned copy, the image and a rectangle's sum are made again at full size.
        let made = |i: usize| f.full_want[i].as_ref().is_some_and(|(k, _)| f.full_done[i].as_ref().is_some_and(|(d, _)| d == k));
        let several = f.pick.is_some_and(|r| r[2].saturating_sub(r[0]) * r[3].saturating_sub(r[1]) > 1);
        image && (f.s.twin().is_none() || ((!field || made(0)) && (!several || made(1))))
    }

    /// Once a frame: start reading a newly shown 4D file, take in what was read and made in the
    /// background (`Session::step`), and keep the scan image in step with the chosen detector.
    pub(crate) fn fourd_step(&mut self, ctx: &egui::Context) {
        let shown = self.shown.clone().filter(|s| self.sel_entry().is_some_and(|e| e.key == s.key));
        let Some(s) = shown.filter(|s| is_4d(s) || (self.fourd.key == Some(s.key) && self.fourd.channel == s.channel)) else {
            self.fourd_forget();
            return;
        };
        if self.fourd.key != Some(s.key) || self.fourd.channel != s.channel {
            self.fourd_forget();
            self.fourd.col_was = Some(self.col.open);
            self.col.open = false;
            let f = &mut self.fourd;
            f.key = Some(s.key);
            f.channel = s.channel;
            f.base = Some(s.clone());
            f.pz = PanZoom::default();
            f.s = Session::open(&s.path, &s.data, s.meta.w * s.meta.h, f.s.want, crate::repaint(ctx));
            return;
        }
        let f = &mut self.fourd;
        let step = f.s.step();
        if let Some(d) = step.repaint {
            ctx.request_repaint_after(d);
        }
        if let Some(sums) = step.live {
            self.fourd_show(sums);
            return;
        }
        let f = &mut self.fourd;
        f.data_changed(&step);
        if let (Source::Ssb, Some(phase)) = (f.s.source, f.s.ssb.clone()) {
            // Settings changed since: run step two again (a tenth of a second); the mask: both.
            // A full-size run going on for other settings gives way to a binned run for these.
            let busy = f.s.ssb_job.as_ref().is_some_and(|j| !j.full || j.key == f.s.ssb_settings());
            if !busy && (f.s.ssb_again || f.s.ssb_key.is_some_and(|k| k != f.s.ssb_settings())) {
                f.s.ssb_again = false;
                self.fourd.s.ssb();
                return;
            }
            let f = &mut self.fourd;
            if !f.s.ssb_shown {
                f.s.ssb_shown = true;
                f.made = None;
                f.shown_comp = None;
                f.com_shown = None;
                self.fourd_show((*phase).clone());
            }
            return;
        }
        let f = &mut self.fourd;
        f.s.ssb_shown = false;
        // The centre of mass over the chosen detector's area.
        let field = match f.s.source {
            Source::Com(k) => Some((k, false)),
            Source::Dpc(k) => Some((k, true)),
            _ => None,
        };
        if let (Some((kind, quadrants)), Some(held)) = (field, f.s.held.clone()) {
            let Some(region) = f.region() else { return };
            let Some(shape) = f.chosen_shape() else { return };
            let w = Arc::downgrade(&held);
            // A centre of mass finished off the window's thread.
            if let Some(job) = &mut f.com_job {
                match job.task.poll() {
                    Poll::Done((c, turn)) => {
                        if job.held.ptr_eq(&w) {
                            f.com = Some((job.region.clone(), job.quadrants, c));
                            if f.s.turn.is_none() {
                                f.s.turn = Some(turn);
                            }
                            f.com_shown = None;
                        }
                        f.com_job = None;
                    }
                    Poll::Running => ctx.request_repaint_after(Duration::from_millis(16)),
                    Poll::Lost => f.com_job = None,
                }
            }
            let fresh = f.com.as_ref().is_some_and(|(r, q, _)| (Arc::ptr_eq(r, &region) || **r == *region) && *q == quadrants) && f.s.turn.is_some();
            if !fresh && f.com_job.is_none() {
                // The quadrants meet at the detector's centre (a ring's), else at the bright disc's.
                let b = held.bin as f64;
                let centre = match &shape {
                    DetShape::Ring { c, .. } => [c[0] / b, c[1] / b],
                    _ => fourd::bright_disc(&held.mean, held.det).map_or([held.det[1] as f64 / 2.0, held.det[0] as f64 / 2.0], |(c, _)| c),
                };
                let (h2, r2) = (held.clone(), region.clone());
                let task = Task::spawn(crate::repaint(ctx), move |_| {
                    fourd::for_the_view(|| {
                        let c = if quadrants { com::dpc(&h2, &r2, centre) } else { com::com(&h2, &r2) };
                        let turn = com::best_turn(&c.x, &c.y, h2.scan);
                        (c, turn)
                    })
                });
                f.com_job = Some(ComJob { region, quadrants, held: w, task });
                f.stop_full_slot(0);
            }
            // Made again from the full-size patterns once still, when the held copy is binned.
            let mut full_com: Option<Arc<FullOut>> = None;
            if fresh && f.com_job.is_none() {
                if let (Some(twin), Some(cube)) = (f.s.twin(), f.s.cube.clone()) {
                    let key = FullKey::Com { shape: shape.clone(), quadrants, mask: (f.s.cross, f.s.cross_width, f.s.hot), data: twin.id() };
                    let (cross, hot, sh) = (f.s.cross.then_some(f.s.cross_width), f.s.hot, shape.clone());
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
            let Some((deg, flip)) = f.s.turn else { return };
            // The full-size one marked in the pixel count's top bits.
            let key = (kind, quadrants, f.com.as_ref().map_or(0, |(r, _, _)| r.pixels.len() as u64) | (full as u64) << 40, deg.to_bits(), flip);
            if f.com_shown != Some(key) {
                let (x, y) = com::turned(&c.x, &c.y, deg, flip);
                if kind == ComKind::Integrated {
                    // Integrated off the window's thread; the image shown stays until it is done.
                    // One at a time: while the turn is dragged, the latest waits for the one going.
                    let done = match &mut f.int_job {
                        Some((_, t)) => match t.poll() {
                            Poll::Done(img) => Some(img),
                            Poll::Running => return,
                            Poll::Lost => None,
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
                            let scan = held.scan;
                            let t = Task::spawn(crate::repaint(ctx), move |_| fourd::for_the_view(|| com::integrate(&x, &y, scan)));
                            f.int_job = Some((key, t));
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
        if let (Source::Component(c), Some(r)) = (f.s.source, f.s.comps.clone()) {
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
        let (Some(held), Some(_)) = (f.s.held.clone(), f.base.clone()) else { return };
        let Some(want) = f.region() else { return };
        let w = Arc::downgrade(&held);
        let n = held.scan[0] * held.scan[1];
        if let Some(job) = &mut f.image_job {
            match job.task.poll() {
                Poll::Done(img) => {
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
                Poll::Running => {
                    ctx.request_repaint_after(Duration::from_millis(16));
                    return;
                }
                Poll::Lost => f.image_job = None,
            }
        }
        let f = &mut self.fourd;
        let same = f.made.as_ref().is_some_and(|(i, m)| *i == f.active && (Arc::ptr_eq(m, &want) || **m == *want));
        if f.image_job.is_some() {
            return;
        }
        if same {
            // Made again from the full-size patterns once still, when the held copy is binned.
            let (Some(twin), Some(shape), Some(cube)) = (f.s.twin(), f.chosen_shape(), f.s.cube.clone()) else { return };
            let key = FullKey::Image { active: f.active, shape: shape.clone(), mask: (f.s.cross, f.s.cross_width, f.s.hot), data: twin.id() };
            if f.full_shown.as_ref() == Some(&key) {
                return;
            }
            let (cross, hot) = (f.s.cross.then_some(f.s.cross_width), f.s.hot);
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
        let totals = f.s.totals.as_ref().filter(|(tw, _)| tw.ptr_eq(&w)).map(|(_, t)| t.clone());
        // The whole pattern is quickest from the totals, being made now: the summed image shown
        // while reading stays until then.
        if f.shows_sum() && totals.is_none() && !held.is_rebuilt() {
            return;
        }
        let (h2, d2) = (held.clone(), want.clone());
        let task = Task::spawn(crate::repaint(ctx), move |_| fourd::for_the_view(|| h2.image_of(&d2, from.as_ref().map(|(d, i)| (&**d, i.as_slice())), totals.as_deref().map(|t| t.as_slice()))));
        f.image_job = Some(ImageJob { active: f.active, det: want, held: w, task });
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
        if meta.scale.is_none() && f.s.step_pm > 0.0 && f.s.mic.step_m.is_some() {
            (meta.scale, meta.unit) = (Some(f.s.step_pm / 1000.0), "nm".into());
        }
        let l = loaded_from(base.key, base.channel, base.path.clone(), meta, data, 1, f.version);
        let l = Arc::new(match self.hand_scales.of(&base) {
            Some(nm) => l.with_pixel_size(nm),
            None => l,
        });
        self.pic.gpu.offer_first(&l);
        self.shown = Some(l);
    }

    /// Drop everything held for the last 4D file, stopping its work.
    fn fourd_forget(&mut self) {
        let f = &mut self.fourd;
        if f.key.is_none() {
            return;
        }
        f.s.stop_all();
        if let Some(open) = f.col_was.take() {
            self.col.open = open;
        }
        let f = &mut self.fourd;
        f.stop_full_job();
        let want = f.s.want;
        drop_later(f.s.prep_full.lock().unwrap().take());
        drop_later(std::mem::take(&mut f.s));
        *f = FourDUi::default();
        f.s.want = want;
    }

    /// What the image shows: the chosen detector, or the summed counts until the patterns are held.
    pub(crate) fn fourd_image_name(&self) -> Option<String> {
        let f = &self.fourd;
        // Made from binned patterns, said: the full-size result follows once things are still.
        let binned = |b: usize| if b > 1 { format!("  ·  binned {b} × {b}") } else { String::new() };
        let size = |full: bool| binned(if full { f.s.full.as_ref().map_or(1, |t| t.bin) } else { f.s.held.as_ref().map_or(1, |h| h.bin) });
        if f.s.source == Source::Ssb && f.s.ssb_shown {
            return Some(format!("SSB phase{}", size(f.s.ssb_full)));
        }
        let com_full = f.com_shown.is_some_and(|k| k.2 >> 40 == 1);
        if let (Source::Com(k), Some(_)) = (f.s.source, f.com_shown) {
            let name = match k {
                ComKind::Integrated => "iCoM".into(),
                k => format!("CoM {}", k.name().to_lowercase()),
            };
            return Some(format!("{name}{}", size(com_full)));
        }
        if let (Source::Dpc(k), Some(_)) = (f.s.source, f.com_shown) {
            let name = match k {
                ComKind::Integrated => "iDPC".into(),
                k => format!("DPC {}", k.name().to_lowercase()),
            };
            return Some(format!("{name}{}", size(com_full)));
        }
        if let (Some(c), Some(r)) = (f.shown_comp, &f.s.comps) {
            let m = if r.method == Method::Pca { "PCA" } else { "NMF" };
            return Some(format!("{m} {}{}", c + 1, binned(r.bin)));
        }
        let from = f.s.rebuilt_for.map_or(String::new(), |(_, n)| format!("  ·  rebuilt from {n}"));
        let name = match f.made.as_ref().map(|(i, _)| *i) {
            Some(PICKED) => Some(f.pick_label()),
            Some(i) => f.dets.get(i).map(|d| d.name().to_string()),
            None => None,
        };
        match (&f.s.held, name) {
            (Some(_), Some(n)) => Some(format!("{n}{from}{}", size(f.full_shown.is_some()))),
            _ => Some("Sum".into()),
        }
    }

    /// The image filters are hidden and not run: a 4D file is shown and its Filters switch is off.
    pub(crate) fn filters_hidden(&self) -> bool {
        self.fourd_on() && !self.fourd.filters && !self.shown.as_ref().is_some_and(|s| self.layers.on_data(s.key))
    }

    /// The right-hand column as the user left it (`column_as_left`).
    pub(crate) fn column_setting(&self) -> bool {
        column_as_left(self.col.open, self.fourd.col_was)
    }

    /// The scale for measuring on the patterns: mrad a pixel when the bright disc and the
    /// convergence angle give it, else pixels.
    pub(crate) fn fourd_pattern_scale(&self) -> fsb_engine::measure::Scale {
        match self.fourd_mrad_per_px() {
            Some(k) => fsb_engine::measure::Scale::square(k, "mrad"),
            None => fsb_engine::measure::Scale::pixels(),
        }
    }

    /// mrad a full pattern pixel: the convergence semi-angle (from the file or typed in) over the
    /// bright disc's radius, whatever the camera length. `None` until both are known.
    pub(crate) fn fourd_mrad_per_px(&self) -> Option<f64> {
        let f = &self.fourd;
        f.disc_r.filter(|r| *r > 0.0 && f.s.mrad_set && f.s.mrad > 0.0).map(|r| f.s.mrad / r)
    }
}

/// The column as the user left it, `open` now: a 4D file folds it away while it is shown (`was`
/// what it was before), and the fold was saved as the user's setting.
fn column_as_left(open: bool, was: Option<bool>) -> bool {
    was.unwrap_or(open)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::detectors::pattern_cells;
    use super::scan::scan_cells;
    use eframe::egui::Vec2;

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
        let one = DetShape::Region(RegionKind::Rect, vec![[4.0, 2.0], [6.0, 4.0]]);
        // Full pattern pixels 4-5 across and 2-3 down are held pixel 2 across, 1 down.
        assert_eq!(one.pixels([8, 8], 2, None).pixels, vec![(8 + 2, 1.0)]);
        let all = DetShape::Region(RegionKind::Rect, vec![[0.0, 0.0], [16.0, 16.0]]);
        assert_eq!(all.pixels([8, 8], 2, None).pixels.len(), 64);
    }

}
