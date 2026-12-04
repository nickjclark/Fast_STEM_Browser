//! The 4D view in the window. A 4D file opens on its scan: the picture beside it is a virtual
//! detector's image, made by the engine from the file's graph, and the pane on the left is the
//! diffraction pattern, the mean of them all until something is picked on the scan image: a click
//! shows that position's pattern, a drag the sum of a rectangle of them. The detector of the box
//! that makes the picture is drawn on the pattern, and dragging it, or drawing a rectangle, sets
//! that box's settings, so the picture follows through the engine like any other setting.
//!
//! The scan itself (the held patterns) arrives with the engine's results for the picture
//! (`graph::asking::ScanNow`); until it is read the picture is the sum of the patterns read so
//! far. The window keeps only how you look: the pattern's pan and zoom and colouring, the picks, the
//! profiles, and the sum of a rectangle at full size.
//!
//! Files: `detectors.rs` (shapes, what a press grabs), `pattern.rs` (the pattern pane and its
//! menu), `scan.rs` (picking on the scan image), `bar.rs` (the panes' buttons and the detector's
//! settings bar), `comps.rs` (the strip of a PCA or NMF box's components and the pattern of the one picked), `full.rs` (a rectangle's sum made again at full size), `bench.rs`
//! (`--bench-4d`, dev build).

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use eframe::egui;
use fsb_engine::fourd::{self, Held};
use fsb_engine::loader::Loaded;
use fsb_engine::task::{Poll, Task};
use fsb_engine::ResultId;

use crate::picture::pane::PanZoom;

mod around;
mod bar;
mod comps;
#[cfg(feature = "dev")]
pub(crate) mod bench;
#[cfg(feature = "dev")]
pub(crate) mod script;
mod detectors;
mod full;
mod glue;
mod pattern;
mod scan;

use around::{Around, Event, Measuring};

pub(crate) use detectors::NewDet;
use full::{FullJob, FullKey};

/// The pattern pane's picture: what it was made from, by number, never by where it sits in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PatternFrom {
    /// One pattern read from the file while the patterns are being held.
    File,
    /// The held data; the full-size data beside it; whether a rectangle's sum at full size was ready.
    Data { held: ResultId, twin: Option<ResultId>, full_sum: bool },
}

/// The pattern a profile is of: the scan positions picked and what it was made from.
type ProfileFrom = (Option<[usize; 4]>, PatternFrom);
/// What a pattern's profile sums depend on: the pattern, the centre, and whether pixels are left out.
type ProfileKey = (ProfileFrom, [u64; 2], usize);

/// The bright disc of a scan's mean pattern, for the detectors' presets and for measuring: found
/// once for each held data.
#[derive(Clone, Copy)]
pub(super) struct Disc {
    held: ResultId,
    /// Where the presets are placed, in full pattern pixels (the pattern's middle when no disc is found).
    pub placed: ([f64; 2], f64),
    /// The disc, in full pattern pixels, when there is one.
    pub found: Option<([f64; 2], f64)>,
}

#[derive(Default)]
pub(crate) struct FourDUi {
    /// The file this is for.
    key: Option<u64>,
    /// The 4D files already opened onto their scan, once each.
    opened: HashSet<u64>,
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
    /// The detector drawing tool armed in the settings bar.
    pub tool: Option<NewDet>,
    /// A polygon being clicked out, in full pattern pixels.
    poly: Option<Vec<[f64; 2]>>,
    /// A drag on the pattern that moves or reshapes the detector: which part it has hold of.
    grab: Option<detectors::Part>,
    /// A rectangle being dragged out on the pattern: where it started, in full pattern pixels.
    pat_drag: Option<[f64; 2]>,
    /// The sum of the patterns picked (when more than one), of which held data, kept as the start
    /// for the next as a rectangle is dragged out; and one being made.
    pick_sum: Option<([usize; 4], std::sync::Weak<Held>, Arc<Vec<f64>>)>,
    pick_job: Option<([usize; 4], std::sync::Weak<Held>, Task<Vec<f64>>)>,
    /// A rectangle's sum at full size, made once things are still: the one being made, the last one
    /// made, and the one wanted now and since when.
    full_job: Option<FullJob>,
    full_done: Option<(FullKey, Option<Arc<Vec<f64>>>)>,
    full_want: Option<(FullKey, std::time::Instant)>,
    /// While the patterns are being read: the file, opened for the patterns clicked on the scan
    /// image; the one picked (row, column, its size and values), and one being read.
    early_cube: Option<Arc<fourd::Cube>>,
    early: Option<([usize; 2], [usize; 2], Vec<f32>)>,
    early_job: Option<([usize; 2], Task<Result<(Arc<fourd::Cube>, Vec<f32>), String>>)>,
    /// The histogram of the pattern shown, over its automatic range, for its contrast control.
    pub pat_hist: Vec<u32>,
    /// Measuring is on the pattern pane (the last pane pressed), not the scan image.
    pub on_pattern: bool,
    /// The bright disc of the scan shown.
    disc: Option<Disc>,
    /// The radial and angle profiles are shown under the pattern.
    pub profiles: bool,
    /// The pattern shown, for its profiles: its values, size, and the scan positions and data it
    /// was made from.
    shown_pat: Option<(Arc<Vec<f32>>, [usize; 2], ProfileFrom)>,
    /// Its sums by ring and degree, for that pattern, centre and mask.
    prof: Option<(ProfileKey, Arc<fourd::profile::PatternPolar>)>,
    /// The bands each profile averages the other over: degrees, and full pattern pixels from the
    /// centre.
    prof_bands: [Option<(f64, f64)>; 2],
    /// The maps of the components' strip as pictures, for which set of components.
    comp_tex: Option<(u64, Vec<egui::TextureHandle>)>,
    /// The pattern of the component shown as a picture, for which component and look.
    comp_pat: Option<((u64, usize, u64), egui::TextureHandle)>,
    /// What the view asked of the window in the call in hand.
    events: Vec<Event>,
}

impl FourDUi {
    /// The pattern pane has a picture of a pattern.
    #[cfg(feature = "dev")]
    pub(crate) fn has_pattern(&self) -> bool {
        self.tex.is_some()
    }

    /// The values of the pattern the pane shows.
    #[cfg(feature = "dev")]
    pub(crate) fn shown_pattern(&self) -> Option<Vec<f32>> {
        self.shown_pat.as_ref().map(|p| p.0.to_vec())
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
            self.stop_full_job();
        }
        ready
    }

    /// Everything of the last file is let go: the picks, the sums and what the pattern showed.
    fn forget(&mut self) {
        let opened = std::mem::take(&mut self.opened);
        let (profiles, on_pattern, pz) = (self.profiles, self.on_pattern, self.pz);
        *self = FourDUi::default();
        self.opened = opened;
        self.profiles = profiles;
        self.on_pattern = on_pattern;
        self.pz = pz;
        self.pz.fit = true;
    }
}

/// Whether a loaded image is a 4D-STEM file's: its only channel is the summed counts, or (a NumPy
/// file's 3-D array) the channel shown is its reading as 4D-STEM.
pub(crate) fn is_4d(l: &Loaded) -> bool {
    use fsb_engine::formats::{self, FourD};
    use fsb_engine::reader::npy::FOURD_CHANNEL;
    formats::of(&l.path).is_some_and(|f| f.fourd() != FourD::No) && (l.meta.channels == ["Sum"] || l.meta.channels.get(l.channel).is_some_and(|c| c == FOURD_CHANNEL))
}

/// The key of a 4D file's scan among its outputs.
const SCAN: &str = "4D scan";

impl FourDUi {
    /// Nothing is being read or made for the 4D view and the picture is the finished one (for
    /// `--screenshot`); `on` is whether the 4D view is on.
    #[cfg(feature = "dev")]
    pub(super) fn settled(&self, env: &Around, on: bool) -> bool {
        let Some(s) = env.shown.filter(|s| env.selected == Some(s.key)) else { return true };
        if !is_4d(s) {
            return true;
        }
        if !self.opened.contains(&s.key) || self.pick_job.is_some() || self.early_job.is_some() || self.full_job.is_some() {
            return false;
        }
        match env.layers.scan_now() {
            Some(n) => n.scan().is_some() && n.full,
            None => !on,
        }
    }

    /// Once a frame: a 4D file just shown is opened on its scan; what the last file picked is let
    /// go when another comes; and what is found once for each scan is found.
    pub(super) fn step(&mut self, env: &Around, ctx: &egui::Context) {
        let shown = env.shown.cloned().filter(|s| env.selected == Some(s.key));
        let key = shown.as_ref().map(|s| s.key);
        if self.key != key {
            self.forget();
            self.key = key;
        }
        let Some(s) = shown else { return };
        // A 4D file opens on its scan, with a virtual detector on Sum, once: another output picked
        // afterwards stays picked.
        let on_screen = env.layers.file_on_screen().is_some_and(|(k, _)| k == s.key);
        if is_4d(&s) && on_screen && !self.opened.contains(&s.key) && env.layers.extra_outputs(s.key).iter().any(|e| e.0 == SCAN) {
            self.opened.insert(s.key);
            self.tell(Event::PickOutput((s.key, s.channel), s.meta.channels.clone()));
            ctx.request_repaint();
        }
        let held = env.layers.scan_now().and_then(|n| n.scan()).map(|s| s.held.clone());
        if let Some(held) = held {
            if self.disc.is_none_or(|d| d.held != held.id()) {
                let found = fourd::bright_disc(&held.mean, held.det).map(|(c, r)| ([c[0] * held.bin as f64, c[1] * held.bin as f64], r * held.bin as f64));
                let placed = fsb_engine::fourd::shapes::disc_on(&held.mean, held.det, held.bin);
                self.disc = Some(Disc { held: held.id(), placed, found });
            }
            // What was read from the file for a pattern picked meanwhile is let go.
            self.early = None;
            self.early_cube = None;
        } else {
            self.disc = None;
        }
    }

    /// The scan's rows and columns of positions: from the patterns once read, else from what the
    /// file will give.
    pub(super) fn scan_dims(env: &Around) -> Option<[usize; 2]> {
        if let Some(h) = env.layers.scan_now().and_then(|n| n.scan()) {
            return Some(h.held.scan);
        }
        env.layers.scan_dims()
    }

    /// What the image beside the pattern is called: the box that makes it, then that it is made
    /// from binned patterns while the finished result is on its way.
    pub(super) fn image_name(env: &Around) -> Option<String> {
        let view = env.layers.scan_view()?;
        let (file, _) = env.layers.file_on_screen()?;
        let name = env.layers.tool_summary(file, view.tool?)?;
        let bin = env.layers.scan_now().filter(|n| !n.full).and_then(|n| n.scan()).map_or(1, |s| s.held.bin);
        Some(if bin > 1 { format!("{name}  ·  binned {bin} × {bin}") } else { name })
    }

    /// The scale for measuring on the patterns: mrad a pixel when the bright disc and the
    /// convergence angle give it, else pixels.
    pub(super) fn pattern_scale(&self, env: &Around) -> fsb_engine::measure::Scale {
        match self.mrad_per_px(env) {
            Some(k) => fsb_engine::measure::Scale::square(k, "mrad"),
            None => fsb_engine::measure::Scale::pixels(),
        }
    }

    /// The convergence semi-angle in mrad: from the file or typed in.
    pub(super) fn convergence(env: &Around) -> Option<f64> {
        env.layers.scan_now().and_then(|n| n.scan()).and_then(|s| s.microscope.semi_angle).map(|a| a * 1e3).filter(|m| *m > 0.0)
    }

    /// mrad a full pattern pixel: the convergence semi-angle over the bright disc's radius,
    /// whatever the camera length. `None` until both are known.
    pub(super) fn mrad_per_px(&self, env: &Around) -> Option<f64> {
        let r = self.disc.and_then(|d| d.found).map(|d| d.1).filter(|r| *r > 0.0)?;
        Some(Self::convergence(env)? / r)
    }
}

#[cfg(test)]
mod tests {
    use super::detectors::pattern_cells;
    use super::scan::scan_cells;
    use super::detectors::{DetShape, RegionKind};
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
