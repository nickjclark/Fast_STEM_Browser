//! Spectrum images in the window (EELS and EDS from Velox, EELS from DM). A file holding one opens
//! in the spectrum view, which takes the main area as the 4D view does: the spectrum on the left,
//! the image on the right. The image is an energy window's (each spectrum's total until a window
//! is dragged), shown as the file's image, so saving, measuring and the filters work on it as on
//! any image.
//!
//! - On the image: the pointer shows that position's spectrum; a click keeps it; a drag sums a
//!   rectangle's spectra. Sum (top right of the spectrum) goes back to the whole image's.
//! - On the spectrum: a drag makes an energy window (or moves or resizes the one there), and the
//!   image follows it live. With an energy table (`EnergyIndex`) that has had to skip channels,
//!   the window's edges snap to stored channels while dragging and the exact image is made once
//!   it is let go. Wheel zooms the energy axis; double-click shows all of it.
//! - PCA (`spectrum::decompose`) or NMF (`spectrum::nmf`, the 4D view's NMF), on the whole scan or
//!   the rectangle picked, over every channel or the energy window, in the background: each
//!   component's map and spectrum in a strip under the panes (with PCA's scree plot); Rebuild from
//!   n puts the cube rebuilt from n components in place of the data.
//!
//! Every read, sum, window and PCA runs off the window's thread (`fsb_engine::task::Task`).

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use fsb_engine::loader::{Loaded, loaded_from};
use fsb_engine::spectrum::{self as sp, Control, EelsSignal, EnergyAxis, EnergyIndex, LossKind, PcaRegion, SpectrumSettings};
use fsb_engine::task::{Poll, Task};

use crate::App;
use crate::pane::PanZoom;

/// Working memory for one background call: half of what is free, at most 8 GB.
fn limit() -> usize {
    fsb_engine::memory_room(0).map_or(2 << 30, |r| (r / 2) as usize).clamp(256 << 20, 8 << 30)
}

/// Run `f` with a control wired to the task's stop and progress.
fn with_control<T>(cx: &fsb_engine::task::Cx, f: impl FnOnce(&Control) -> T) -> T {
    let stop = || cx.stopped();
    let report = |what: &'static str, frac: f64| cx.report(frac as f32, what);
    let ctl = Control::new(&stop, &report);
    f(&ctl)
}

/// One spectrum image the file holds: ready to read, or EDS still to be decoded.
#[derive(Clone)]
struct Item {
    name: String,
    signal: Option<Arc<EelsSignal>>,
    file: Option<Arc<sp::SpectrumFile>>,
}

/// A curve on the spectrum pane: values on an energy axis.
#[derive(Clone)]
struct Curve {
    axis: EnergyAxis,
    v: Arc<Vec<f64>>,
}

/// Components found by PCA or NMF, over `rect` and on `energy`, and their maps as small pictures.
pub(crate) struct Comps {
    method: &'static str,
    rect: sp::Rect,
    energy: EnergyAxis,
    spectra: Vec<Vec<f32>>,
    maps: Vec<Vec<f32>>,
    /// Each component's share: of the variance (PCA) or of the fitted counts (NMF).
    share: Vec<f64>,
    /// PCA: every component's share, for the scree plot.
    scree: Vec<f64>,
    /// PCA: the suggested count and how far to trust it.
    suggested: Option<(usize, String)>,
    notes: Vec<String>,
    tex: Vec<egui::TextureHandle>,
}

/// The most components kept for the strip and for rebuilding.
const MOST_COMPS: usize = 32;

/// The PCA of `region` of `s`, as components (Poisson weighting unless the data has negative
/// values; many channels, as EDS has, binned to at most 2048).
fn run_pca(s: &EelsSignal, region: &PcaRegion, ctl: &Control) -> Result<Comps, String> {
    let bin = region.channels.len().div_ceil(2048).max(1);
    let lim = limit();
    let run = |poisson: bool| {
        let settings = SpectrumSettings { poisson: sp::Setting::Value(poisson), memory_limit: lim, ..SpectrumSettings::default() };
        sp::decompose_binned(s, region, bin, &settings, ctl)
    };
    let d = match run(true) {
        Err(sp::SpectrumError::Invalid(_)) => run(false).map(|mut d| {
            d.notes.push("Without Poisson weighting: the data has negative values.".into());
            d
        }),
        r => r,
    }
    .map_err(|e| e.to_string())?;
    let kept = d.kept().min(MOST_COMPS);
    let scree = d.explained_ratio();
    let mut notes = d.notes.clone();
    if d.bin > 1 {
        notes.push(format!("Every {} channels added into one.", d.bin));
    }
    Ok(Comps {
        method: "PCA",
        rect: d.region.rect,
        energy: d.energy.clone(),
        spectra: (0..kept).map(|k| d.component(k).unwrap_or_default()).collect(),
        maps: (0..kept).map(|k| d.loading(k).unwrap_or_default()).collect(),
        share: scree.iter().take(kept).copied().collect(),
        scree,
        suggested: Some((d.advice.count.clamp(1, kept), d.advice.note.clone())),
        notes,
        tex: Vec::new(),
    })
}

/// NMF with `k` components of `region` of `s` (many channels binned to at most 2048).
fn run_nmf(s: &EelsSignal, region: &PcaRegion, k: usize, stop: &fsb_engine::layers::Stop) -> Result<Comps, String> {
    let bin = region.channels.len().div_ceil(2048).max(1);
    let r = sp::nmf(s, region, bin, k, limit(), stop).map_err(|e| e.to_string())?;
    let mut notes = r.notes;
    if let Some(m) = r.misfit {
        notes.push(format!("Misfit {:.2} % of the data, on the {}, {:.1} s.", m * 100.0, r.on, r.secs));
    }
    if r.bin > 1 {
        notes.push(format!("Every {} channels added into one.", r.bin));
    }
    Ok(Comps { method: "NMF", rect: r.rect, energy: r.energy, spectra: r.spectra, maps: r.maps, share: r.share, scree: Vec::new(), suggested: None, notes, tex: Vec::new() })
}

/// What a drag on the spectrum is doing: making a window from an energy, moving the window (by
/// the energy grabbed), or moving one edge.
#[derive(Clone, Copy)]
enum PlotDrag {
    New(f64),
    Move(f64, (f64, f64)),
    Left,
    Right,
}

#[derive(Default)]
pub(crate) struct SpecUi {
    /// The file shown in the spectrum view, and its image as read (for its description).
    key: Option<u64>,
    base: Option<Arc<Loaded>>,
    /// Switched off by choosing Images: files open as images until a spectrum image is chosen.
    pub off: bool,
    open_job: Option<Task<Result<Vec<Item>, String>>>,
    items: Vec<Item>,
    which: usize,
    load_job: Option<Task<Result<EelsSignal, String>>>,
    error: Option<String>,
    /// The spectrum image as read, and the one the view reads (it, or the cube rebuilt from
    /// components).
    orig: Option<Arc<EelsSignal>>,
    sig: Option<Arc<EelsSignal>>,
    index: Option<Arc<EnergyIndex>>,
    index_job: Option<Task<Result<EnergyIndex, String>>>,
    total: Option<Curve>,
    total_job: Option<Task<Result<Vec<f64>, String>>>,
    /// The energy window, in the axis' unit; `None` for every channel (the sum image).
    pub window: Option<(f64, f64)>,
    /// The window image shown: its channels, and whether exactly those.
    shown_win: Option<(Range<usize>, bool)>,
    img_job: Option<(Range<usize>, Task<Result<(Vec<f64>, bool), String>>)>,
    /// Scan positions picked on the image (x, y, w, h); `None` for the whole image.
    pub pick: Option<sp::Rect>,
    pick_sum: Option<(sp::Rect, Curve)>,
    pick_job: Option<(sp::Rect, Task<Result<Vec<f64>, String>>)>,
    scan_drag: Option<Vec2>,
    /// The position under the pointer, and its spectrum.
    hover: Option<[usize; 2]>,
    hover_curve: Option<([usize; 2], Curve)>,
    /// The spectrum pane's energy range shown, `None` for all; counts on a log scale.
    view: Option<(f64, f64)>,
    pub log: bool,
    plot_drag: Option<PlotDrag>,
    /// The image being drawn is the spectrum view's.
    pub image_pane: bool,
    version: u64,
    /// PCA or NMF: running, done, and the component shown as the image.
    pca_job: Option<Task<Result<Comps, String>>>,
    comps: Option<Comps>,
    /// PCA and NMF on the rectangle picked only, and on the energy window only.
    pub in_rect: bool,
    pub in_window: bool,
    pub shown_comp: Option<usize>,
    comp_shown: Option<usize>,
    pub count: usize,
    /// Rebuild from this many components; and the count the rebuilt cube was made with.
    pub rebuild: Option<usize>,
    rebuilt_for: Option<usize>,
    /// Whether the right column was open before, to put back after.
    col_was: Option<bool>,
}

impl SpecUi {
    fn names(&self) -> Vec<String> {
        self.items.iter().map(|i| i.name.clone()).collect()
    }

    /// Forget everything made from the cube the view reads, which has just changed.
    fn data_changed(&mut self) {
        self.index = None;
        self.index_job = None;
        self.total = None;
        self.total_job = None;
        self.shown_win = None;
        self.img_job = None;
        self.pick_sum = None;
        self.pick_job = None;
        self.hover_curve = None;
    }

    /// The window's channels on the cube read now (all of them without a window).
    fn channels(&self) -> Option<Range<usize>> {
        let s = self.sig.as_ref()?;
        Some(match self.window {
            Some((a, b)) => s.energy.channels_between(a, b),
            None => 0..s.ne,
        })
    }

    /// The background work going on: what, how far, and its stop.
    fn bars(&self) -> Vec<(String, f32, Arc<std::sync::atomic::AtomicBool>)> {
        let mut out = Vec::new();
        let mut add = |what: &str, t: Option<(f32, String, Arc<std::sync::atomic::AtomicBool>)>| {
            if let Some((f, said, flag)) = t {
                out.push((if said.is_empty() { what.to_string() } else { format!("{what}: {said}") }, f, flag));
            }
        };
        fn of<T>(t: &Option<Task<T>>) -> Option<(f32, String, Arc<std::sync::atomic::AtomicBool>)> {
            t.as_ref().map(|t| {
                let (f, w) = t.progress();
                (f, w, t.flag())
            })
        }
        add("Opening", of(&self.open_job));
        add("Decoding EDS", of(&self.load_job));
        add("Energy table", of(&self.index_job));
        add("Decomposing", of(&self.pca_job));
        out
    }
}

/// The spectrum images a file holds, for the list: EELS cubes by their energy range, EDS.
fn open_items(path: &std::path::Path) -> Result<Vec<Item>, String> {
    let mut f = sp::open(path).map_err(|e| e.to_string())?;
    let signals: Vec<EelsSignal> = std::mem::take(&mut f.signals);
    let f = Arc::new(f);
    let mut out: Vec<Item> = signals
        .into_iter()
        .map(|s| {
            let name = match s.kind {
                LossKind::LowLoss => format!("EELS low-loss ({:.0}–{:.0} {})", s.energy.offset, s.energy.end(), s.energy.unit),
                LossKind::CoreLoss => format!("EELS core-loss ({:.0}–{:.0} {})", s.energy.offset, s.energy.end(), s.energy.unit),
                LossKind::Eds => "EDS".to_string(),
            };
            Item { name, signal: Some(Arc::new(s)), file: None }
        })
        .collect();
    if f.eds_si.is_some() {
        out.push(Item { name: "EDS".into(), signal: None, file: Some(f) });
    }
    if out.is_empty() {
        return Err("No spectrum image".into());
    }
    Ok(out)
}

/// Round numbers for an axis from `a` to `b`: about `n` of them.
fn ticks(a: f64, b: f64, n: usize) -> Vec<f64> {
    if !(b > a) || !a.is_finite() || !b.is_finite() {
        return Vec::new();
    }
    let raw = (b - a) / n.max(1) as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag);
    let mut t = (a / step).ceil() * step;
    let mut out = Vec::new();
    while t <= b + step * 1e-9 && out.len() < 50 {
        out.push(t + 0.0);
        t += step;
    }
    out
}

/// A number for an axis label, with no more decimals than the step needs.
fn label(v: f64, step: f64) -> String {
    let d = if step >= 1.0 { 0 } else { (-step.log10().floor()) as usize };
    let s = format!("{v:.d$}");
    if s == "-0" { "0".into() } else { s }
}

/// Counts for an axis label: short, with k and M.
fn count_label(v: f64) -> String {
    let a = v.abs();
    if a >= 1e6 {
        format!("{:.1}M", v / 1e6)
    } else if a >= 1e4 {
        format!("{:.0}k", v / 1e3)
    } else if a >= 10.0 || v == 0.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.2}")
    }
}

/// The rectangle of scan positions between image points `a` and `b`, both included.
fn cells(a: Vec2, b: Vec2, nx: usize, ny: usize) -> sp::Rect {
    let cell = |v: f32, n: usize| (v.floor().max(0.0) as usize).min(n.saturating_sub(1));
    let (x0, x1) = (cell(a.x.min(b.x), nx), cell(a.x.max(b.x), nx));
    let (y0, y1) = (cell(a.y.min(b.y), ny), cell(a.y.max(b.y), ny));
    sp::Rect { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 }
}

/// Whether a loaded image is a file's that holds spectrum images.
pub(crate) fn has_spectra(l: &Loaded) -> bool {
    !l.meta.spectra.is_empty() && !crate::fourd_ui::is_4d(l)
}

impl App {
    /// Nothing is being read or made for the spectrum view (for `--screenshot`).
    #[cfg(feature = "dev")]
    pub(crate) fn spectrum_settled(&self) -> bool {
        let f = &self.spec;
        f.open_job.is_none() && f.load_job.is_none() && f.total_job.is_none() && f.img_job.is_none() && f.index_job.is_none() && f.pca_job.is_none() && f.pick_job.is_none()
    }

    /// The spectrum view is on: a file with a spectrum image is shown.
    pub(crate) fn spectrum_on(&self) -> bool {
        self.spec.key.is_some() && self.spec.sig.is_some() && self.shown.as_ref().is_some_and(|s| Some(s.key) == self.spec.key)
    }

    /// Once a frame: open a newly shown file's spectrum images, take in what was made in the
    /// background, and keep the image in step with the energy window.
    pub(crate) fn spectrum_step(&mut self, ctx: &egui::Context) {
        let shown = self.shown.clone().filter(|s| self.sel_entry().is_some_and(|e| e.key == s.key));
        let Some(s) = shown.filter(|s| !self.spec.off && (has_spectra(s) || self.spec.key == Some(s.key))) else {
            self.spectrum_forget();
            return;
        };
        if self.spec.key != Some(s.key) {
            self.spectrum_forget();
            let path = s.path.clone();
            let f = &mut self.spec;
            f.key = Some(s.key);
            f.base = Some(s.clone());
            f.open_job = Some(Task::spawn(crate::repaint(ctx), move |_| open_items(&path)));
            return;
        }
        let repaint = || crate::repaint(ctx);
        let f = &mut self.spec;
        // The file opened: its list, and the first spectrum image read.
        if let Some(t) = &mut f.open_job {
            match t.poll() {
                Poll::Done(Ok(items)) => {
                    f.open_job = None;
                    f.items = items;
                    f.which = 0;
                    self.spectrum_choose(0, ctx);
                }
                Poll::Done(Err(e)) => {
                    f.open_job = None;
                    f.error = Some(e);
                }
                Poll::Running => {}
                Poll::Lost => f.open_job = None,
            }
            return;
        }
        let f = &mut self.spec;
        if let Some(t) = &mut f.load_job {
            match t.poll() {
                Poll::Done(Ok(s)) => {
                    f.load_job = None;
                    let s = Arc::new(s);
                    if let Some(i) = f.items.get_mut(f.which) {
                        i.signal = Some(s.clone());
                    }
                    self.spectrum_use(s);
                }
                Poll::Done(Err(e)) => {
                    f.load_job = None;
                    f.error = Some(e);
                }
                Poll::Running => {}
                Poll::Lost => f.load_job = None,
            }
            return;
        }
        let f = &mut self.spec;
        let Some(sig) = f.sig.clone() else { return };
        if f.col_was.is_none() {
            f.col_was = Some(self.col.open);
            self.col.open = false;
        }
        let f = &mut self.spec;
        // The PCA finished.
        if let Some(t) = &mut f.pca_job {
            match t.poll() {
                Poll::Done(Ok(c)) => {
                    f.pca_job = None;
                    if let Some((n, _)) = c.suggested {
                        f.count = n;
                    }
                    f.count = f.count.clamp(1, c.spectra.len().max(1));
                    f.comps = Some(c);
                    f.shown_comp = None;
                    f.rebuild = None;
                }
                Poll::Done(Err(e)) => {
                    f.pca_job = None;
                    f.error = Some(e);
                }
                Poll::Running => {}
                Poll::Lost => f.pca_job = None,
            }
        }
        // Rebuilt from components, or back to the data as read.
        let want_rebuilt = f.rebuild.filter(|_| f.comps.is_some());
        if want_rebuilt != f.rebuilt_for {
            let (Some(orig), Some(c)) = (f.orig.clone(), f.comps.as_ref()) else { return };
            let next = match want_rebuilt {
                Some(n) => match rebuilt(&orig, c, n) {
                    Ok(r) => Arc::new(r),
                    Err(e) => {
                        f.error = Some(e.to_string());
                        f.rebuild = None;
                        orig
                    }
                },
                None => orig,
            };
            f.rebuilt_for = f.rebuild;
            f.sig = Some(next);
            f.data_changed();
            return;
        }
        // The whole image's spectrum, and the energy table when windows aren't quick without.
        if f.total.is_none() && f.total_job.is_none() {
            let s2 = sig.clone();
            f.total_job = Some(Task::spawn(repaint(), move |cx| with_control(cx, |ctl| s2.sum_spectrum(sp::Rect::full(s2.nx, s2.ny), limit(), ctl).map_err(|e| e.to_string()))));
        }
        if let Some(t) = &mut f.total_job {
            if let Poll::Done(r) = t.poll() {
                f.total_job = None;
                match r {
                    Ok(v) => f.total = Some(Curve { axis: sig.energy.clone(), v: Arc::new(v) }),
                    Err(e) => f.error = Some(e),
                }
            }
        }
        if f.index.is_none() && f.index_job.is_none() && !sig.quick_windows() {
            let s2 = sig.clone();
            // The table in at most a quarter of the free memory.
            let lim = limit() / 2;
            f.index_job = Some(Task::spawn(repaint(), move |cx| with_control(cx, |ctl| EnergyIndex::build(&s2, lim, ctl).map_err(|e| e.to_string()))));
        }
        if let Some(t) = &mut f.index_job {
            match t.poll() {
                Poll::Done(Ok(ix)) => {
                    f.index_job = None;
                    f.index = Some(Arc::new(ix));
                }
                Poll::Done(Err(e)) => {
                    // Windows are read from the file instead: slower, but they work.
                    f.index_job = None;
                    if !e.contains("Stopped") {
                        f.error = Some(format!("Energy table: {e}"));
                    }
                    f.index = None;
                }
                Poll::Running | Poll::Lost => {}
            }
        }
        // The summed spectrum of the positions picked.
        if let Some(r) = f.pick.filter(|r| r.pixels() > 1) {
            if f.pick_sum.as_ref().is_none_or(|(pr, _)| *pr != r) {
                if let Some((jr, t)) = &mut f.pick_job {
                    match t.poll() {
                        Poll::Done(Ok(v)) => {
                            let jr = *jr;
                            f.pick_job = None;
                            f.pick_sum = Some((jr, Curve { axis: sig.energy.clone(), v: Arc::new(v) }));
                        }
                        Poll::Done(Err(_)) | Poll::Lost => f.pick_job = None,
                        Poll::Running => ctx.request_repaint_after(Duration::from_millis(16)),
                    }
                }
                if f.pick_job.is_none() && f.pick_sum.as_ref().is_none_or(|(pr, _)| *pr != r) {
                    let s2 = sig.clone();
                    f.pick_job = Some((r, Task::spawn(repaint(), move |cx| with_control(cx, |ctl| s2.sum_spectrum(r, limit(), ctl).map_err(|e| e.to_string())))));
                }
            }
        }
        // A component's map as the image.
        if let (Some(k), Some(c)) = (f.shown_comp, f.comps.as_ref()) {
            if f.comp_shown != Some(k) {
                if let (Some(m), Some(s)) = (c.maps.get(k), f.orig.as_ref()) {
                    let m = whole_map(m, c.rect, s.nx, s.ny);
                    f.comp_shown = Some(k);
                    f.shown_win = None;
                    self.spectrum_show(m);
                }
            }
            return;
        }
        f.comp_shown = None;
        // The image follows the energy window. Made off the window's thread; the image shown
        // stays until the new one is ready, and changes meanwhile wait for it.
        let Some(ch) = f.channels() else { return };
        let dragging = f.plot_drag.is_some();
        if let Some((jc, t)) = &mut f.img_job {
            match t.poll() {
                Poll::Done(Ok((img, exact))) => {
                    let jc = jc.clone();
                    f.img_job = None;
                    if img.len() == sig.nx * sig.ny {
                        f.shown_win = Some((jc, exact));
                        self.spectrum_show(img.iter().map(|&v| v as f32).collect());
                    }
                }
                Poll::Done(Err(e)) => {
                    f.img_job = None;
                    f.shown_win = Some((ch.clone(), true));
                    f.error = Some(e);
                }
                Poll::Running => {
                    ctx.request_repaint_after(Duration::from_millis(16));
                    return;
                }
                Poll::Lost => f.img_job = None,
            }
        }
        let f = &mut self.spec;
        let done = f.shown_win.as_ref().is_some_and(|(c, exact)| *c == ch && (*exact || dragging));
        if done || f.img_job.is_some() {
            return;
        }
        let (s2, ix, c2) = (sig.clone(), f.index.clone(), ch.clone());
        let quick = dragging && ix.is_some();
        let task = Task::spawn(repaint(), move |cx| {
            with_control(cx, |ctl| {
                let full = sp::Rect::full(s2.nx, s2.ny);
                match ix {
                    Some(ix) if quick || ix.step() == 1 => ix.window(c2).map(|(img, info)| (img, info.exact)),
                    Some(ix) => ix.exact_window(&s2, c2, limit(), ctl).map(|img| (img, true)),
                    None => s2.window_image(full, c2, limit(), ctl).map(|img| (img, true)),
                }
                .map_err(|e| e.to_string())
            })
        });
        f.img_job = Some((ch, task));
    }

    /// Show spectrum image `i` of the file's list.
    pub(crate) fn spectrum_choose(&mut self, i: usize, ctx: &egui::Context) {
        let f = &mut self.spec;
        let Some(item) = f.items.get(i).cloned() else { return };
        f.which = i;
        f.load_job = None;
        f.error = None;
        if let Some(s) = item.signal {
            self.spectrum_use(s);
        } else if let Some(file) = item.file {
            f.load_job = Some(Task::spawn(crate::repaint(ctx), move |cx| with_control(cx, |ctl| file.read_eds(limit(), ctl).map_err(|e| e.to_string()))));
        }
    }

    /// Read spectrum image `s` from now on, starting afresh.
    fn spectrum_use(&mut self, s: Arc<EelsSignal>) {
        let f = &mut self.spec;
        // EDS counts at the lowest energies (the detector's noise peak) dwarf the X-ray lines.
        f.log = s.kind == LossKind::Eds;
        if f.count == 0 {
            f.count = 4;
        }
        f.orig = Some(s.clone());
        f.sig = Some(s);
        f.data_changed();
        f.window = None;
        f.pick = None;
        f.view = None;
        f.comps = None;
        f.pca_job = None;
        f.shown_comp = None;
        f.comp_shown = None;
        f.rebuild = None;
        f.rebuilt_for = None;
        self.im.fit = true;
    }

    /// Show `data` (one value per scan position) as the file's image.
    fn spectrum_show(&mut self, data: Vec<f32>) {
        let f = &mut self.spec;
        let (Some(base), Some(s)) = (f.base.clone(), f.sig.clone()) else { return };
        if data.len() != s.nx * s.ny {
            return;
        }
        f.version += 1;
        let mut meta = base.meta.clone();
        meta.w = s.nx;
        meta.h = s.ny;
        meta.frames = 1;
        (meta.scale, meta.unit) = if s.spatial.unit == "nm" { (Some(s.spatial.dx), "nm".into()) } else { (None, String::new()) };
        let l = Arc::new(loaded_from(base.key, base.channel, base.path.clone(), meta, data, 1, f.version));
        self.gpu.offer_first(&l);
        self.shown = Some(l);
    }

    /// Drop everything held for the last file, stopping its work, and show the file's own image
    /// again if it is still the one selected.
    fn spectrum_forget(&mut self) {
        let f = &mut self.spec;
        if f.key.is_none() {
            return;
        }
        if let Some(open) = f.col_was.take() {
            self.col.open = open;
        }
        let key = f.key;
        let off = f.off;
        crate::drop_later(std::mem::take(&mut self.spec));
        self.spec.off = off;
        // Ours was the image shown: the file's own comes back.
        if let (Some(k), Some(s)) = (key, self.shown.clone()) {
            if s.key == k {
                match self.loader.get(k, self.channel) {
                    Some(Ok(l)) => {
                        self.im.fit = true;
                        self.replace_shown(l);
                    }
                    _ => self.shown = None,
                }
            }
        }
    }

    /// What the image shows, for its label and for saving.
    pub(crate) fn spectrum_image_name(&self) -> Option<String> {
        let f = &self.spec;
        let s = f.sig.as_ref()?;
        let from = f.rebuilt_for.map_or(String::new(), |n| format!("  ·  rebuilt from {n}"));
        if let (Some(k), Some(c)) = (f.comp_shown, &f.comps) {
            return Some(format!("{} {}", c.method, k + 1));
        }
        let e = &s.energy;
        let name = match &f.shown_win {
            Some((c, exact)) if *c != (0..s.ne) => {
                let (a, b) = (e.energy(c.start), e.energy(c.end));
                let d = if e.dispersion < 0.1 { 2 } else if e.dispersion < 1.0 { 1 } else { 0 };
                format!("{}{a:.d$}–{b:.d$} {}", if *exact { "" } else { "≈ " }, e.unit)
            }
            _ => "Sum".into(),
        };
        Some(format!("{name}{from}"))
    }

    /// On the image (`rect`, pan and zoom `view`): the pointer's position gives its spectrum, a
    /// click keeps it, a drag sums a rectangle. True while a drag is picking.
    pub(crate) fn spectrum_scan_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, view: &PanZoom) -> bool {
        let f = &mut self.spec;
        let Some(s) = f.sig.clone() else { return false };
        let at = |q: Pos2| view.to_image(rect, q);
        let inside = |v: Vec2| v.x >= 0.0 && v.y >= 0.0 && v.x < s.nx as f32 && v.y < s.ny as f32;
        f.hover = resp.hover_pos().map(at).filter(|v| inside(*v)).map(|v| [v.x as usize, v.y as usize]);
        if resp.drag_started_by(egui::PointerButton::Primary) {
            f.scan_drag = ui.input(|i| i.pointer.press_origin()).filter(|q| rect.contains(*q)).map(at);
        }
        if let Some(a) = f.scan_drag {
            if let Some(q) = resp.interact_pointer_pos() {
                f.pick = Some(cells(a, at(q), s.nx, s.ny));
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.scan_drag = None;
            }
            return true;
        }
        if resp.clicked() {
            if let Some(v) = resp.interact_pointer_pos().map(at) {
                f.pick = inside(v).then(|| cells(v, v, s.nx, s.ny));
            }
        }
        false
    }

    /// The positions picked, outlined on the image in `rect` (pan and zoom `pz`).
    fn spectrum_scan_draw(&self, ui: &egui::Ui, rect: Rect, pz: &PanZoom) {
        let Some(r) = self.spec.pick else { return };
        let a = pz.to_screen(rect, Vec2::new(r.x as f32, r.y as f32));
        let b = pz.to_screen(rect, Vec2::new((r.x + r.w) as f32, (r.y + r.h) as f32));
        let r = Rect::from_min_max(a, b);
        let r = Rect::from_center_size(r.center(), r.size().max(Vec2::splat(5.0)));
        let p = ui.painter_at(rect);
        p.rect_stroke(r, 0.0, Stroke::new(3.0, Color32::from_black_alpha(160)), egui::StrokeKind::Middle);
        p.rect_stroke(r, 0.0, Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Middle);
    }

    /// The curve the spectrum pane shows, and what it is.
    fn spectrum_curve(&mut self) -> Option<(Curve, String)> {
        let f = &mut self.spec;
        let s = f.sig.clone()?;
        // The pointer's position, read where it is (a fraction of a millisecond).
        if let Some(h) = f.hover {
            if f.hover_curve.as_ref().is_none_or(|(p, _)| *p != h) {
                if let Ok(v) = s.spectrum(h[0], h[1]) {
                    f.hover_curve = Some((h, Curve { axis: s.energy.clone(), v: Arc::new(v) }));
                }
            }
            if let Some((_, c)) = &f.hover_curve {
                return Some((c.clone(), format!("Pixel ({}, {})", h[0], h[1])));
            }
        }
        if let (Some(k), Some(c)) = (f.shown_comp, &f.comps) {
            if let Some(v) = c.spectra.get(k) {
                return Some((Curve { axis: c.energy.clone(), v: Arc::new(v.iter().map(|&x| x as f64).collect()) }, format!("{} {}", c.method, k + 1)));
            }
        }
        match f.pick {
            Some(r) if r.pixels() == 1 => {
                if f.hover_curve.as_ref().is_none_or(|(p, _)| *p != [r.x, r.y]) {
                    if let Ok(v) = s.spectrum(r.x, r.y) {
                        f.hover_curve = Some(([r.x, r.y], Curve { axis: s.energy.clone(), v: Arc::new(v) }));
                    }
                }
                f.hover_curve.as_ref().map(|(_, c)| (c.clone(), format!("Pixel ({}, {})", r.x, r.y)))
            }
            Some(r) => {
                let name = format!("Sum of {} × {} at ({}, {})", r.w, r.h, r.x, r.y);
                f.pick_sum.as_ref().filter(|(pr, _)| *pr == r).map(|(_, c)| (c.clone(), name.clone())).or_else(|| f.pick_sum.as_ref().map(|(_, c)| (c.clone(), name)))
            }
            None => f.total.clone().map(|c| (c, "Sum".into())),
        }
    }

    /// The spectrum pane in `rect`: the curve, its axes, the energy window to drag.
    fn spectrum_plot(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, p.bgv);
        let font = egui::FontId::proportional(11.0);
        let Some(sig) = self.spec.sig.clone() else {
            let msg = match &self.spec.error {
                Some(e) => e.clone(),
                None => "Reading…".into(),
            };
            painter.text(rect.center(), egui::Align2::CENTER_CENTER, msg, egui::FontId::proportional(13.0), p.text2);
            return;
        };
        let curve = self.spectrum_curve();
        let f = &mut self.spec;
        let e = sig.energy.clone();
        let (lo_all, hi_all) = (e.offset, e.energy(e.channels.saturating_sub(1)));
        let (x0, x1) = f.view.unwrap_or((lo_all, hi_all));
        let plot = Rect::from_min_max(Pos2::new(rect.left() + 58.0, rect.top() + 34.0), Pos2::new(rect.right() - 14.0, rect.bottom() - 34.0));
        if plot.width() < 40.0 || plot.height() < 40.0 {
            return;
        }
        let sx = |v: f64| plot.left() + ((v - x0) / (x1 - x0).max(1e-12)) as f32 * plot.width();
        let ex = |px: f32| x0 + ((px - plot.left()) / plot.width()) as f64 * (x1 - x0);
        // Counts over the energies in view.
        let log = f.log;
        let tr = |v: f64| if log { v.max(1e-3).log10() } else { v };
        let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
        if let Some((c, _)) = &curve {
            for (k, &v) in c.v.iter().enumerate() {
                let x = c.axis.energy(k);
                if x >= x0 && x <= x1 && v.is_finite() && (!log || v > 0.0) {
                    y0 = y0.min(tr(v));
                    y1 = y1.max(tr(v));
                }
            }
        }
        if !(y1 > y0) {
            (y0, y1) = if y1.is_finite() { (y1 - 1.0, y1 + 1.0) } else { (0.0, 1.0) };
        }
        let pad = (y1 - y0) * 0.05;
        let (y0, y1) = (if log || y0 < 0.0 { y0 - pad } else { 0.0f64.min(y0) }, y1 + pad);
        let sy = |v: f64| plot.bottom() - ((v - y0) / (y1 - y0)) as f32 * plot.height();
        // The energy window.
        if let Some((a, b)) = f.window {
            let c = e.channels_between(a, b);
            let (wa, wb) = (sx(e.energy(c.start) - e.dispersion / 2.0), sx(e.energy(c.end) - e.dispersion / 2.0));
            let r = Rect::from_x_y_ranges(wa.max(plot.left())..=wb.min(plot.right()), plot.y_range());
            if r.width() > 0.0 {
                painter.rect_filled(r, 0.0, p.accent.gamma_multiply(0.25));
            }
            for x in [wa, wb] {
                if x >= plot.left() && x <= plot.right() {
                    painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], Stroke::new(1.0, p.accent));
                }
            }
        }
        // Axes and their numbers.
        let grid = Stroke::new(1.0, p.line.gamma_multiply(0.5));
        let xt = ticks(x0, x1, ((plot.width() / 80.0) as usize).max(2));
        let step = if xt.len() > 1 { xt[1] - xt[0] } else { 1.0 };
        for t in &xt {
            let x = sx(*t);
            painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], grid);
            painter.text(Pos2::new(x, plot.bottom() + 3.0), egui::Align2::CENTER_TOP, label(*t, step), font.clone(), p.text2);
        }
        painter.text(Pos2::new(plot.right(), rect.bottom() - 3.0), egui::Align2::RIGHT_BOTTOM, if e.calibrated { format!("Energy ({})", e.unit) } else { "Channel".into() }, font.clone(), p.text3);
        for t in ticks(y0, y1, ((plot.height() / 50.0) as usize).max(2)) {
            let y = sy(t);
            painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], grid);
            let v = if log { 10f64.powf(t) } else { t };
            painter.text(Pos2::new(plot.left() - 4.0, y), egui::Align2::RIGHT_CENTER, count_label(v), font.clone(), p.text2);
        }
        painter.text(Pos2::new(rect.left() + 4.0, plot.top() - 4.0), egui::Align2::LEFT_BOTTOM, if log { "Counts (log)" } else { "Counts" }, font.clone(), p.text3);
        painter.rect_stroke(plot, 0.0, Stroke::new(1.0, p.line), egui::StrokeKind::Middle);
        // The curve: one point per screen pixel at most (the highest and lowest in it).
        if let Some((c, name)) = &curve {
            let mut pts: Vec<Pos2> = Vec::new();
            let n = c.v.len();
            let first = ((x0 - c.axis.offset) / c.axis.dispersion).floor().max(0.0) as usize;
            let last = (((x1 - c.axis.offset) / c.axis.dispersion).ceil().max(0.0) as usize + 1).min(n);
            for k in first.min(n)..last {
                let v = c.v[k];
                if !v.is_finite() || (log && v <= 0.0) {
                    continue;
                }
                pts.push(Pos2::new(sx(c.axis.energy(k)), sy(tr(v)).clamp(plot.top(), plot.bottom())));
            }
            painter.with_clip_rect(plot).add(egui::Shape::line(pts, Stroke::new(1.3, p.text)));
            painter.text(Pos2::new(plot.left() + 6.0, rect.top() + 8.0), egui::Align2::LEFT_TOP, name, egui::FontId::proportional(12.0), p.text);
        }
        // The window's energies.
        if let Some((a, b)) = f.window {
            let c = e.channels_between(a, b);
            let d = if e.dispersion < 0.1 { 2 } else if e.dispersion < 1.0 { 1 } else { 0 };
            let txt = format!("{:.d$}–{:.d$} {}", e.energy(c.start), e.energy(c.end), e.unit);
            painter.text(Pos2::new(plot.right() - 4.0, plot.top() + 4.0), egui::Align2::RIGHT_TOP, txt, font.clone(), p.accent);
        }
        // Pressing and dragging.
        let resp = ui.interact(plot, ui.scope_id().with("spectrum plot"), Sense::click_and_drag());
        if let Some(q) = resp.hover_pos() {
            let v = ex(q.x);
            painter.text(Pos2::new(plot.right() - 4.0, plot.bottom() - 4.0), egui::Align2::RIGHT_BOTTOM, format!("{} {}", label(v, step / 10.0), e.unit), font.clone(), p.text3);
            // Wheel: zoom the energy axis about the pointer.
            let scroll = ui.input(|i| i.smooth_scroll_delta.y + i.zoom_delta().log2() * 200.0);
            if scroll.abs() > 0.1 {
                let k = (-(scroll as f64) / 300.0).exp();
                let (na, nb) = (v - (v - x0) * k, v + (x1 - v) * k);
                let min_span = e.dispersion * 8.0;
                f.view = if nb - na >= hi_all - lo_all { None } else if nb - na < min_span { Some((v - min_span / 2.0, v + min_span / 2.0)) } else { Some((na.max(lo_all), nb.min(hi_all))) };
            }
        }
        if resp.double_clicked() {
            f.view = None;
        }
        let grab = |x: f32| -> Option<PlotDrag> {
            let (a, b) = f.window?;
            let c = e.channels_between(a, b);
            let (wa, wb) = (sx(e.energy(c.start) - e.dispersion / 2.0), sx(e.energy(c.end) - e.dispersion / 2.0));
            if (x - wa).abs() <= 5.0 {
                Some(PlotDrag::Left)
            } else if (x - wb).abs() <= 5.0 {
                Some(PlotDrag::Right)
            } else if x > wa && x < wb {
                Some(PlotDrag::Move(ex(x), (a, b)))
            } else {
                None
            }
        };
        if let Some(q) = resp.hover_pos() {
            if matches!(grab(q.x), Some(PlotDrag::Left | PlotDrag::Right)) {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
        }
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(q) = ui.input(|i| i.pointer.press_origin()) {
                f.plot_drag = Some(grab(q.x).unwrap_or(PlotDrag::New(ex(q.x))));
            }
        }
        if let (Some(d), Some(q)) = (f.plot_drag, resp.interact_pointer_pos()) {
            let v = ex(q.x.clamp(plot.left(), plot.right()));
            let lo = |a: f64, b: f64| (a.min(b), a.max(b));
            f.window = Some(match (d, f.window) {
                (PlotDrag::New(a), _) => lo(a, v),
                (PlotDrag::Move(at, (a, b)), _) => (a + v - at, b + v - at),
                (PlotDrag::Left, Some((_, b))) => lo(v, b),
                (PlotDrag::Right, Some((a, _))) => lo(a, v),
                (_, None) => lo(v, v),
            });
            f.comp_shown = None;
            f.shown_comp = None;
        }
        if f.plot_drag.is_some() && (resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down())) {
            f.plot_drag = None;
        }
    }

    /// The main area in the spectrum view: the spectrum on the left, the image on the right, and
    /// the components under both when there are some.
    pub(crate) fn spectrum_area(&mut self, ui: &mut egui::Ui, rect: Rect, w: crate::compare::Which) {
        let strip = if self.spec.comps.is_some() { 110.0 } else { 0.0 };
        let panes = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.bottom() - strip));
        let mid = crate::main_view::beside_mid(panes, self.beside_split);
        let a = Rect::from_min_max(panes.min, Pos2::new(mid - 1.0, panes.bottom()));
        let b = Rect::from_min_max(Pos2::new(mid + 1.0, panes.top()), panes.max);
        self.spectrum_plot(ui, a);
        let slot = self.slots.slot("main right");
        self.spec.image_pane = true;
        self.spec.hover = None;
        self.draw_part(ui, b, crate::compare::Part::Image(w), true, slot, 0);
        self.spec.image_pane = false;
        let pz = self.im;
        self.spectrum_scan_draw(ui, b, &pz);
        if let Some(name) = self.spectrum_image_name() {
            self.part_label(ui, b, crate::compare::Which::Final, &name);
        }
        self.spectrum_corner(ui, a, true);
        self.spectrum_corner(ui, b, false);
        self.beside_divider(ui, panes, mid);
        self.spectrum_jobs(ui, panes);
        if strip > 0.0 {
            self.spectrum_strip(ui, Rect::from_min_max(Pos2::new(rect.left(), panes.bottom()), rect.max));
        }
        self.layers.note_rect("cursor_echo", Rect::NOTHING);
    }

    /// Each pane's buttons at its top right: the spectrum's Sum, Log and Fit; the image's Sum,
    /// Fit and 1:1.
    fn spectrum_corner(&mut self, ui: &mut egui::Ui, rect: Rect, plot: bool) {
        // The image's sit left of Swap, which is drawn in the main area's top right corner.
        let right = if plot { rect.right() } else { rect.right() - 52.0 };
        let area = Rect::from_min_size(Pos2::new(right - 200.0, rect.top() + 6.0), egui::vec2(194.0, 22.0));
        let ppp = ui.ctx().pixels_per_point();
        ui.scope_builder(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
            let f = &mut self.spec;
            if plot {
                if ui.small_button("Fit").on_hover_text("Show every energy").clicked() {
                    f.view = None;
                }
                ui.toggle_value(&mut f.log, "Log");
                if f.pick.is_some() && ui.small_button("Sum").on_hover_text("The whole image's spectrum").clicked() {
                    f.pick = None;
                }
            } else {
                if ui.small_button("1:1").clicked() {
                    self.im.actual_pixels(ppp);
                }
                if ui.small_button("Fit").clicked() {
                    self.im.fit = true;
                }
                let f = &mut self.spec;
                if (f.window.is_some() || f.shown_comp.is_some()) && ui.small_button("Sum").on_hover_text("Each spectrum's total").clicked() {
                    f.window = None;
                    f.shown_comp = None;
                }
            }
        });
    }

    /// The work going on, at the bottom left of the panes, each with its progress and Stop; and
    /// the last error.
    fn spectrum_jobs(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let jobs = self.spec.bars();
        let note = self.spec.error.clone();
        if jobs.is_empty() && note.is_none() {
            return;
        }
        let h = 26.0 * jobs.len() as f32 + 8.0 + if note.is_some() { 34.0 } else { 0.0 };
        let area = Rect::from_min_size(Pos2::new(rect.left() + 8.0, rect.bottom() - h - 8.0), egui::vec2(380.0_f32.min(rect.width() - 16.0), h));
        ui.painter().rect_filled(area, 4.0, Color32::from_black_alpha(170));
        let mut clear = false;
        ui.scope_builder(egui::UiBuilder::new().max_rect(area.shrink(4.0)), |ui| {
            if let Some(n) = &note {
                ui.horizontal(|ui| {
                    ui.add(egui::Label::new(RichText::new(n).size(11.0).color(p.warn)).wrap());
                    if ui.small_button("×").clicked() {
                        clear = true;
                    }
                });
            }
            for (what, fr, stop) in &jobs {
                ui.horizontal(|ui| {
                    let bar = egui::ProgressBar::new(*fr).text(RichText::new(format!("{what}  {:.0} %", fr * 100.0)).size(11.5));
                    ui.add(bar.desired_width(ui.available_width() - 50.0));
                    if !stop.load(Ordering::Relaxed) && ui.small_button("Stop").clicked() {
                        stop.store(true, Ordering::Relaxed);
                    }
                });
            }
        });
        if clear {
            self.spec.error = None;
        }
        if !jobs.is_empty() {
            ui.ctx().request_repaint_after(Duration::from_millis(150));
        }
    }

    /// The PCA under the panes: the scree plot, then each component's map with its number and
    /// share. Clicking one shows its map as the image and its spectrum on the left.
    fn spectrum_strip(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        ui.painter().rect_filled(rect, 0.0, p.bg2);
        let ctx = ui.ctx().clone();
        let f = &mut self.spec;
        let Some(c) = f.comps.as_mut() else { return };
        // PCA: the scree plot, each component's share of the variance, log scale.
        let wide = if c.scree.is_empty() { 0.0 } else { 200.0 };
        let scree = Rect::from_min_size(rect.min + egui::vec2(8.0, 8.0), egui::vec2(wide, rect.height() - 16.0));
        let painter = ui.painter_at(scree);
        if wide > 0.0 {
            painter.rect_filled(scree, 2.0, p.bgv);
        }
        let ratio = c.scree.clone();
        let n = ratio.len().min(40);
        let logs: Vec<f64> = ratio[..n].iter().map(|r| r.max(1e-12).log10()).collect();
        let (lo, hi) = logs.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let inner = scree.shrink(6.0);
        for (k, &v) in logs.iter().enumerate() {
            let x = inner.left() + inner.width() * k as f32 / (n.max(2) - 1) as f32;
            let y = inner.bottom() - ((v - lo) / (hi - lo).max(1e-12)) as f32 * inner.height();
            let col = if k < f.count { p.accent } else { p.text2 };
            painter.circle_filled(Pos2::new(x, y), 2.2, col);
        }
        if wide > 0.0 {
            painter.text(scree.left_top() + egui::vec2(4.0, 2.0), egui::Align2::LEFT_TOP, "Scree (log)", egui::FontId::proportional(10.0), p.text3);
        }
        // The maps.
        let kept = c.maps.len().min(MOST_COMPS);
        if c.tex.len() < kept {
            for k in c.tex.len()..kept {
                let m = &c.maps[k];
                let (lo, hi) = m.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
                let g: Vec<u8> = m.iter().map(|&v| (((v - lo) / (hi - lo).max(1e-30)) * 255.0) as u8).collect();
                let (w, h) = (c.rect.w, c.rect.h);
                let img = egui::ColorImage::from_gray([w, h], &g);
                c.tex.push(ctx.load_texture(format!("spectrum comp {k}"), img, egui::TextureOptions::LINEAR));
            }
        }
        let strip = Rect::from_min_max(Pos2::new(if wide > 0.0 { scree.right() + 8.0 } else { rect.left() + 8.0 }, rect.top()), rect.max);
        let ratio = c.share.clone();
        let mut clicked = None;
        ui.scope_builder(egui::UiBuilder::new().max_rect(strip), |ui| {
            egui::ScrollArea::horizontal().id_salt("spectrum comps").show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (k, t) in c.tex.iter().enumerate() {
                        let size = egui::vec2(76.0, 76.0);
                        ui.vertical(|ui| {
                            let r = ui.add(egui::Image::new((t.id(), size)).sense(Sense::click()));
                            let sel = f.shown_comp == Some(k);
                            if sel || k < f.count {
                                ui.painter().rect_stroke(r.rect, 0.0, Stroke::new(if sel { 2.0 } else { 1.0 }, if sel { p.text } else { p.accent }), egui::StrokeKind::Outside);
                            }
                            if r.clicked() {
                                clicked = Some(k);
                            }
                            let share = ratio.get(k).copied().unwrap_or(0.0) * 100.0;
                            ui.label(RichText::new(format!("{}  {share:.1} %", k + 1)).size(10.5).color(p.text2));
                        });
                    }
                });
            });
        });
        if let Some(k) = clicked {
            f.shown_comp = if f.shown_comp == Some(k) { None } else { Some(k) };
        }
    }

    /// The spectrum view's menus, on the tools bar: which spectrum image, and PCA.
    pub(crate) fn spectrum_menus(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let names = self.spec.names();
        let cur = names.get(self.spec.which).cloned().unwrap_or_else(|| "Spectrum".into());
        let mut choose = None;
        let mut images = false;
        egui::ComboBox::from_id_salt("spectrum which").selected_text(cur).show_ui(ui, |ui| {
            for (k, n) in names.iter().enumerate() {
                if ui.selectable_label(k == self.spec.which, n).clicked() {
                    choose = Some(k);
                }
            }
            ui.separator();
            if ui.selectable_label(false, "Images").on_hover_text("Show the file's images instead").clicked() {
                images = true;
            }
        });
        if let Some(k) = choose.filter(|k| *k != self.spec.which) {
            self.spectrum_choose(k, &ctx);
        }
        if images {
            self.spec.off = true;
        }
        let f = &mut self.spec;
        ui.menu_button("Decompose", |ui| {
            let busy = f.pca_job.is_some();
            let rect_ok = f.pick.is_some_and(|r| r.w >= 2 && r.h >= 2);
            ui.add_enabled(rect_ok, egui::Checkbox::new(&mut f.in_rect, "In the rectangle")).on_hover_text("Only the rectangle dragged on the image");
            ui.add_enabled(f.window.is_some(), egui::Checkbox::new(&mut f.in_window, "In the energy window")).on_hover_text("Only the energies in the window");
            ui.horizontal(|ui| {
                ui.label("Components");
                ui.add(egui::DragValue::new(&mut f.count).range(1..=MOST_COMPS));
            });
            let region = f.orig.clone().map(|s| {
                let rect = f.pick.filter(|r| f.in_rect && r.w >= 2 && r.h >= 2).unwrap_or(sp::Rect::full(s.nx, s.ny));
                let channels = match f.window.filter(|_| f.in_window) {
                    Some((a, b)) => s.energy.channels_between(a, b),
                    None => 0..s.ne,
                };
                (s, PcaRegion { rect, channels })
            });
            ui.horizontal(|ui| {
                let can = !busy && region.is_some();
                let pca = ui.add_enabled(can, egui::Button::new("PCA")).on_hover_text("Components by PCA");
                let nmf = ui.add_enabled(can, egui::Button::new("NMF")).on_hover_text(format!("{} components by NMF", f.count));
                let Some((s, region)) = region.clone() else { return };
                let job = if pca.clicked() {
                    Some(Task::spawn(crate::repaint(&ctx), move |cx| with_control(cx, |ctl| run_pca(&s, &region, ctl))))
                } else if nmf.clicked() {
                    let k = f.count;
                    Some(Task::spawn(crate::repaint(&ctx), move |cx| {
                        let p = cx.progress();
                        fsb_engine::fourd::in_background_with(Some(p), || run_nmf(&s, &region, k, &cx.stop()))
                    }))
                } else {
                    None
                };
                if let Some(j) = job {
                    f.pca_job = Some(j);
                    f.comps = None;
                    f.shown_comp = None;
                    f.rebuild = None;
                }
            });
            if let Some(c) = &f.comps {
                ui.separator();
                ui.label(RichText::new(format!("{}: {} components", c.method, c.spectra.len())).size(11.5));
                if let Some((n, note)) = &c.suggested {
                    ui.label(RichText::new(format!("Suggested {n} (a guide only)")).size(11.0)).on_hover_text(note);
                }
                let whole = f.orig.as_ref().is_some_and(|s| c.rect == sp::Rect::full(s.nx, s.ny));
                let n = f.count.min(c.spectra.len());
                let mut on = f.rebuild.is_some();
                let tip = if whole { "Use the data rebuilt from these components" } else { "Only from components of the whole image" };
                if ui.add_enabled(whole, egui::Checkbox::new(&mut on, format!("Rebuild from {n}"))).on_hover_text(tip).changed() {
                    f.rebuild = on.then_some(n);
                }
                if f.rebuild.is_some() && f.rebuild != Some(n) {
                    f.rebuild = Some(n);
                }
                for n in &c.notes {
                    ui.label(RichText::new(n).size(11.0));
                }
            }
        });
    }
}

/// The cube rebuilt from the first `n` of `c` (made over the whole scan of `orig`).
fn rebuilt(orig: &EelsSignal, c: &Comps, n: usize) -> Result<EelsSignal, String> {
    if c.rect != sp::Rect::full(orig.nx, orig.ny) {
        return Err("Only components of the whole image can be rebuilt".into());
    }
    let n = n.clamp(1, c.spectra.len());
    orig.from_components(c.energy.clone(), c.spectra[..n].to_vec(), c.maps[..n].to_vec(), &format!("rebuilt from {n}")).map_err(|e| e.to_string())
}

/// A map of `rect` as an image of the whole scan, the rest at the map's lowest value.
fn whole_map(m: &[f32], rect: sp::Rect, nx: usize, ny: usize) -> Vec<f32> {
    if rect == sp::Rect::full(nx, ny) {
        return m.to_vec();
    }
    let lo = m.iter().copied().fold(f32::INFINITY, f32::min);
    let mut out = vec![if lo.is_finite() { lo } else { 0.0 }; nx * ny];
    for (r, row) in m.chunks(rect.w).enumerate().take(rect.h) {
        let at = (rect.y + r) * nx + rect.x;
        out[at..at + rect.w].copy_from_slice(row);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_numbers_are_round() {
        assert_eq!(ticks(0.0, 10.0, 5), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
        assert_eq!(ticks(-50.0, 462.0, 4), [0.0, 200.0, 400.0]);
        assert!(ticks(1.0, 1.0, 4).is_empty());
        assert_eq!(label(0.25, 0.05), "0.25");
        assert_eq!(label(-0.0, 1.0), "0");
        assert_eq!(count_label(25_000.0), "25k");
    }

    #[test]
    fn a_rectangle_map_sits_in_its_place() {
        let m = [5.0, 6.0, 7.0, 8.0];
        let r = sp::Rect { x: 1, y: 1, w: 2, h: 2 };
        assert_eq!(whole_map(&m, r, 4, 3), [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 6.0, 5.0, 5.0, 7.0, 8.0, 5.0]);
        assert_eq!(whole_map(&m, sp::Rect::full(2, 2), 2, 2), m);
    }

    #[test]
    fn a_drag_on_the_image_picks_whole_positions() {
        let r = cells(Vec2::new(5.5, 2.2), Vec2::new(1.1, 7.9), 10, 6);
        assert_eq!((r.x, r.y, r.w, r.h), (1, 2, 5, 4));
        let one = cells(Vec2::new(3.2, 3.9), Vec2::new(3.2, 3.9), 10, 6);
        assert_eq!((one.x, one.y, one.w, one.h), (3, 3, 1, 1));
    }
}
