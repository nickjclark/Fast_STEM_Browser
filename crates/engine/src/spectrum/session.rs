//! A file's spectrum images in the viewer, apart from the window: the list the file holds, the
//! one read (EDS decoded first) and the cube rebuilt from components in its place, the whole
//! image's and a rectangle's summed spectra, the energy table, the energy window's image, PCA and
//! NMF, and which results go stale when the data changes. The window calls [`Session::step`] once
//! a frame and shows the image it gives; everything here can be tested without a window.
//!
//! Every read, sum, window and decomposition runs off the window's thread ([`Task`]).

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use super::{Control, EelsSignal, EnergyAxis, EnergyIndex, LossKind, PcaRegion, Rect, Setting, SpectrumError, SpectrumFile, SpectrumSettings};
use crate::fourd::reduce::Method;
use crate::lanes::Lane;
use crate::layers::Stop;
use crate::task::{Bar, Cx, Poll, Task, Waker};

/// Working memory for one background call: half of what is free, at most 8 GB.
pub(crate) fn limit() -> usize {
    crate::memory_room(0).map_or(2 << 30, |r| (r / 2) as usize).clamp(256 << 20, 8 << 30)
}

/// Run `f` in `lane` with a control wired to the task's stop and progress.
pub(crate) fn with_control<T: Send>(lane: Lane, cx: &Cx, f: impl FnOnce(&Control) -> T + Send) -> T {
    crate::lanes::install(lane, || {
        let stop = || cx.stopped();
        let report = |what: &'static str, frac: f64| cx.report(frac as f32, what);
        let ctl = Control::new(&stop, &report);
        f(&ctl)
    })
}

/// One spectrum image the file holds: ready to read, or EDS still to be decoded.
#[derive(Clone)]
pub struct Item {
    pub name: String,
    signal: Option<Arc<EelsSignal>>,
    file: Option<Arc<SpectrumFile>>,
}

/// A curve on the spectrum pane: values on an energy axis.
#[derive(Clone)]
pub struct Curve {
    pub axis: EnergyAxis,
    pub v: Arc<Vec<f64>>,
}

/// Components found by PCA or NMF, over `rect` and on `energy`.
pub struct Comps {
    pub method: &'static str,
    pub rect: Rect,
    pub energy: EnergyAxis,
    pub spectra: Vec<Vec<f32>>,
    pub maps: Vec<Vec<f32>>,
    /// Each component's share: of the variance (PCA) or of the fitted counts (NMF).
    pub share: Vec<f64>,
    /// PCA: every component's share, for the scree plot.
    pub scree: Vec<f64>,
    /// PCA: the suggested count and how far to trust it.
    pub suggested: Option<(usize, String)>,
    pub notes: Vec<String>,
}

/// The most components kept for the strip and for rebuilding.
pub const MOST_COMPS: usize = 32;

/// The PCA of `region` of `s`, as components (Poisson weighting unless the data has negative
/// values; many channels, as EDS has, binned to at most 2048).
pub(crate) fn run_pca(s: &EelsSignal, region: &PcaRegion, ctl: &Control) -> Result<Comps, String> {
    let bin = region.channels.len().div_ceil(2048).max(1);
    let lim = limit();
    let run = |poisson: bool| {
        let settings = SpectrumSettings { poisson: Setting::Value(poisson), memory_limit: lim, ..SpectrumSettings::default() };
        super::decompose_binned(s, region, bin, &settings, ctl)
    };
    let d = match run(true) {
        Err(SpectrumError::Invalid(_)) => run(false).map(|mut d| {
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
    })
}

/// NMF with `k` components of `region` of `s` (many channels binned to at most 2048).
pub(crate) fn run_nmf(s: &EelsSignal, region: &PcaRegion, k: usize, stop: &Stop) -> Result<Comps, String> {
    let bin = region.channels.len().div_ceil(2048).max(1);
    let r = super::nmf(s, region, bin, k, limit(), stop).map_err(|e| e.to_string())?;
    let mut notes = r.notes;
    if let Some(m) = r.misfit {
        notes.push(format!("Misfit {:.2} % of the data, on the {}, {:.1} s.", m * 100.0, r.on, r.secs));
    }
    if r.bin > 1 {
        notes.push(format!("Every {} channels added into one.", r.bin));
    }
    Ok(Comps { method: "NMF", rect: r.rect, energy: r.energy, spectra: r.spectra, maps: r.maps, share: r.share, scree: Vec::new(), suggested: None, notes })
}

/// The spectrum images a file holds, for the list: EELS cubes by their energy range, EDS.
fn open_items(path: &Path) -> Result<Vec<Item>, String> {
    let mut f = super::open(path).map_err(|e| e.to_string())?;
    let signals: Vec<EelsSignal> = std::mem::take(&mut f.signals);
    let f = Arc::new(f);
    let mut out: Vec<Item> = signals.into_iter().map(|s| Item { name: item_name(&s), signal: Some(Arc::new(s)), file: None }).collect();
    if f.eds_si.is_some() {
        out.push(Item { name: "EDS".into(), signal: None, file: Some(f) });
    }
    if out.is_empty() {
        return Err("No spectrum image".into());
    }
    Ok(out)
}

/// What kind of spectrum image it is, as the list names it.
pub(crate) fn kind_label(kind: LossKind) -> &'static str {
    match kind {
        LossKind::LowLoss => "EELS low-loss",
        LossKind::CoreLoss => "EELS core-loss",
        LossKind::Eds => "EDS",
    }
}

/// A spectrum image's name in the list: EELS by its energy range.
pub(crate) fn item_name(s: &EelsSignal) -> String {
    match s.kind {
        LossKind::Eds => "EDS".to_string(),
        k => format!("{} ({:.0}–{:.0} {})", kind_label(k), s.energy.offset, s.energy.end(), s.energy.unit),
    }
}

/// What changed in a [`Session::step`], for the window to act on.
#[derive(Default)]
pub struct Step {
    /// A spectrum image is newly in use (the file opened, EDS decoded): shown afresh.
    pub fresh: bool,
    /// The image to show now, one value per scan position: an energy window's, or a component's
    /// map. The last one stays until then.
    pub show: Option<Vec<f32>>,
    /// Something is still being made: look again after this long.
    pub repaint: Option<Duration>,
}

impl Step {
    fn again_in(&mut self, d: Duration) {
        self.repaint = Some(self.repaint.map_or(d, |r| r.min(d)));
    }
}

#[derive(Default)]
pub struct Session {
    wake: Waker,
    open_job: Option<Task<Result<Vec<Item>, String>>>,
    items: Vec<Item>,
    /// The spectrum image of the file's list in use.
    pub which: usize,
    load_job: Option<Task<Result<EelsSignal, String>>>,
    /// The last thing that went wrong, until it is cleared.
    pub error: Option<String>,
    /// The spectrum image as read, and the one the view reads (it, or the cube rebuilt from
    /// components).
    pub orig: Option<Arc<EelsSignal>>,
    pub sig: Option<Arc<EelsSignal>>,
    index: Option<Arc<EnergyIndex>>,
    index_job: Option<Task<Result<EnergyIndex, String>>>,
    total: Option<Curve>,
    total_job: Option<Task<Result<Vec<f64>, String>>>,
    /// The energy window, in the axis' unit; `None` for every channel (the sum image). Set with
    /// [`Session::set_window`].
    window: Option<(f64, f64)>,
    /// The window image shown: its channels, and whether exactly those.
    shown_win: Option<(Range<usize>, bool)>,
    img_job: Option<(Range<usize>, Task<Result<(Vec<f64>, bool), String>>)>,
    /// Scan positions picked on the image; `None` for the whole image.
    pub pick: Option<Rect>,
    pick_sum: Option<(Rect, Curve)>,
    pick_job: Option<(Rect, Task<Result<Vec<f64>, String>>)>,
    /// The position under the pointer, and its spectrum.
    pub hover: Option<[usize; 2]>,
    hover_curve: Option<([usize; 2], Curve)>,
    /// PCA or NMF: running, done, and the component shown as the image.
    comp_job: Option<Task<Result<Comps, String>>>,
    pub comps: Option<Arc<Comps>>,
    /// PCA and NMF on the rectangle picked only, and on the energy window only.
    pub in_rect: bool,
    pub in_window: bool,
    pub shown_comp: Option<usize>,
    comp_shown: Option<usize>,
    /// Components asked for (NMF, and rebuilding).
    pub count: usize,
    /// Rebuild from this many components; and the count the rebuilt cube was made with.
    pub rebuild: Option<usize>,
    rebuilt_for: Option<usize>,
}

impl Session {
    /// Start reading the list of spectrum images in the file at `path`, in the background; the
    /// first is then read. `wake` is called as background work ends.
    pub fn open(path: &Path, wake: impl Fn() + Send + Sync + 'static) -> Session {
        let wake = Waker::new(wake);
        let path = path.to_path_buf();
        let open_job = Some(Task::spawn(wake.get(), move |_| open_items(&path)));
        Session { wake, open_job, ..Session::default() }
    }

    /// The names of the file's spectrum images.
    pub fn names(&self) -> Vec<String> {
        self.items.iter().map(|i| i.name.clone()).collect()
    }

    /// PCA or NMF is running.
    pub fn decomposing(&self) -> bool {
        self.comp_job.is_some()
    }

    /// The energy window, `None` for every channel.
    pub fn window(&self) -> Option<(f64, f64)> {
        self.window
    }

    /// Set the energy window (`None`: every channel): the image follows it, in place of a
    /// component's map.
    pub fn set_window(&mut self, w: Option<(f64, f64)>) {
        self.window = w;
        self.shown_comp = None;
        self.comp_shown = None;
    }

    /// Nothing is being read or made.
    pub fn settled(&self) -> bool {
        self.open_job.is_none() && self.load_job.is_none() && self.total_job.is_none() && self.img_job.is_none() && self.index_job.is_none() && self.comp_job.is_none() && self.pick_job.is_none()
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

    /// The background work going on, for the list under the panes: what, how far, and its Stop.
    pub fn bars(&self) -> Vec<Bar> {
        fn of<T>(what: &str, t: &Option<Task<T>>) -> Option<Bar> {
            t.as_ref().map(|t| {
                let (frac, said) = t.progress();
                Bar { frac, what: if said.is_empty() { what.to_string() } else { format!("{what}: {said}") }, stop: Some(t.flag()) }
            })
        }
        [of("Opening", &self.open_job), of("Decoding EDS", &self.load_job), of("Energy table", &self.index_job), of("Decomposing", &self.comp_job)].into_iter().flatten().collect()
    }

    /// Use spectrum image `i` of the file's list: true when it is in use now, false when it is
    /// being decoded first (`Step::fresh` says when it is).
    pub fn choose(&mut self, i: usize) -> bool {
        let Some(item) = self.items.get(i).cloned() else { return false };
        self.which = i;
        self.load_job = None;
        self.error = None;
        if let Some(s) = item.signal {
            self.use_signal(s);
            return true;
        }
        if let Some(file) = item.file {
            self.load_job = Some(Task::spawn(self.wake.get(), move |cx| with_control(Lane::Picture, cx, |ctl| file.read_eds(limit(), ctl).map_err(|e| e.to_string()))));
        }
        false
    }

    /// Read spectrum image `s` from now on, starting afresh.
    fn use_signal(&mut self, s: Arc<EelsSignal>) {
        if self.count == 0 {
            self.count = 4;
        }
        self.orig = Some(s.clone());
        self.sig = Some(s);
        self.data_changed();
        self.window = None;
        self.pick = None;
        self.comps = None;
        self.comp_job = None;
        self.shown_comp = None;
        self.comp_shown = None;
        self.rebuild = None;
        self.rebuilt_for = None;
    }

    /// Once a frame: take in the file's list and what was made in the background, keep the data
    /// rebuilt from components as set, and keep the image in step with the energy window.
    /// `dragging`: the window is being dragged, so a quick image from the energy table will do.
    pub fn step(&mut self, dragging: bool) -> Step {
        let mut out = Step::default();
        // The file opened: its list, and the first spectrum image read.
        if let Some(t) = &mut self.open_job {
            match t.poll() {
                Poll::Done(Ok(items)) => {
                    self.open_job = None;
                    self.items = items;
                    self.which = 0;
                    out.fresh = self.choose(0);
                }
                Poll::Done(Err(e)) => {
                    self.open_job = None;
                    self.error = Some(e);
                }
                Poll::Running => {}
                Poll::Lost => self.open_job = None,
            }
            return out;
        }
        if let Some(t) = &mut self.load_job {
            match t.poll() {
                Poll::Done(Ok(s)) => {
                    self.load_job = None;
                    let s = Arc::new(s);
                    if let Some(i) = self.items.get_mut(self.which) {
                        i.signal = Some(s.clone());
                    }
                    self.use_signal(s);
                    out.fresh = true;
                }
                Poll::Done(Err(e)) => {
                    self.load_job = None;
                    self.error = Some(e);
                }
                Poll::Running => {}
                Poll::Lost => self.load_job = None,
            }
            return out;
        }
        let Some(sig) = self.sig.clone() else { return out };
        // PCA or NMF finished.
        if let Some(t) = &mut self.comp_job {
            match t.poll() {
                Poll::Done(Ok(c)) => {
                    self.comp_job = None;
                    if let Some((n, _)) = c.suggested {
                        self.count = n;
                    }
                    self.count = self.count.clamp(1, c.spectra.len().max(1));
                    self.comps = Some(Arc::new(c));
                    self.shown_comp = None;
                    self.rebuild = None;
                }
                Poll::Done(Err(e)) => {
                    self.comp_job = None;
                    self.error = Some(e);
                }
                Poll::Running => {}
                Poll::Lost => self.comp_job = None,
            }
        }
        // Rebuilt from components, or back to the data as read (also when the components it was
        // rebuilt from are gone: a new PCA or NMF is running).
        let want_rebuilt = self.rebuild.filter(|_| self.comps.is_some());
        if want_rebuilt != self.rebuilt_for {
            let Some(orig) = self.orig.clone() else { return out };
            let next = match (want_rebuilt, &self.comps) {
                (Some(n), Some(c)) => match rebuilt(&orig, c, n) {
                    Ok(r) => Arc::new(r),
                    Err(e) => {
                        self.error = Some(e);
                        self.rebuild = None;
                        orig
                    }
                },
                _ => orig,
            };
            self.rebuilt_for = self.rebuild.filter(|_| self.comps.is_some());
            self.sig = Some(next);
            self.data_changed();
            return out;
        }
        // The whole image's spectrum, and the energy table when windows aren't quick without.
        if self.total.is_none() && self.total_job.is_none() {
            let s2 = sig.clone();
            self.total_job = Some(Task::spawn(self.wake.get(), move |cx| with_control(Lane::Picture, cx, |ctl| s2.sum_spectrum(Rect::full(s2.nx, s2.ny), limit(), ctl).map_err(|e| e.to_string()))));
        }
        if let Some(t) = &mut self.total_job {
            if let Poll::Done(r) = t.poll() {
                self.total_job = None;
                match r {
                    Ok(v) => self.total = Some(Curve { axis: sig.energy.clone(), v: Arc::new(v) }),
                    Err(e) => self.error = Some(e),
                }
            }
        }
        if self.index.is_none() && self.index_job.is_none() && !sig.quick_windows() {
            let s2 = sig.clone();
            // The table in at most a quarter of the free memory.
            let lim = limit() / 2;
            self.index_job = Some(Task::spawn(self.wake.get(), move |cx| with_control(Lane::Picture, cx, |ctl| EnergyIndex::build(&s2, lim, ctl).map_err(|e| e.to_string()))));
        }
        if let Some(t) = &mut self.index_job {
            match t.poll() {
                Poll::Done(Ok(ix)) => {
                    self.index_job = None;
                    self.index = Some(Arc::new(ix));
                }
                Poll::Done(Err(e)) => {
                    // Windows are read from the file instead: slower, but they work.
                    self.index_job = None;
                    if !e.contains("Stopped") {
                        self.error = Some(format!("Energy table: {e}"));
                    }
                    self.index = None;
                }
                Poll::Running | Poll::Lost => {}
            }
        }
        // The summed spectrum of the positions picked.
        if let Some(r) = self.pick.filter(|r| r.pixels() > 1) {
            if self.pick_sum.as_ref().is_none_or(|(pr, _)| *pr != r) {
                if let Some((jr, t)) = &mut self.pick_job {
                    match t.poll() {
                        Poll::Done(Ok(v)) => {
                            let jr = *jr;
                            self.pick_job = None;
                            self.pick_sum = Some((jr, Curve { axis: sig.energy.clone(), v: Arc::new(v) }));
                        }
                        Poll::Done(Err(_)) | Poll::Lost => self.pick_job = None,
                        Poll::Running => out.again_in(Duration::from_millis(16)),
                    }
                }
                if self.pick_job.is_none() && self.pick_sum.as_ref().is_none_or(|(pr, _)| *pr != r) {
                    let s2 = sig.clone();
                    self.pick_job = Some((r, Task::spawn(self.wake.get(), move |cx| with_control(Lane::Picture, cx, |ctl| s2.sum_spectrum(r, limit(), ctl).map_err(|e| e.to_string())))));
                }
            }
        }
        // A component's map as the image.
        if let (Some(k), Some(c)) = (self.shown_comp, self.comps.clone()) {
            if self.comp_shown != Some(k) {
                if let (Some(m), Some(s)) = (c.maps.get(k), self.orig.as_ref()) {
                    out.show = Some(whole_map(m, c.rect, s.nx, s.ny));
                    self.comp_shown = Some(k);
                    self.shown_win = None;
                }
            }
            return out;
        }
        self.comp_shown = None;
        // The image follows the energy window. Made off the window's thread; the image shown
        // stays until the new one is ready, and changes meanwhile wait for it.
        let Some(ch) = self.channels() else { return out };
        if let Some((jc, t)) = &mut self.img_job {
            match t.poll() {
                Poll::Done(Ok((img, exact))) => {
                    let jc = jc.clone();
                    self.img_job = None;
                    if img.len() == sig.nx * sig.ny {
                        self.shown_win = Some((jc, exact));
                        out.show = Some(img.iter().map(|&v| v as f32).collect());
                    }
                }
                Poll::Done(Err(e)) => {
                    self.img_job = None;
                    self.shown_win = Some((ch.clone(), true));
                    self.error = Some(e);
                }
                Poll::Running => {
                    out.again_in(Duration::from_millis(16));
                    return out;
                }
                Poll::Lost => self.img_job = None,
            }
        }
        let done = self.shown_win.as_ref().is_some_and(|(c, exact)| *c == ch && (*exact || dragging));
        if done || self.img_job.is_some() {
            return out;
        }
        let (s2, ix, c2) = (sig.clone(), self.index.clone(), ch.clone());
        let quick = dragging && ix.is_some();
        let task = Task::spawn(self.wake.get(), move |cx| {
            with_control(Lane::Picture, cx, |ctl| {
                let full = Rect::full(s2.nx, s2.ny);
                match ix {
                    Some(ix) if quick || ix.step() == 1 => ix.window(c2).map(|(img, info)| (img, info.exact)),
                    Some(ix) => ix.exact_window(&s2, c2, limit(), ctl).map(|img| (img, true)),
                    None => s2.window_image(full, c2, limit(), ctl).map(|img| (img, true)),
                }
                .map_err(|e| e.to_string())
            })
        });
        self.img_job = Some((ch, task));
        out
    }

    /// What the image shows, for its label and for saving.
    pub fn image_name(&self) -> Option<String> {
        let s = self.sig.as_ref()?;
        let from = self.rebuilt_for.map_or(String::new(), |n| format!("  ·  rebuilt from {n}"));
        if let (Some(k), Some(c)) = (self.comp_shown, &self.comps) {
            return Some(format!("{} {}", c.method, k + 1));
        }
        let e = &s.energy;
        let name = match &self.shown_win {
            Some((c, exact)) if *c != (0..s.ne) => {
                let (a, b) = (e.energy(c.start), e.energy(c.end));
                let d = if e.dispersion < 0.1 { 2 } else if e.dispersion < 1.0 { 1 } else { 0 };
                format!("{}{a:.d$}–{b:.d$} {}", if *exact { "" } else { "≈ " }, e.unit)
            }
            _ => "Sum".into(),
        };
        Some(format!("{name}{from}"))
    }

    /// The curve the spectrum pane shows, and what it is: the pointer's position, the component
    /// shown, the position or rectangle picked, or the whole image's.
    pub fn curve(&mut self) -> Option<(Curve, String)> {
        let s = self.sig.clone()?;
        // The pointer's position, read where it is (a fraction of a millisecond).
        if let Some(h) = self.hover {
            if self.hover_curve.as_ref().is_none_or(|(p, _)| *p != h) {
                if let Ok(v) = s.spectrum(h[0], h[1]) {
                    self.hover_curve = Some((h, Curve { axis: s.energy.clone(), v: Arc::new(v) }));
                }
            }
            if let Some((_, c)) = &self.hover_curve {
                return Some((c.clone(), format!("Pixel ({}, {})", h[0], h[1])));
            }
        }
        if let (Some(k), Some(c)) = (self.shown_comp, &self.comps) {
            if let Some(v) = c.spectra.get(k) {
                return Some((Curve { axis: c.energy.clone(), v: Arc::new(v.iter().map(|&x| x as f64).collect()) }, format!("{} {}", c.method, k + 1)));
            }
        }
        match self.pick {
            Some(r) if r.pixels() == 1 => {
                if self.hover_curve.as_ref().is_none_or(|(p, _)| *p != [r.x, r.y]) {
                    if let Ok(v) = s.spectrum(r.x, r.y) {
                        self.hover_curve = Some(([r.x, r.y], Curve { axis: s.energy.clone(), v: Arc::new(v) }));
                    }
                }
                self.hover_curve.as_ref().map(|(_, c)| (c.clone(), format!("Pixel ({}, {})", r.x, r.y)))
            }
            Some(r) => {
                let name = format!("Sum of {} × {} at ({}, {})", r.w, r.h, r.x, r.y);
                self.pick_sum.as_ref().filter(|(pr, _)| *pr == r).map(|(_, c)| (c.clone(), name.clone())).or_else(|| self.pick_sum.as_ref().map(|(_, c)| (c.clone(), name)))
            }
            None => self.total.clone().map(|c| (c, "Sum".into())),
        }
    }

    /// What PCA or NMF would run on now: the spectrum image as read, over the rectangle picked
    /// or the whole scan, and the energy window's channels or all of them.
    pub fn region(&self) -> Option<(Arc<EelsSignal>, PcaRegion)> {
        let s = self.orig.clone()?;
        let rect = self.pick.filter(|r| self.in_rect && r.w >= 2 && r.h >= 2).unwrap_or(Rect::full(s.nx, s.ny));
        let channels = match self.window.filter(|_| self.in_window) {
            Some((a, b)) => s.energy.channels_between(a, b),
            None => 0..s.ne,
        };
        Some((s, PcaRegion { rect, channels }))
    }

    /// Start PCA, or NMF with `count` components, on [`Session::region`], in place of the
    /// components there were.
    pub fn decompose(&mut self, method: Method) {
        let Some((s, region)) = self.region() else { return };
        let task = match method {
            Method::Pca => Task::spawn(self.wake.get(), move |cx| with_control(Lane::Heavy, cx, |ctl| run_pca(&s, &region, ctl))),
            Method::Nmf => {
                let k = self.count;
                Task::spawn(self.wake.get(), move |cx| {
                    let p = cx.progress();
                    crate::fourd::in_background_with(Some(p), || run_nmf(&s, &region, k, &cx.stop()))
                })
            }
        };
        self.comp_job = Some(task);
        self.comps = None;
        self.shown_comp = None;
        self.rebuild = None;
    }

    /// The components are of the whole scan, so the data can be rebuilt from them.
    pub fn can_rebuild(&self) -> bool {
        self.comps.as_ref().zip(self.orig.as_ref()).is_some_and(|(c, s)| c.rect == Rect::full(s.nx, s.ny))
    }
}

/// The cube rebuilt from the first `n` of `c` (made over the whole scan of `orig`).
pub(crate) fn rebuilt(orig: &EelsSignal, c: &Comps, n: usize) -> Result<EelsSignal, String> {
    if c.rect != Rect::full(orig.nx, orig.ny) {
        return Err("Only components of the whole image can be rebuilt".into());
    }
    let n = n.clamp(1, c.spectra.len());
    orig.from_components(c.energy.clone(), c.spectra[..n].to_vec(), c.maps[..n].to_vec(), &format!("rebuilt from {n}")).map_err(|e| e.to_string())
}

/// A map of `rect` as an image of the whole scan, the rest at the map's lowest value.
pub(crate) fn whole_map(m: &[f32], rect: Rect, nx: usize, ny: usize) -> Vec<f32> {
    if rect == Rect::full(nx, ny) {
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
    use crate::spectrum::store::{Backing, Store};
    use crate::spectrum::{Acquisition, Spatial, SpatialSource};
    use std::time::Instant;

    #[test]
    fn a_rectangle_map_sits_in_its_place() {
        let m = [5.0, 6.0, 7.0, 8.0];
        let r = Rect { x: 1, y: 1, w: 2, h: 2 };
        assert_eq!(whole_map(&m, r, 4, 3), [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 6.0, 5.0, 5.0, 7.0, 8.0, 5.0]);
        assert_eq!(whole_map(&m, Rect::full(2, 2), 2, 2), m);
    }

    /// An 8 x 6 scan of 40-channel spectra in memory, as a DM file is held: two peaks, whose
    /// heights change across the scan, on a flat background.
    fn signal(kind: LossKind) -> EelsSignal {
        let (nx, ny, ne) = (8, 6, 40);
        let mut data = Vec::with_capacity(nx * ny * ne * 4);
        for y in 0..ny {
            for x in 0..nx {
                for e in 0..ne {
                    let peak = |c: f64, w: f64| (-((e as f64 - c) / w).powi(2)).exp();
                    let v = 10.0 + (5.0 + x as f64) * 20.0 * peak(10.0, 2.0) + (3.0 + y as f64) * 30.0 * peak(28.0, 3.0);
                    data.extend((v as f32).to_le_bytes());
                }
            }
        }
        let energy = EnergyAxis { offset: 100.0, dispersion: 0.5, unit: "eV".into(), channels: ne, calibrated: true };
        EelsSignal {
            id: "test".into(),
            title: "test".into(),
            kind,
            nx,
            ny,
            ne,
            px: crate::reader::Px::F32,
            energy,
            spatial: Spatial { dx: 1.0, dy: 1.0, unit: "px".into(), source: SpatialSource::None, field_over_size: None },
            acquisition: Acquisition::default(),
            missing_rows: 0,
            notes: Vec::new(),
            metadata: Arc::new(serde_json::Value::Null),
            store: Store { px: crate::reader::Px::F32, nx, ne, data: Backing::Dense(data) },
        }
    }

    /// A session already given its list: one spectrum image, ready to read.
    fn session(kind: LossKind) -> Session {
        let s = Arc::new(signal(kind));
        let mut ses = Session { items: vec![Item { name: item_name(&s), signal: Some(s), file: None }], ..Session::default() };
        assert!(ses.choose(0));
        ses
    }

    /// Step until `done` says so, for at most 20 s; the last image the steps gave.
    fn step_until(s: &mut Session, dragging: bool, done: impl Fn(&Session) -> bool) -> Option<Vec<f32>> {
        let t = Instant::now();
        let mut shown = None;
        while !done(s) {
            assert!(t.elapsed() < Duration::from_secs(20), "it never happened ({:?})", s.error);
            let st = s.step(dragging);
            shown = st.show.or(shown);
            std::thread::sleep(Duration::from_millis(2));
        }
        shown
    }

    /// Each scan position's sum over `channels` of the test signal.
    fn window_sums(channels: Range<usize>) -> Vec<f32> {
        let s = signal(LossKind::CoreLoss);
        let mut out = Vec::new();
        for y in 0..s.ny {
            for x in 0..s.nx {
                let v = s.spectrum(x, y).unwrap();
                out.push(v[channels.clone()].iter().sum::<f64>() as f32);
            }
        }
        out
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-3 * y.abs().max(1.0))
    }

    #[test]
    fn a_file_that_cannot_be_opened_says_why() {
        let mut s = Session::open(Path::new("no such file.emd"), || {});
        step_until(&mut s, false, |s| s.open_job.is_none());
        assert!(s.error.is_some() && s.sig.is_none() && s.names().is_empty());
        assert!(s.settled());
    }

    #[test]
    fn the_image_follows_the_energy_window() {
        let mut s = session(LossKind::CoreLoss);
        assert_eq!((s.count, s.names()), (4, vec!["EELS core-loss (100–120 eV)".to_string()]));
        // The sum image, the whole image's spectrum and (data held whole) the energy table.
        let img = step_until(&mut s, false, |s| s.settled() && s.total.is_some() && s.index.is_some()).unwrap();
        assert!(close(&img, &window_sums(0..40)));
        assert_eq!(s.image_name().as_deref(), Some("Sum"));
        let (c, name) = s.curve().unwrap();
        assert_eq!((c.v.len(), name.as_str()), (40, "Sum"));
        // A window: the image of its channels, named by its energies.
        s.set_window(Some((104.0, 107.0)));
        let ch = s.channels().unwrap();
        assert_eq!(ch, 8..15);
        let img = step_until(&mut s, false, |s| s.settled() && s.shown_win.as_ref().is_some_and(|(c, _)| *c == (8..15))).unwrap();
        assert!(close(&img, &window_sums(8..15)));
        assert_eq!(s.image_name().as_deref(), Some("104.0–107.5 eV"));
        // Back to the sum.
        s.set_window(None);
        let img = step_until(&mut s, false, |s| s.settled() && s.shown_win.as_ref().is_some_and(|(c, _)| *c == (0..40))).unwrap();
        assert!(close(&img, &window_sums(0..40)));
        assert!(s.bars().is_empty());
    }

    #[test]
    fn picks_give_their_spectra() {
        let mut s = session(LossKind::CoreLoss);
        step_until(&mut s, false, |s| s.settled());
        let one = s.sig.as_ref().unwrap().spectrum(2, 3).unwrap();
        s.pick = Some(Rect { x: 2, y: 3, w: 1, h: 1 });
        let (c, name) = s.curve().unwrap();
        assert_eq!((c.v.as_slice(), name.as_str()), (one.as_slice(), "Pixel (2, 3)"));
        // A rectangle: summed in the background.
        let r = Rect { x: 1, y: 1, w: 3, h: 2 };
        s.pick = Some(r);
        step_until(&mut s, false, |s| s.pick_sum.as_ref().is_some_and(|(p, _)| *p == r));
        let (c, name) = s.curve().unwrap();
        assert_eq!(name, "Sum of 3 × 2 at (1, 1)");
        let sig = s.sig.clone().unwrap();
        let want: f64 = (1..3).flat_map(|y| (1..4).map(move |x| (x, y))).map(|(x, y)| sig.spectrum(x, y).unwrap()[10]).sum();
        assert!((c.v[10] - want).abs() < 1e-6 * want);
        // The pointer's position comes first.
        s.hover = Some([7, 5]);
        assert_eq!(s.curve().unwrap().1, "Pixel (7, 5)");
    }

    #[test]
    fn pca_maps_show_and_the_data_rebuilds_from_n_and_back() {
        let mut s = session(LossKind::CoreLoss);
        step_until(&mut s, false, |s| s.settled());
        let orig = s.orig.clone().unwrap();
        s.decompose(Method::Pca);
        assert!(s.decomposing() && s.comps.is_none());
        assert_eq!(s.bars().len(), 1);
        step_until(&mut s, false, |s| !s.decomposing());
        let c = s.comps.clone().unwrap_or_else(|| panic!("{:?}", s.error));
        assert_eq!(c.method, "PCA");
        assert!(c.spectra.len() >= 2 && c.maps[0].len() == 48 && !c.scree.is_empty());
        assert!(s.can_rebuild());
        assert!(s.count >= 1 && s.count <= c.spectra.len());
        // A component's map as the image, and its spectrum on the left.
        s.shown_comp = Some(1);
        let img = step_until(&mut s, false, |s| s.comp_shown == Some(1)).unwrap();
        assert_eq!(img, c.maps[1]);
        assert_eq!(s.image_name().as_deref(), Some("PCA 2"));
        assert_eq!(s.curve().unwrap().1, "PCA 2");
        // Dragging a window takes the image back from the map.
        s.set_window(Some((101.0, 103.0)));
        assert!(s.shown_comp.is_none());
        step_until(&mut s, false, |s| s.settled() && s.shown_win.is_some());
        // Rebuilt from 3: the view reads a cube made of them, and everything made from the
        // cube before is made again.
        s.rebuild = Some(3);
        s.step(false);
        let r = s.sig.clone().unwrap();
        assert!(!Arc::ptr_eq(&r, &orig) && r.quick_windows());
        assert!(s.total.is_none() && s.shown_win.is_none());
        assert!(s.image_name().unwrap().ends_with("rebuilt from 3"));
        // Three components hold all of this data (two peaks and the background).
        let a = orig.spectrum(4, 2).unwrap();
        let b = r.spectrum(4, 2).unwrap();
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 0.02 * x.abs().max(1.0)));
        step_until(&mut s, false, |s| s.settled() && s.total.is_some());
        // Back to the data as read.
        s.rebuild = None;
        s.step(false);
        assert!(Arc::ptr_eq(s.sig.as_ref().unwrap(), &orig) && s.total.is_none());
        // Rebuilt again, then a new PCA: its components are gone, so the data goes back to as
        // read at once rather than waiting for the new ones.
        s.rebuild = Some(1);
        s.step(false);
        assert!(!Arc::ptr_eq(s.sig.as_ref().unwrap(), &orig));
        s.decompose(Method::Pca);
        s.step(false);
        assert!(Arc::ptr_eq(s.sig.as_ref().unwrap(), &orig) && s.image_name().is_some_and(|n| !n.contains("rebuilt")));
        step_until(&mut s, false, |s| !s.decomposing());
    }

    #[test]
    fn components_of_a_rectangle_cannot_rebuild_the_data() {
        let mut s = session(LossKind::CoreLoss);
        step_until(&mut s, false, |s| s.settled());
        s.pick = Some(Rect { x: 1, y: 1, w: 4, h: 3 });
        s.in_rect = true;
        s.set_window(Some((101.0, 112.0)));
        s.in_window = true;
        let (_, region) = s.region().unwrap();
        assert_eq!((region.rect, region.channels.clone()), (Rect { x: 1, y: 1, w: 4, h: 3 }, 2..25));
        s.decompose(Method::Pca);
        step_until(&mut s, false, |s| !s.decomposing());
        let c = s.comps.clone().unwrap_or_else(|| panic!("{:?}", s.error));
        assert_eq!((c.rect.w, c.rect.h, c.energy.channels), (4, 3, 23));
        assert!(!s.can_rebuild());
        // Its map sits in its place in an image of the whole scan.
        s.shown_comp = Some(0);
        let img = step_until(&mut s, false, |s| s.comp_shown == Some(0)).unwrap();
        assert_eq!(img.len(), 48);
        assert_eq!(img[8 + 1], c.maps[0][0]);
        // Asked anyway, it says why and goes back.
        s.rebuild = Some(1);
        s.step(false);
        assert!(s.error.as_deref().is_some_and(|e| e.contains("whole image")) && s.rebuild.is_none());
    }

    #[test]
    fn nmf_finds_count_components() {
        let mut s = session(LossKind::CoreLoss);
        step_until(&mut s, false, |s| s.settled());
        s.count = 2;
        s.decompose(Method::Nmf);
        step_until(&mut s, false, |s| !s.decomposing());
        let c = s.comps.clone().unwrap_or_else(|| panic!("{:?}", s.error));
        assert_eq!((c.method, c.spectra.len(), c.maps.len()), ("NMF", 2, 2));
        assert!(c.scree.is_empty() && c.suggested.is_none());
        assert_eq!(s.count, 2);
    }

    #[test]
    fn choosing_another_spectrum_image_starts_afresh() {
        let mut s = session(LossKind::CoreLoss);
        step_until(&mut s, false, |s| s.settled());
        s.set_window(Some((104.0, 107.0)));
        s.pick = Some(Rect { x: 0, y: 0, w: 2, h: 2 });
        s.decompose(Method::Pca);
        let flag = s.comp_job.as_ref().unwrap().flag();
        let eds = Arc::new(signal(LossKind::Eds));
        s.items.push(Item { name: item_name(&eds), signal: Some(eds.clone()), file: None });
        assert!(s.choose(1));
        assert!(Arc::ptr_eq(s.sig.as_ref().unwrap(), &eds) && s.which == 1);
        assert!(s.window().is_none() && s.pick.is_none() && s.comps.is_none() && !s.decomposing());
        // The PCA on the last one was stopped and never arrives.
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(s.names(), ["EELS core-loss (100–120 eV)", "EDS"]);
    }
}
