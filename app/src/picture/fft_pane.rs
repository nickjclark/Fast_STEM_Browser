//! The FFT pane: follows what the image shows, on its own thread, with its own pan, zoom and
//! contrast. It is for looking only and changes no filter.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use fsb_engine::filters::fft_view::{Area, FftImage, FftWorker, Job, Levels, Padding, Pixels, Request, Window, Work, open_span};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Stroke, StrokeKind};

use crate::picture::compare::{Part, Which};
use crate::picture::display::Active;
use crate::tools::overlays::shapes::ShapeKind;
use crate::out::pane_export::Wanted;
use fsb_engine::loader::Loaded;

use crate::graph::LayerPanel;
use crate::picture::display::Display;
use crate::picture::panel::Picture;
use crate::style::Pal;
use crate::tools::region::Region;
use crate::picture::pane;

/// After the file or frame changes, wait this long before working out its FFT, so that a key
/// held down never queues work.
const QUIET: Duration = Duration::from_millis(70);
/// FFTs kept for going back to.
const KEEP: usize = 6;
/// An FFT still on its way for this long gets a note in its caption, so that a quick one doesn't
/// make the caption flicker.
const OUT_OF_DATE_AFTER: Duration = Duration::from_millis(300);

/// Where the FFT view is, in reciprocal space. It doesn't depend on the image or the pane, so the
/// scale holds when flicking between magnifications and when the pane changes size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FftView {
    /// From the centre of the pane to its nearer edge, in 1/nm (or 1/px if uncalibrated).
    pub span: f64,
    pub centre: [f64; 2],
}

impl FftView {
    /// Reciprocal units per screen point in a pane.
    pub fn per_point(&self, r: Rect) -> f64 {
        self.span / (r.width().min(r.height()) as f64 / 2.0).max(1.0)
    }
    pub fn to_screen(&self, r: Rect, g: [f64; 2]) -> Pos2 {
        let k = self.per_point(r);
        Pos2::new(r.center().x + ((g[0] - self.centre[0]) / k) as f32, r.center().y + ((g[1] - self.centre[1]) / k) as f32)
    }
    pub fn to_g(&self, r: Rect, q: Pos2) -> [f64; 2] {
        let k = self.per_point(r);
        [self.centre[0] + (q.x - r.center().x) as f64 * k, self.centre[1] + (q.y - r.center().y) as f64 * k]
    }
}

/// An FFT pane's picture, and the strip under it for its profiles: in the main area, when it is
/// tall enough for both.
pub(crate) fn picture_and_strip(rect: Rect, in_main: bool) -> (Rect, Option<Rect>) {
    if in_main && rect.height() > 3.0 * crate::picture::polar_view::UNDER_H {
        let cut = rect.bottom() - crate::picture::polar_view::UNDER_H;
        (Rect::from_min_max(rect.min, egui::pos2(rect.right(), cut)), Some(Rect::from_min_max(egui::pos2(rect.left(), cut), rect.max)))
    } else {
        (rect, None)
    }
}

/// Reciprocal units (1/nm, or 1/px) per cycle per image pixel.
pub fn unit_of(im: &FftImage) -> f64 {
    im.nm_per_px.map_or(1.0, |nm| 1.0 / nm)
}

/// What the status line says about the point under the pointer on an FFT.
#[derive(Clone, Copy, Debug)]
pub struct FftHover {
    /// Spatial frequency in 1/nm, or 1/px if uncalibrated.
    pub g: [f64; 2],
    pub calibrated: bool,
}

/// The FFT of one version of the image.
#[derive(Default, Clone)]
struct Track {
    /// What is on screen. The previous FFT stays until the next is ready.
    shown: Option<Arc<FftImage>>,
    /// The file and frame `shown` is of.
    shown_place: u64,
    /// What should be on screen.
    target: Option<u64>,
    /// The newest finished FFT of this file and frame. While something is dragged it stands in
    /// for the one wanted, which is always a step ahead.
    latest: Option<Arc<FftImage>>,
}

pub struct FftPane {
    pub(crate) worker: FftWorker,
    pub window: Window,
    pub padding: Padding,
    cache: Vec<(u64, Arc<FftImage>)>,
    /// Final, Before, After and Residual.
    tracks: [Track; Which::COUNT],
    /// The jobs last sent.
    sent: Vec<u64>,
    /// Which file and frame, and which version, each job sent was for.
    job_places: Vec<(u64, u64, usize)>,
    /// Identifies the file and frame, and when it last changed. 0 while no image is on screen.
    place: u64,
    changed: Instant,
    /// Playing, or an arrow key is held: the FFT isn't being updated.
    moving: bool,
    /// The FFTs asked for last, `None` with no image to ask for: one drawn that isn't among them
    /// asks for another frame.
    pub(crate) asked: Option<Vec<Which>>,
    /// The Before FFT of the current image, which a residual's spots and After's contrast use.
    before_key: Option<u64>,
    /// One view for calibrated images, one for the rest.
    views: [Option<FftView>; 2],
    pub hover: Option<FftHover>,
    /// The log-polar display.
    pub polar: crate::picture::polar_view::PolarState,
    /// Log-polar pictures already sent to the GPU.
    polar_sent: Vec<u64>,
    /// A zoom asked for from the tools bar or the Image menu, for the FFT in the main area.
    pub zoom_to: Option<FftZoom>,
}

/// The FFT's zoom buttons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftZoom {
    /// The whole FFT, out to the Nyquist frequency on the pane's shorter side.
    Fit,
    /// One FFT sample to a pixel of the screen.
    Actual,
    /// The view it opens on.
    Open,
}

impl FftZoom {
    /// The view for this zoom, in a pane `rect` on a screen of `ppp` pixels per point. Centred,
    /// except 1:1, which keeps the centre.
    pub fn view(self, im: &FftImage, now: FftView, rect: Rect, ppp: f32) -> FftView {
        let half = (rect.width().min(rect.height()) as f64 / 2.0).max(1.0);
        match self {
            FftZoom::Fit => FftView { span: im.nyquist() * unit_of(im), centre: [0.0, 0.0] },
            FftZoom::Actual => FftView { span: im.df * unit_of(im) * ppp as f64 * half, centre: now.centre },
            FftZoom::Open => open_view(im),
        }
    }
}

fn hash_of(v: impl Hash) -> u64 {
    let mut s = DefaultHasher::new();
    v.hash(&mut s);
    s.finish()
}

impl FftPane {
    pub fn new(ctx: &egui::Context, threads: Option<usize>) -> Self {
        let c = ctx.clone();
        FftPane {
            worker: FftWorker::new(threads, Box::new(move || c.request_repaint())),
            window: Window::default(),
            padding: Padding::default(),
            cache: Vec::new(),
            tracks: Default::default(),
            sent: Vec::new(),
            job_places: Vec::new(),
            place: 0,
            changed: Instant::now(),
            moving: false,
            asked: None,
            before_key: None,
            views: [None, None],
            hover: None,
            polar: Default::default(),
            polar_sent: Vec::new(),
            zoom_to: None,
        }
    }

    /// The FFT is in the main area (not log-polar), given what comes first there.
    pub fn main_on(&self, first: Option<Part>) -> bool {
        !self.polar.on && matches!(first, Some(Part::Fft(_)))
    }

    /// The FFT to look for spots in. A signed residual has none of its own, so it uses the current
    /// image's Before, and there is nothing to search until that is ready.
    pub fn spots_in(&self, m: &Arc<FftImage>) -> Option<Arc<FftImage>> {
        spot_source(m, self.current_before())
    }

    /// The Before FFT of the current image, if it has been worked out.
    pub fn current_before(&self) -> Option<Arc<FftImage>> {
        self.before_key.and_then(|k| self.get(k))
    }

    /// An FFT of this version is wanted now. Without one, a comparison's pixels haven't arrived.
    pub fn has_target(&self, w: Which) -> bool {
        self.tracks[w.index()].target.is_some()
    }

    /// The FFT on screen for this version is of the image and frame now showing.
    pub fn is_current(&self, w: Which) -> bool {
        track_current(self.tracks[w.index()].shown_place, self.place)
    }

    /// The caption should say that this FFT is of an earlier image or frame.
    pub fn says_out_of_date(&self, w: Which) -> bool {
        out_of_date_note(self.is_current(w), self.moving, self.changed.elapsed())
    }

    /// The FFT on screen for this version.
    pub fn shown_of(&self, w: Which) -> Option<Arc<FftImage>> {
        self.tracks[w.index()].shown.clone()
    }

    /// The FFT the display settings are judged on: the first version with one.
    pub fn current(&self) -> Option<Arc<FftImage>> {
        self.tracks.iter().find_map(|t| t.target.and(t.shown.clone()))
    }

    /// Answers to clicks on the FFT.
    pub fn take_spots(&self) -> Vec<(u64, Option<[f64; 2]>)> {
        self.worker.take_spots()
    }

    /// Look for the spot nearest a click, in cycles per image pixel.
    pub fn find_spot(&self, id: u64, m: Arc<FftImage>, click: [f64; 2], reach: f64) {
        self.worker.find_spot(id, m, click, reach);
    }

    fn get(&self, key: u64) -> Option<Arc<FftImage>> {
        self.cache.iter().find(|c| c.0 == key).map(|c| c.1.clone())
    }

    /// Pictures that must stay on the GPU.
    pub fn gpu_ids(&self) -> Vec<(u64, usize)> {
        let held = self.tracks.iter().flat_map(|t| t.shown.iter().chain(t.latest.iter()));
        let mut ids: Vec<(u64, usize)> = self.cache.iter().map(|c| &c.1).chain(held).flat_map(|m| {
            let polar = m.polar().map(|p| (p.picture.key, 0));
            std::iter::once((m.picture.key, 0)).chain(polar)
        }).collect();
        ids.extend(self.polar.gpu_ids());
        ids
    }

    /// Nothing is on its way: the FFT on screen is the one wanted.
    pub fn settled(&self) -> bool {
        self.tracks.iter().enumerate().all(|(i, t)| match (t.target, &t.shown) {
            (None, _) => true,
            (Some(k), Some(s)) => {
                self.get(k).is_some_and(|m| Arc::ptr_eq(&m, s)) && (!self.polar.on || s.polar_impossible() || s.polar().is_some_and(|q| self.polar.shown[i].as_ref().is_some_and(|x| Arc::ptr_eq(x, &q))))
            }
            _ => false,
        })
    }

    pub(crate) fn view_for(&mut self, im: &FftImage) -> FftView {
        let slot = im.nm_per_px.is_none() as usize;
        *self.views[slot].get_or_insert_with(|| open_view(im))
    }

    pub(crate) fn set_view(&mut self, im: &FftImage, v: FftView) {
        self.views[im.nm_per_px.is_none() as usize] = Some(v);
    }

    /// The view this FFT is drawn with.
    pub fn view_of(&self, im: &FftImage) -> FftView {
        self.views[im.nm_per_px.is_none() as usize].unwrap_or_else(|| open_view(im))
    }

    /// The log-polar picture on screen for this version, and the FFT it was made from.
    pub fn polar_shown(&self, w: Which) -> Option<(Arc<FftImage>, Arc<fsb_engine::filters::fft_view::Polar>)> {
        Some((self.polar.from[w.index()].clone()?, self.polar.shown[w.index()].clone()?))
    }
}

/// Whether an FFT made at `shown` belongs to the image and frame at `place`.
fn track_current(shown: u64, place: u64) -> bool {
    place != 0 && shown == place
}

/// Where to look for a spot clicked on `m`.
fn spot_source(m: &Arc<FftImage>, before: Option<Arc<FftImage>>) -> Option<Arc<FftImage>> {
    if m.signed { before } else { Some(m.clone()) }
}

/// Whether to say an FFT is out of date: at once while it isn't being updated, otherwise only if
/// the new one is taking a moment.
fn out_of_date_note(current: bool, moving: bool, since_change: Duration) -> bool {
    !current && (moving || since_change >= OUT_OF_DATE_AFTER)
}

/// The view an FFT opens on, and Reset view goes back to: the same frequency range whatever the
/// magnification (see `open_span`).
fn open_view(im: &FftImage) -> FftView {
    FftView { span: open_span(im.nm_per_px, im.nyquist()), centre: [0.0, 0.0] }
}

/// The FFTs wanted that were drawn last frame: the small pane's isn't worked out while the right
/// column or its FFT section is folded (as it always is for a 4D file).
fn on_screen(wanted: Vec<Which>, drawn: &[(Part, Rect, bool)]) -> Vec<Which> {
    wanted.into_iter().filter(|w| drawn.iter().any(|d| d.0 == Part::Fft(*w))).collect()
}

/// What stepping the FFTs reads of the rest of the window.
pub(crate) struct StepIn<'a> {
    pub pic: &'a Picture,
    pub layers: &'a LayerPanel,
    pub region: &'a Region,
    pub shown: Option<&'a Arc<Loaded>>,
    pub channel: usize,
    /// The selected file.
    pub selected: Option<u64>,
    /// What the main area and the small pane show.
    pub parts: &'a dyn Fn() -> (Vec<Part>, Part),
    /// Nothing readable is selected: the file is online only or can't be read. Asked only when
    /// there is no FFT to work out.
    pub unreadable: &'a dyn Fn() -> bool,
}

/// What the FFT's right-click menu shows of the tools.
pub(crate) struct MenuIn<'a> {
    pub region_on: bool,
    pub region_round: bool,
    pub rulers: bool,
    pub across: bool,
    /// The image has spot marks to clear.
    pub any_marks: &'a dyn Fn() -> bool,
}

/// What the FFT's right-click menu asks of the window.
pub(crate) enum MenuEvent {
    /// The FFT is taken from the whole image (`None`), or from a square or a circle (`Some(round)`).
    Region(Option<bool>),
    Rulers(bool),
    Across(bool),
    ClearMarks,
    SwapViews,
    Ask(Wanted),
}

impl FftPane {
    /// What the FFT should be of right now: the file and frame, and for each version on screen an
    /// identity for its pixels, and the pixels. A residual is made from the other two.
    fn sources(inn: &StepIn) -> Option<(u64, Vec<Which>, Vec<(Which, u64, Pixels)>)> {
        let key = inn.selected?;
        let s = inn.shown.filter(|s| s.key == key && s.channel == inn.channel)?;
        let frame = inn.pic.frame.min(s.nframes.saturating_sub(1));
        let place = hash_of((s.key, s.channel, frame, s.version));
        let (parts, small) = (inn.parts)();
        let wanted: Vec<Which> = parts.iter().chain([&small]).filter_map(|q| if let Part::Fft(w) = q { Some(*w) } else { None }).collect();
        let mut wanted = on_screen(wanted, &inn.pic.drawn);
        wanted.dedup();
        let mut plain: Vec<Which> = Vec::new();
        for w in &wanted {
            if *w == Which::Residual {
                plain.extend([Which::Before, Which::After]);
            } else {
                plain.push(*w);
                // After takes its contrast from Before, so that has to be of this image too.
                if w.follows_before() && inn.pic.cmp.shared {
                    plain.push(Which::Before);
                }
            }
        }
        // What is on screen first.
        plain.sort_by_key(|w| (!wanted.contains(w), w.index()));
        plain.dedup();
        let nm = crate::graph::nm_of(s);
        // A comparison's version with no pixels yet has no FFT: the original must not stand in.
        let sources = plain
            .into_iter()
            .filter_map(|w| {
                let (id, p) = match inn.pic.cmp.side(w) {
                    Some(_) => inn.pic.cmp.pixels_of(w, s, frame, nm)?,
                    None => inn.layers.final_pixels(s, frame),
                };
                Some((w, id, p))
            })
            .collect();
        Some((place, wanted, sources))
    }

    /// Once a frame: take in finished FFTs and ask for what is needed.
    pub(crate) fn step(&mut self, ctx: &egui::Context, inn: &StepIn) {
        for (k, m) in self.worker.take() {
            inn.pic.gpu.offer_first(&m.picture);
            self.cache.retain(|c| c.0 != k);
            // While a video plays, an FFT of a frame already passed is still the latest there is.
            let (place, playing) = (self.place, inn.pic.playing);
            for j in self.job_places.iter().filter(|j| j.0 == k && (j.1 == place || playing)) {
                self.tracks[j.2].latest = Some(m.clone());
            }
            self.job_places.retain(|j| j.0 != k);
            self.cache.push((k, m));
        }
        let sources = Self::sources(inn);
        self.asked = sources.as_ref().map(|s| s.1.clone());
        let Some((place, wanted, sources)) = sources else {
            // Nothing readable is selected: an old FFT would be misleading.
            let unreadable = (inn.unreadable)();
            for t in &mut self.tracks {
                if unreadable {
                    t.shown = None;
                    t.latest = None;
                }
                t.target = None;
            }
            self.place = 0;
            self.before_key = None;
            if !self.sent.is_empty() {
                self.worker.want(Vec::new());
                self.sent.clear();
            }
            return;
        };
        let now = Instant::now();
        if place != self.place {
            self.place = place;
            self.changed = now;
            for t in &mut self.tracks {
                t.latest = None;
            }
            // Playing, each frame's FFT is let finish and shown when it comes: never cancelled.
            if !inn.pic.playing {
                self.job_places.clear();
                if !self.sent.is_empty() {
                    self.worker.want(Vec::new());
                    self.sent.clear();
                }
            }
        }
        let held = ctx.input(|i| [egui::Key::ArrowLeft, egui::Key::ArrowRight, egui::Key::ArrowUp, egui::Key::ArrowDown].iter().any(|k| i.key_down(*k)));
        // While a video plays the FFT follows it as fast as it is worked out, frames skipped as
        // needed (Nick, 28 Nov). Its threads are few and at low priority, so playback keeps its speed.
        let quiet = inn.pic.playing || (!held && now.duration_since(self.changed) >= QUIET);
        self.moving = held;
        // So that the note appears even if nothing else redraws the window.
        if now.duration_since(self.changed) < OUT_OF_DATE_AFTER {
            ctx.request_repaint_after(OUT_OF_DATE_AFTER);
        }
        let (window, padding) = (self.window, self.padding);
        let mut keys: Vec<(Which, u64)> = Vec::new();
        let mut jobs: Vec<(u64, usize, Work)> = Vec::new();
        for (w, id, pixels) in sources {
            let area: Option<Area> = inn.region.on.then(|| inn.region.area(pixels.w * pixels.step, pixels.h * pixels.step, pixels.nm_per_px));
            let round = area.is_some() && inn.region.round;
            let key = hash_of((id, window, padding, area, round));
            crate::dev::trace::fft_asked(key, id);
            keys.push((w, key));
            if self.get(key).is_none() {
                jobs.push((key, w.index(), Work::Transform(Box::new(Request { pixels, area, window, padding, round }))));
            }
        }
        // Across a crop, bin or rotate there is no residual, nor an FFT of one.
        if wanted.contains(&Which::Residual) && !inn.pic.cmp.no_residual {
            let of = |x: Which| keys.iter().find(|k| k.0 == x).map(|k| k.1);
            if let (Some(b), Some(a)) = (of(Which::Before), of(Which::After)) {
                let key = hash_of((b, a, "difference"));
                if let (Some(mb), Some(ma), None) = (self.get(b), self.get(a), self.get(key)) {
                    jobs.push((key, Which::Residual.index(), Work::Difference(mb, ma)));
                }
                keys.push((Which::Residual, key));
            }
        }
        self.before_key = keys.iter().find(|k| k.0 == Which::Before).map(|k| k.1);
        for t in &mut self.tracks {
            t.target = None;
        }
        for (w, key) in &keys {
            if wanted.contains(w) {
                self.tracks[w.index()].target = Some(*key);
            }
        }
        if quiet {
            let list: Vec<u64> = jobs.iter().map(|j| j.0).collect();
            if list != self.sent {
                for j in &jobs {
                    if !self.job_places.iter().any(|q| q.0 == j.0 && q.2 == j.1) {
                        self.job_places.push((j.0, place, j.1));
                    }
                }
                let work: Vec<Job> = jobs.into_iter().map(|j| Job { key: j.0, work: j.2 }).collect();
                // While a region or a setting is dragged, or a video plays, let each FFT finish.
                if inn.region.held() || inn.layers.is_dragging() || inn.pic.playing {
                    self.worker.want_live(work);
                } else {
                    self.worker.want(work);
                }
                self.sent = list;
            }
        } else if !jobs.is_empty() {
            ctx.request_repaint_after(QUIET);
        }
        for t in 0..Which::COUNT {
            let Some(key) = self.tracks[t].target else { continue };
            let Some(m) = self.get(key).or_else(|| self.tracks[t].latest.clone()) else { continue };
            let current = self.tracks[t].shown.as_ref().is_some_and(|s| Arc::ptr_eq(s, &m));
            if current {
                self.tracks[t].shown_place = place;
            } else if inn.pic.gpu.on_gpu((m.picture.key, 0)) {
                crate::dev::trace::fft_shown(key);
                self.tracks[t].shown = Some(m);
                self.tracks[t].shown_place = place;
            } else {
                ctx.request_repaint();
            }
        }
        if self.polar.on {
            self.polar_step(ctx, inn.pic);
        }
        // Forget old FFTs, but never one on screen or wanted.
        let keep: Vec<u64> = keys.iter().map(|k| k.1).collect();
        while self.cache.len() > KEEP + keep.len() {
            let tracks = self.tracks.clone();
            let held = |m: &Arc<FftImage>| tracks.iter().any(|t| t.shown.as_ref().is_some_and(|s| Arc::ptr_eq(s, m)) || t.latest.as_ref().is_some_and(|s| Arc::ptr_eq(s, m)));
            let Some(i) = self.cache.iter().position(|c| !keep.contains(&c.0) && !held(&c.1)) else { break };
            self.cache.remove(i);
        }
    }

    /// The log-polar form of each FFT on screen: ask for it, copy it to the GPU, and show it.
    fn polar_step(&mut self, ctx: &egui::Context, pic: &Picture) {
        let mut images: Vec<Arc<FftImage>> = self.tracks.iter().filter(|t| t.target.is_some()).filter_map(|t| t.shown.clone()).collect();
        // After takes its limits from the log-polar form of the current Before.
        if pic.cmp.shared && [Which::After, Which::Third, Which::Fourth].iter().any(|w| self.tracks[w.index()].target.is_some()) {
            images.extend(self.current_before());
        }
        let missing: Vec<Arc<FftImage>> = images.iter().filter(|m| m.polar().is_none()).cloned().collect();
        if !missing.is_empty() {
            self.worker.want_polar(missing);
        }
        for t in 0..Which::COUNT {
            if self.tracks[t].target.is_none() {
                continue;
            }
            let Some(m) = self.tracks[t].shown.clone() else { continue };
            let Some(q) = m.polar() else { continue };
            let id = (q.picture.key, 0);
            if pic.gpu.on_gpu(id) {
                self.polar.shown[t] = Some(q);
                self.polar.from[t] = Some(m);
            } else {
                if !self.polar_sent.contains(&q.picture.key) {
                    self.polar_sent.push(q.picture.key);
                    if self.polar_sent.len() > 32 {
                        self.polar_sent.remove(0);
                    }
                    pic.gpu.offer_first(&q.picture);
                }
                // Hold on to it until it is on the GPU.
                if self.polar.shown[t].is_none() {
                    self.polar.shown[t] = Some(q);
                    self.polar.from[t] = Some(m);
                }
                ctx.request_repaint();
            }
        }
    }

    /// The caption over the FFT.
    pub(crate) fn caption(&self, ui: &egui::Ui, rect: Rect, m: &FftImage, which: Which) {
        let mut text = if m.whole {
            if m.bin > 1 { format!("FFT  ·  whole image, binned {0} × {0}", m.bin) } else { "FFT  ·  whole image".to_string() }
        } else {
            format!("FFT  ·  region {} × {} px", m.area.w, m.area.h)
        };
        if self.says_out_of_date(which) {
            text += OUT_OF_DATE;
        }
        let painter = ui.painter_at(rect);
        let g = painter.layout_no_wrap(text, egui::FontId::proportional(11.0), Color32::WHITE);
        let r = Rect::from_min_size(rect.min + egui::vec2(6.0, 6.0), g.size() + egui::vec2(8.0, 4.0));
        painter.rect_filled(r, 3.0, Color32::from_black_alpha(150));
        painter.galley(r.min + egui::vec2(4.0, 2.0), g, Color32::WHITE);
    }

    /// Fit, 1:1 and the opening view, small, in the bottom right corner of the small pane, and
    /// the FFT region's switch beside them. True when the switch was pressed.
    pub(crate) fn small_zoom_buttons(&mut self, ui: &mut egui::Ui, rect: Rect, m: &Arc<FftImage>, v: FftView, p: &Pal, region_on: bool, layers: &LayerPanel) -> bool {
        // From the right: Reset, 1:1, Fit, then Region. Each is as wide as its text, never
        // wrapped; buttons that don't fit in the pane are left out, Region first.
        let names = [(Some(FftZoom::Open), "Reset"), (Some(FftZoom::Actual), "1:1"), (Some(FftZoom::Fit), "Fit"), (None, "Region")];
        let font = egui::FontId::proportional(10.5);
        let mut x = rect.right() - 4.0;
        let mut toggled = false;
        for (z, name) in names {
            let text_w = ui.painter().layout_no_wrap(name.to_string(), font.clone(), Color32::WHITE).size().x;
            let w = text_w + 10.0;
            if x - w < rect.left() + 4.0 {
                break;
            }
            x -= w;
            let r = Rect::from_min_size(Pos2::new(x, rect.bottom() - 22.0), egui::vec2(w, 18.0));
            x -= 3.0;
            let on = z.is_none() && region_on;
            let fill = if on { p.accent.gamma_multiply(0.6) } else { Color32::from_black_alpha(170) };
            let b = egui::Button::new(RichText::new(name).size(10.5)).fill(fill).wrap_mode(egui::TextWrapMode::Extend);
            let clicked = ui.put(r, b).clicked();
            match z {
                None => {
                    layers.note_rect("region_button", r);
                    toggled |= clicked;
                }
                Some(z) => {
                    layers.note_rect(format_args!("small_fft_{name}"), r);
                    if clicked {
                        self.set_view(m, z.view(m, v, rect, ui.ctx().pixels_per_point()));
                        if z == FftZoom::Open {
                            self.polar.reset_view();
                        }
                    }
                }
            }
        }
        toggled
    }

    /// The FFT's right-click menu. What it changes of its own is changed at once; what belongs to
    /// the other panels comes back as events.
    pub(crate) fn menu(&mut self, resp: &egui::Response, m: Option<&Arc<FftImage>>, which: Which, p: &Pal, disp: &mut Display, layers: &LayerPanel, inn: &MenuIn) -> Vec<MenuEvent> {
        let mut events = Vec::new();
        let config = egui::Popup::context_menu(resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        config.show(|ui| {
            ui.set_min_width(210.0);
            ui.set_max_width(270.0);
            ui.label(RichText::new("Window").size(11.0).color(p.text3));
            ui.horizontal(|ui| {
                for w in Window::ALL {
                    if ui.selectable_label(self.window == w, w.name()).clicked() {
                        self.window = w;
                    }
                }
            });
            ui.label(RichText::new("Padding").size(11.0).color(p.text3));
            ui.horizontal(|ui| {
                for a in Padding::ALL {
                    if ui.selectable_label(self.padding == a, a.name()).clicked() {
                        self.padding = a;
                    }
                }
            });
            ui.separator();
            ui.label(RichText::new("Contrast").size(11.0).color(p.text3));
            disp.fft_display(ui, p, m.map(|x| &**x), true);
            self.polar_choice(ui, p, layers);
            ui.label(RichText::new("FFT from").size(11.0).color(p.text3));
            ui.horizontal(|ui| {
                if ui.selectable_label(!inn.region_on, "Whole image").clicked() {
                    events.push(MenuEvent::Region(None));
                }
                for (round, kind) in [(false, ShapeKind::Rect), (true, ShapeKind::Circle)] {
                    if ui.selectable_label(inn.region_on && inn.region_round == round, kind.name()).clicked() {
                        events.push(MenuEvent::Region(Some(round)));
                    }
                }
            });
            ui.separator();
            let (mut rulers, mut across) = (inn.rulers, inn.across);
            if ui.checkbox(&mut rulers, "Rulers on image").changed() {
                events.push(MenuEvent::Rulers(rulers));
            }
            if ui.checkbox(&mut across, "Lines across the whole image").changed() {
                events.push(MenuEvent::Across(across));
            }
            if ui.add_enabled((inn.any_marks)(), egui::Button::new("Clear marks")).clicked() {
                events.push(MenuEvent::ClearMarks);
            }
            ui.separator();
            if ui.button("Reset view").clicked() {
                if let Some(m) = m {
                    self.set_view(m, open_view(m));
                }
                self.polar.reset_view();
                ui.close();
            }
            if ui.button("Swap with the main area").clicked() {
                events.push(MenuEvent::SwapViews);
                ui.close();
            }
            ui.separator();
            if ui.add_enabled(m.is_some(), egui::Button::new("Copy FFT")).clicked() {
                events.push(MenuEvent::Ask(Wanted::CopyFft(which)));
                ui.close();
            }
            if ui.add_enabled(m.is_some(), egui::Button::new("Export FFT PNG…")).clicked() {
                events.push(MenuEvent::Ask(Wanted::ExportFft(which)));
                ui.close();
            }
            if ui.add_enabled(m.is_some(), egui::Button::new("Copy all panels")).clicked() {
                events.push(MenuEvent::Ask(Wanted::CopyAll));
                ui.close();
            }
        });
        events
    }

    /// Display: Cartesian or log-polar, in the FFT's right-click menu.
    pub(crate) fn polar_choice(&mut self, ui: &mut egui::Ui, p: &Pal, layers: &LayerPanel) {
        ui.label(RichText::new("Display").size(11.0).color(p.text3));
        ui.horizontal(|ui| {
            if ui.selectable_label(!self.polar.on, "Cartesian").clicked() {
                self.polar.on = false;
            }
            let polar = ui.selectable_label(self.polar.on, "Log-polar");
            layers.note_rect("polar_on", polar.rect);
            if polar.clicked() {
                self.polar.on = true;
            }
        });
    }
}

impl Picture {
    /// The FFT in `rect`, as the graphics card draws it.
    pub(crate) fn draw_fft(&self, ui: &egui::Ui, rect: Rect, slot: usize, m: &FftImage, v: &FftView, levels: Levels, software: bool) {
        let ppp = ui.ctx().pixels_per_point();
        let unit = unit_of(m);
        let k = v.per_point(rect);
        let zoom = (m.df * m.reduce as f64 * unit / k) as f32;
        let origin = v.to_screen(rect, { let f = m.freq_at([0.0, 0.0]); [f[0] * unit, f[1] * unit] });
        let l = self.disp.fft_limits(levels, m.signed);
        let c = fsb_engine::Look { lo: l.lo, hi: l.hi, gamma: l.gamma, map: self.disp.shown(l.slot), mode: l.mode };
        let mut u = pane::uniforms(&self.gpu, &m.picture, 0, origin, [zoom, zoom], ppp, c, if software { 2 } else { 6 });
        u.smooth = 1;
        pane::paint(ui, rect, slot, &m.picture, u, None, false);
    }

    /// A thin line round the active view. It is drawn inside the pane, so nothing moves.
    pub(crate) fn pane_outline(&self, ui: &egui::Ui, rect: Rect, kind: Active, p: &Pal) {
        if self.disp.active == kind {
            ui.painter_at(rect).rect_stroke(rect.shrink(0.5), 0.0, Stroke::new(1.0, p.accent), StrokeKind::Inside);
        }
    }
}

/// Added to an FFT's caption while it is of an earlier image or frame.
pub const OUT_OF_DATE: &str = "  ·  out of date";


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_fft_is_worked_out_only_when_its_pane_was_drawn() {
        let r = Rect::from_min_size(Pos2::ZERO, egui::vec2(10.0, 10.0));
        let wanted = vec![Which::After];
        // The right column folded: only the image was drawn.
        assert!(on_screen(wanted.clone(), &[(Part::Image(Which::After), r, true)]).is_empty());
        // The small pane shows it.
        let drawn = [(Part::Image(Which::After), r, true), (Part::Fft(Which::After), r, false)];
        assert_eq!(on_screen(wanted, &drawn), vec![Which::After]);
        // Split FFT in the main area: both halves.
        let drawn = [(Part::Fft(Which::Before), r, true), (Part::Fft(Which::After), r, true)];
        assert_eq!(on_screen(vec![Which::Before, Which::After], &drawn), vec![Which::Before, Which::After]);
    }
    use fsb_engine::filters::Stop;
    use fsb_engine::filters::fft_view::{compute, difference};

    fn small_fft(nm: f64) -> Arc<FftImage> {
        let data: Vec<f32> = (0..64 * 64).map(|i| ((i % 64) as f32 * 0.8).cos()).collect();
        let pixels = Pixels { data: Arc::new(data), offset: 0, w: 64, h: 64, step: 1, nm_per_px: Some(nm) };
        Arc::new(compute(&Request { pixels, area: None, window: Window::Hann, padding: Padding::None, round: false }, &Stop::never()).unwrap())
    }

    #[test]
    fn a_residual_looks_for_spots_only_in_the_current_before() {
        let (a, b) = (small_fft(0.02), small_fft(0.02));
        let residual = Arc::new(difference(&a, &b).unwrap());
        let found = spot_source(&residual, Some(a.clone())).unwrap();
        assert!(Arc::ptr_eq(&found, &a));
        // Never the signed difference itself.
        assert!(spot_source(&residual, None).is_none());
        // An ordinary FFT is searched directly.
        assert!(Arc::ptr_eq(&spot_source(&a, Some(b.clone())).unwrap(), &a));
    }

    #[test]
    fn the_caption_says_when_the_fft_is_out_of_date() {
        let (short, long) = (Duration::from_millis(50), OUT_OF_DATE_AFTER);
        assert!(!out_of_date_note(true, true, long));
        // A quick FFT doesn't make the caption flicker.
        assert!(!out_of_date_note(false, false, short));
        assert!(out_of_date_note(false, false, long));
        // Playing or holding a key: the FFT won't follow, so say so at once.
        assert!(out_of_date_note(false, true, short));
    }

    #[test]
    fn the_view_maps_frequency_to_screen_and_back() {
        let r = Rect::from_min_size(Pos2::new(10.0, 20.0), egui::vec2(400.0, 300.0));
        let v = FftView { span: 6.0, centre: [1.5, -0.5] };
        let g = [2.25, 0.75];
        let back = v.to_g(r, v.to_screen(r, g));
        assert!((back[0] - g[0]).abs() < 1e-3 && (back[1] - g[1]).abs() < 1e-3);
        // The span reaches the nearer edge of the pane.
        let edge = v.to_g(r, Pos2::new(r.center().x, r.top()));
        assert!((edge[1] - (v.centre[1] - v.span)).abs() < 1e-3);
    }
}
