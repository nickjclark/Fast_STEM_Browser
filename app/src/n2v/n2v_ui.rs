//! The Noise2Void view: training a network on the image shown, with the result live beside the
//! original, and its settings, presets, loss plot and models in a panel on the right. It takes
//! over the image area while open. Applying a model is the Noise2Void filter
//! (`fsb_engine::n2v::filter`), added here with Use as filter. With files ticked in the browser it
//! trains on them together (Train on: Ticked), applies a model to them (Apply to ticked…: Use as
//! filter, then File › Batch), or trains on each by itself (Each on its own…, `n2v_each`).

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::graph::feed::Feed;
use crate::graph::filter_ui::FilterUi;
use fsb_engine::graph::{BoxId, FilterBox};
use fsb_engine::filters::ImageInfo;
use fsb_engine::filters::tool_data::{Chart, Series};
use fsb_engine::loader::Loaded;
use fsb_engine::n2v::client::{Frame, From, Session, State};
use fsb_engine::n2v::filter::{Model, Noise2Void};
use fsb_engine::n2v::{self, Preset, Settings};
use fsb_engine::task::{Poll, Task};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, UiBuilder, Vec2};
use rayon::prelude::*;
use serde_json::Value as Json;

use crate::App;
use crate::picture::display::Slot;
use crate::picture::pane::PanZoom;

const PANEL_W: f32 = 310.0;
/// Above this many pixels only the part on screen is updated while training.
const WHOLE_LIVE: usize = 2048 * 2048;
const STRUCT_LENGTHS: [u32; 5] = [1, 3, 5, 7, 9];
/// The height of the Train and Use as filter buttons, and the width of Continue beside Train.
const BIG_H: f32 = 36.0;
const CONTINUE_W: f32 = 96.0;

#[derive(Clone, Copy, PartialEq)]
enum Frames {
    This,
    All,
    Range,
}

/// What Train trains on: the image shown (its frames as Frames says), or the ticked files
/// together.
#[derive(Clone, Copy, PartialEq)]
enum TrainOn {
    Shown,
    Ticked,
}

/// The image the view works on when it was opened by a filter's Train….
enum Input {
    /// The file's own image: the view opened from the menu, or the filter is wired to the file's channel.
    File,
    /// Nothing is wired into the filter.
    Nothing,
    /// What is wired in is being worked out: the filter and what the image is made of, and the work.
    Working((BoxId, u64), Task<Result<Arc<Loaded>, String>>),
    Ready((BoxId, u64), Arc<Loaded>),
    Failed((BoxId, u64), String),
}

impl Input {
    fn key(&self) -> Option<(BoxId, u64)> {
        match self {
            Input::Working(k, _) | Input::Ready(k, _) | Input::Failed(k, _) => Some(*k),
            _ => None,
        }
    }
}

/// The image a run is of: file, channel, the frames trained on and the one shown.
#[derive(Clone, PartialEq)]
struct Of {
    key: u64,
    channel: usize,
    version: u64,
    shown: usize,
    /// Width of the frame.
    w: usize,
}

/// Work done off the window's thread.
enum Done {
    /// A model read from a file, and the work that shows what it does to the image on screen,
    /// which follows.
    Loaded(Result<(PathBuf, Vec<u8>, Json), String>, Option<Task<Option<Done>>>),
    /// A model written to a file, with its number.
    Saved(Result<(PathBuf, u64), String>),
    ForFilter(Result<(Vec<u8>, Json), String>),
    Preview(Of, Result<Vec<f32>, String>),
    /// The frames for a run have reached the trainer: with ticked files, those left out and why.
    Sent(Result<Option<String>, String>),
}

pub(crate) struct N2vUi {
    pub open: bool,
    pub(crate) settings: Settings,
    builtin: Vec<Preset>,
    mine: Vec<Preset>,
    naming: Option<String>,
    frames: Frames,
    range: [usize; 2],
    train_on: TrainOn,
    /// Use as filter was pressed as Apply to ticked: Batch opens once the filter is added.
    then_batch: bool,
    pub(crate) each: crate::n2v::n2v_each::Each,
    pub(crate) session: Option<Arc<Session>>,
    /// Why training can't start, from the last try.
    problem: Option<String>,
    /// What the live image is of, and the image itself, put together from the parts sent.
    of: Option<Of>,
    live: Arc<Vec<f32>>,
    live_step: u32,
    live_done: bool,
    images_seen: u64,
    /// Weights to train on from: a loaded model, or a finished run (Continue).
    loaded: Option<(String, Json)>,
    /// Whole pictures of the original and of the live result being made off the window's thread
    /// (150-300 ms at 8k to 16k): the original's for that frame, and the live one's.
    orig_job: Option<((u64, usize, usize, u64), Task<egui::ColorImage>)>,
    live_job: Option<Task<egui::ColorImage>>,
    /// The trainer holds weights from a run that did at least one step.
    trained: bool,
    /// Runs seen ending.
    runs_seen: u32,
    /// Seconds a training step took on this computer, by device and network size, from runs
    /// before: for the estimate before Train. Kept beside the settings file.
    pub(crate) times: std::collections::HashMap<String, f64>,
    pz: PanZoom,
    split: f32,
    dragging_split: bool,
    tex_orig: Option<(egui::TextureHandle, (u64, usize, usize, u64))>,
    tex_live: Option<egui::TextureHandle>,
    /// The part of the live picture to redraw: [x0, y0, w, h], or the whole of it.
    live_dirty: Option<[usize; 4]>,
    levels: Option<((u64, usize, usize, u64), [f32; 2])>,
    region_sent: Option<[usize; 4]>,
    region_at: Option<Instant>,
    /// The frames of the series shown that the run trains on, in the order sent: the live image
    /// follows the frame on screen while it is one of them. Empty when training on ticked files.
    run_frames: Vec<usize>,
    /// What is being done, the work (None when it ends without a word, as a dialog closed with
    /// nothing chosen) and since when.
    busy: Option<(&'static str, Task<Option<Done>>, Instant)>,
    /// Set when the trainers are ended: a loaded model's preview stops waiting.
    cancel: Arc<AtomicBool>,
    message: Option<(String, bool)>,
    pub(crate) addon: crate::n2v::n2v_addon_ui::AddonUi,
    /// The filter the view was opened for by its Train… (file key, box): Use model puts the new
    /// model on it. None when opened from the menu.
    pub(crate) for_box: Option<(u64, BoxId)>,
    /// The image the view works on: what is wired into that filter.
    input: Input,
    /// What the buttons on a Noise2Void row or box have been asked and are doing.
    pub(crate) boxes: crate::n2v::n2v_box::Boxes,
}

impl Default for N2vUi {
    fn default() -> Self {
        let mine = presets_file().and_then(|p| n2v::read_presets(&p).ok()).unwrap_or_default();
        crate::n2v::n2v_addon_ui::load_pointer();
        N2vUi {
            open: false,
            settings: Settings::default(),
            builtin: n2v::builtin_presets(),
            mine,
            naming: None,
            frames: Frames::This,
            range: [0, 0],
            train_on: TrainOn::Shown,
            then_batch: false,
            each: Default::default(),
            session: None,
            problem: None,
            of: None,
            live: Arc::new(Vec::new()),
            live_step: 0,
            live_done: false,
            images_seen: 0,
            loaded: None,
            orig_job: None,
            live_job: None,
            trained: false,
            runs_seen: 0,
            times: times_file().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default(),
            pz: PanZoom::default(),
            split: 0.5,
            dragging_split: false,
            tex_orig: None,
            tex_live: None,
            live_dirty: None,
            levels: None,
            region_sent: None,
            region_at: None,
            run_frames: Vec::new(),
            busy: None,
            cancel: Arc::new(AtomicBool::new(false)),
            message: None,
            addon: Default::default(),
            for_box: None,
            input: Input::File,
            boxes: Default::default(),
        }
    }
}

/// The image a filter is wired to, as a file's image: the file's facts with these frames, size
/// and pixel size, and a version that follows what the image is made of.
fn fed_image(base: &Loaded, info: &ImageInfo, frames: usize, name: u64, data: Vec<f32>) -> Loaded {
    let mut l = base.clone();
    l.meta.w = info.w;
    l.meta.h = info.h;
    l.meta.frames = frames;
    l.meta.scale = info.scale;
    l.meta.unit = info.unit.clone();
    l.data = Arc::new(data);
    l.nframes = frames;
    l.small = Vec::new();
    l.small_wh = (0, 0);
    l.sorted = Vec::new();
    l.hist = Vec::new();
    l.complete = true;
    l.version = base.version ^ name.rotate_left(7) ^ (1u64 << 43);
    l
}

/// The step times kept for the estimate: beside the viewer's settings file.
fn times_file() -> Option<PathBuf> {
    Some(crate::prefs::settings_file()?.parent()?.join("n2v_times.json"))
}

/// Which step time applies: the device, its precision and the network's size and batch.
fn time_key(device: &str, precision: Option<&str>, s: &Settings) -> String {
    format!("{device}|{}|b{}|c{}|d{}|f{}|k{}", precision.unwrap_or(""), s.batch, s.crop, s.depth, s.first_channels, s.first_kernel)
}

/// How long `s` would take to train: from a run with the same settings on this device, else from
/// the nearest one on it, scaled by the work in a step (batch x crop^2 x channels^2). None with
/// no run on this device yet.
pub(crate) fn estimate(times: &std::collections::HashMap<String, f64>, device: &str, precision: Option<&str>, s: &Settings) -> Option<f64> {
    let start = 2.0;
    if let Some(t) = times.get(&time_key(device, precision, s)) {
        return Some(start + t * s.steps as f64);
    }
    let work = |b: f64, c: f64, f: f64| b * c * c * f * f;
    let here = work(s.batch as f64, s.crop as f64, s.first_channels as f64);
    let prefix = format!("{device}|{}|", precision.unwrap_or(""));
    times
        .iter()
        .filter_map(|(k, t)| {
            let rest = k.strip_prefix(&prefix)?;
            let n = |tag: char| rest.split('|').find_map(|x| x.strip_prefix(tag)?.parse::<f64>().ok());
            let w = work(n('b')?, n('c')?, n('f')?);
            Some(((w / here).ln().abs(), t * here / w))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, t)| start + t * s.steps as f64)
}

/// Where saved presets are kept: beside the viewer's settings file. Written only when the user
/// saves a preset.
fn presets_file() -> Option<PathBuf> {
    Some(crate::prefs::settings_file()?.parent()?.join("n2v_presets.json"))
}

/// One pixel in this many each way is shown, so that the picture fits the card's largest texture.
fn shrink(ctx: &egui::Context, w: usize, h: usize) -> usize {
    w.max(h).div_ceil(ctx.input(|i| i.max_texture_side).max(1)).max(1)
}

/// A picture of part `r` ([x0, y0, w, h]) of an image `w` wide, one pixel in `f` each way, and where
/// it goes in the texture. Where `v` has no value yet (NaN), `under` is shown dimmed: the original,
/// before the live result reaches that part.
#[allow(clippy::too_many_arguments)]
fn picture_part(v: &[f32], under: Option<&[f32]>, w: usize, r: [usize; 4], f: usize, lo: f32, hi: f32, map: fsb_engine::Colormap) -> ([usize; 2], egui::ColorImage) {
    let look = fsb_engine::Look::plain(map, lo, hi);
    let colour = |x: f32| {
        let c = look.rgb(x);
        Color32::from_rgb(c[0], c[1], c[2])
    };
    let (x0, y0) = (r[0] / f, r[1] / f);
    let (pw, ph) = ((r[0] + r[2]).div_ceil(f) - x0, (r[1] + r[3]).div_ceil(f) - y0);
    let mut pixels = vec![Color32::BLACK; pw * ph];
    pixels.par_chunks_mut(pw.max(1)).enumerate().for_each(|(row, out)| {
        let start = (y0 + row) * f * w + x0 * f;
        for (k, px) in out.iter_mut().enumerate() {
            let i = start + k * f;
            let x = v[i];
            *px = if x.is_finite() {
                colour(x)
            } else {
                match under.map(|u| u[i]).filter(|u| u.is_finite()) {
                    Some(u) => colour(u).gamma_multiply(0.3).to_opaque(),
                    None => Color32::BLACK,
                }
            };
        }
    });
    ([x0, y0], egui::ColorImage::new([pw, ph], pixels))
}

/// The smallest region holding both.
fn union(a: Option<[usize; 4]>, b: [usize; 4]) -> [usize; 4] {
    let Some(a) = a else { return b };
    let (x0, y0) = (a[0].min(b[0]), a[1].min(b[1]));
    let (x1, y1) = ((a[0] + a[2]).max(b[0] + b[2]), (a[1] + a[3]).max(b[1] + b[3]));
    [x0, y0, x1 - x0, y1 - y0]
}

impl N2vUi {
    pub(crate) fn preset_name(&self) -> String {
        let all: Vec<Preset> = self.builtin.iter().chain(&self.mine).cloned().collect();
        n2v::preset_of(&self.settings, &all).unwrap_or("Custom").to_string()
    }

    /// End the trainers now (the view's and the filter's), freeing the add-on's libraries.
    pub(crate) fn stop_trainers(&mut self) {
        if let Some(s) = self.session.take() {
            s.kill();
        }
        self.cancel.store(true, Ordering::Relaxed);
        self.cancel = Arc::new(AtomicBool::new(false));
        self.no_weights();
        n2v::filter::end_apply();
    }

    /// A new trainer holds no weights: neither a run's nor a loaded model's. A model loaded into
    /// the last one was still taken as loaded, and Train from model failed on every press.
    fn no_weights(&mut self) {
        self.trained = false;
        self.loaded = None;
        self.runs_seen = 0;
    }

    pub(crate) fn training(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.with_state(|st| st.training))
    }

    /// The live image belongs to no run: the trainer is working for the queue.
    pub(crate) fn forget_live(&mut self) {
        self.of = None;
        self.live = Arc::new(Vec::new());
        self.tex_live = None;
        self.live_job = None;
        self.live_dirty = None;
    }

    /// The trainer, started if need be.
    pub(crate) fn session(&mut self, ctx: &egui::Context) -> Result<Arc<Session>, String> {
        if let Some(s) = self.session.as_ref().filter(|s| !s.with_state(|st| st.ended)) {
            return Ok(s.clone());
        }
        let t = n2v::find_trainer()?;
        let c = ctx.clone();
        // The trainer reports every step: a redraw every 100 ms is enough for the progress.
        let s = Arc::new(Session::start(&t, move || c.request_repaint_after(Duration::from_millis(100)))?);
        self.session = Some(s.clone());
        self.no_weights();
        Ok(s)
    }

    /// Take in what the trainer sent: new parts of the live image.
    fn take_images(&mut self) {
        let Some(s) = &self.session else { return };
        let (n, im) = s.with_state(|st| (st.images, st.image.clone()));
        if n == self.images_seen {
            return;
        }
        self.images_seen = n;
        let (Some(im), Some(of)) = (im, &self.of) else { return };
        // Sent before the trainer heard of a move to another frame.
        if im.show.is_some_and(|n| self.run_frames.get(n) != Some(&of.shown)) && !self.run_frames.is_empty() {
            return;
        }
        let [x0, y0, w, h] = im.region;
        let full_w = of.w;
        if x0 + w > full_w {
            return;
        }
        for r in 0..h {
            let dst = (y0 + r) * full_w + x0;
            if dst + w <= self.live.len() {
                Arc::make_mut(&mut self.live)[dst..dst + w].copy_from_slice(&im.data[r * w..(r + 1) * w]);
            }
        }
        self.live_step = im.step;
        self.live_done = im.done;
        self.live_dirty = Some(union(self.live_dirty, [x0, y0, w, h]));
    }

    fn take_done(&mut self) -> Option<Done> {
        let (_, t, _) = self.busy.as_mut()?;
        let d = match t.poll() {
            Poll::Running => return None,
            Poll::Done(d) => d,
            Poll::Lost => None,
        };
        let (_, _, since) = self.busy.take()?;
        match d {
            // A loaded model is followed by its preview: wait for that too.
            Some(Done::Loaded(r, Some(next))) => {
                self.busy = Some(("Denoising with the model…", next, since));
                Some(Done::Loaded(r, None))
            }
            d => d,
        }
    }
}

/// Noise2Void is added from its view, where it is trained.
pub(crate) const FILTER_UI: FilterUi = FilterUi { id: "noise2void", open_view: Some(App::open_n2v), buttons: Some(App::n2v_rows), ..FilterUi::NONE };

impl App {
    pub(crate) fn open_n2v(&mut self) {
        self.n2v.for_box = None;
        self.n2v.input = Input::File;
        self.open_n2v_view();
    }

    /// The view, for the filter `id` of the file `file`: its large button then puts the model on that filter.
    pub(crate) fn open_n2v_for(&mut self, file: u64, id: BoxId) {
        self.open_n2v_view();
        self.n2v.for_box = Some((file, id));
        self.n2v.input = Input::File;
    }

    fn open_n2v_view(&mut self) {
        self.n2v.open = true;
        self.n2v.addon.look_again();
        self.n2v.message = None;
    }

    /// The view, in the image area.
    pub(crate) fn n2v_view(&mut self, ui: &mut egui::Ui) {
        let all = ui.max_rect();
        let panel = Rect::from_min_max(Pos2::new(all.right() - PANEL_W, all.top()), all.max);
        let image = Rect::from_min_max(all.min, Pos2::new(panel.left(), all.bottom()));
        self.n2v_input_step();
        self.n2v.take_images();
        if let Some(d) = self.n2v.take_done() {
            self.n2v_done(d);
        }
        let state = self.n2v.session.as_ref().map(|s| s.state());
        // Weights count as trained once a run has done a step; a run that failed at the start
        // leaves the trainer's earlier weights.
        if let Some(st) = state.as_ref().filter(|st| st.runs != self.n2v.runs_seen) {
            self.n2v.runs_seen = st.runs;
            if st.finished.is_some_and(|f| f.0 > 0) {
                self.n2v.trained = true;
            }
            // A run of 20 steps or more: how long its steps took, under the settings it ran with,
            // for next time.
            if let (Some(t), Some(dev), Some((n, _)), Some(ran)) = (st.per_step, &st.device, st.finished, &st.ran_with) {
                if n >= 20 {
                    self.n2v.times.insert(time_key(dev, st.precision.as_deref(), ran), t);
                    if let Some(p) = times_file() {
                        if let Ok(j) = serde_json::to_string_pretty(&self.n2v.times) {
                            let _ = std::fs::write(p, j);
                        }
                    }
                }
            }
        }
        self.n2v_image(ui, image);
        // Train and Use as filter stay at the foot of the panel; the settings scroll above them.
        let inner = panel.shrink2(Vec2::new(10.0, 8.0));
        let mut top = inner.bottom();
        if self.n2v.addon.ready() && !self.n2v.addon.installing() {
            let layout = egui::Layout::bottom_up(egui::Align::Min);
            top = ui.scope_builder(UiBuilder::new().max_rect(inner).layout(layout), |ui| self.n2v_actions(ui, state.as_ref())).response.rect.top() - 4.0;
        }
        let above = Rect::from_min_max(inner.min, Pos2::new(inner.right(), top.max(inner.top())));
        ui.scope_builder(UiBuilder::new().max_rect(above), |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.n2v_panel(ui, state.as_ref()));
        });
        if state.as_ref().is_some_and(|st| st.training) || self.n2v.busy.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }
    }

    /// The filter the view was opened for, when it is in the graph of the file on screen.
    fn n2v_box_here(&self) -> Option<(u64, BoxId)> {
        let (file, id) = self.n2v.for_box?;
        let on_screen = self.shown.as_ref().is_some_and(|s| s.key == file);
        (on_screen && self.layers.box_row(file, id.0).is_some()).then_some((file, id))
    }

    /// What is wired into the filter the view was opened for, worked out when it is not the
    /// file's own channel: the image the view shows and trains on.
    fn n2v_input_step(&mut self) {
        let Some((file, id)) = self.n2v_box_here() else {
            self.n2v.input = Input::File;
            return;
        };
        let Some((base, _)) = self.n2v_shown_file() else { return };
        match self.layers.feed_of(file, id) {
            Feed::Own => self.n2v.input = Input::File,
            Feed::Nothing => self.n2v.input = Input::Nothing,
            Feed::Wired(w) => {
                let key = (id, w.name);
                if self.n2v.input.key() != Some(key) {
                    let t = Task::spawn(crate::repaint(&self.ctx), move |cx| {
                        let stop = cx.stop();
                        fsb_engine::lanes::install(fsb_engine::lanes::Lane::Heavy, || {
                            let len = w.info.w * w.info.h;
                            let mut data = Vec::with_capacity(len * w.frames);
                            for k in 0..w.frames {
                                let f = w.frame(k, &stop)?;
                                if f.len() != len {
                                    return Err("Frames of different sizes".to_string());
                                }
                                data.extend_from_slice(&f);
                            }
                            Ok(Arc::new(fed_image(&base, &w.info, w.frames, w.name, data)))
                        })
                    });
                    self.n2v.input = Input::Working(key, t);
                }
                if let Input::Working(k, t) = &mut self.n2v.input {
                    let k = *k;
                    match t.poll() {
                        Poll::Running => {}
                        Poll::Done(Ok(l)) => self.n2v.input = Input::Ready(k, l),
                        Poll::Done(Err(e)) => self.n2v.input = Input::Failed(k, e),
                        Poll::Lost => self.n2v.input = Input::Failed(k, "No image".into()),
                    }
                }
            }
        }
    }

    /// The image the view is of: the file's own, or what is wired into the filter it was opened for.
    pub(crate) fn n2v_shown(&self) -> Option<(Arc<Loaded>, usize)> {
        match &self.n2v.input {
            Input::File => self.n2v_shown_file(),
            Input::Ready(_, l) => {
                self.n2v_shown_file()?;
                Some((l.clone(), self.pic.frame.min(l.nframes.saturating_sub(1))))
            }
            _ => None,
        }
    }

    /// The selected file's image, once it is read: never the one before it.
    fn n2v_shown_file(&self) -> Option<(Arc<Loaded>, usize)> {
        let sel = self.sel_entry().map(|e| e.key);
        let s = self.shown.clone().filter(|s| s.channel == self.channel && Some(s.key) == sel)?;
        let f = self.pic.frame.min(s.nframes.saturating_sub(1));
        Some((s, f))
    }

    fn n2v_image(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, p.bgv);
        let Some((s, f)) = self.n2v_shown() else {
            let text = match &self.n2v.input {
                Input::Working(..) => "Working out the image…",
                Input::Failed(_, e) => e.as_str(),
                _ => "No image",
            };
            painter.text(rect.center(), Align2::CENTER_CENTER, text, FontId::proportional(13.0), p.text2);
            return;
        };
        let (w, h) = (s.meta.w, s.meta.h);
        let id = (s.key, s.channel, f, s.version);
        let map = self.pic.disp.shown(Slot::Image);
        let fold = shrink(ui.ctx(), w, h);
        let u = &mut self.n2v;
        // Black and white levels from the original frame, for both halves.
        if u.levels.as_ref().is_none_or(|l| l.0 != id) {
            let frame = &s.data[f * w * h..(f + 1) * w * h];
            let mut sample: Vec<f32> = frame.iter().step_by((frame.len() / 262_144).max(1)).copied().filter(|v| v.is_finite()).collect();
            sample.sort_by(f32::total_cmp);
            let at = |q: f64| sample.get(((sample.len().max(1) - 1) as f64 * q) as usize).copied().unwrap_or(0.0);
            u.levels = Some((id, [at(0.002), at(0.998)]));
        }
        let [lo, hi] = u.levels.as_ref().unwrap().1;
        if u.tex_orig.as_ref().is_none_or(|t| t.1 != id) {
            match u.orig_job.as_mut().filter(|j| j.0 == id).map(|j| j.1.poll()) {
                Some(Poll::Done(img)) => {
                    u.orig_job = None;
                    u.tex_orig = Some((ui.ctx().load_texture("n2v original", img, egui::TextureOptions::NEAREST), id));
                    u.tex_live = None;
                    u.live_job = None;
                }
                Some(Poll::Running) => {}
                _ => {
                    let data = s.data.clone();
                    let t = Task::spawn(crate::repaint(ui.ctx()), move |_| picture_part(&data[f * w * h..(f + 1) * w * h], None, w, [0, 0, w, h], fold, lo, hi, map).1);
                    u.orig_job = Some((id, t));
                }
            }
        }
        // Training on several frames of this series: the live image moves to the frame on screen.
        let moved = u.training() && u.of.as_ref().is_some_and(|o| (o.key, o.channel, o.version) == (s.key, s.channel, s.version) && o.shown != f);
        if let (true, Some(n)) = (moved, u.run_frames.iter().position(|&x| x == f)) {
            if let Some(sess) = &u.session {
                let _ = sess.set_region(u.region_sent, Some(n));
            }
            if let Some(o) = u.of.as_mut() {
                o.shown = f;
            }
            u.live = Arc::new(vec![f32::NAN; w * h]);
            u.tex_live = None;
            u.live_job = None;
            u.live_dirty = None;
        }
        let of_here = u.of.as_ref().is_some_and(|o| (o.key, o.channel, o.shown, o.version) == id);
        if of_here && u.live.len() == w * h {
            // Only the part the trainer sent is redrawn, so a large image stays quick to pan
            // and zoom while it trains.
            let orig = &s.data[f * w * h..(f + 1) * w * h];
            match (&mut u.tex_live, u.live_dirty.take()) {
                (None, _) => match u.live_job.as_mut().map(|j| j.poll()) {
                    Some(Poll::Done(img)) => {
                        u.live_job = None;
                        u.tex_live = Some(ui.ctx().load_texture("n2v live", img, egui::TextureOptions::NEAREST));
                    }
                    Some(Poll::Running) => {}
                    _ => {
                        let (live, data) = (u.live.clone(), s.data.clone());
                        let t = Task::spawn(crate::repaint(ui.ctx()), move |_| picture_part(&live, Some(&data[f * w * h..(f + 1) * w * h]), w, [0, 0, w, h], fold, lo, hi, map).1);
                        u.live_job = Some(t);
                    }
                },
                (Some(t), Some(r)) if r[0] + r[2] <= w && r[1] + r[3] <= h && r[2] * r[3] > 0 => {
                    let (at, img) = picture_part(&u.live, Some(orig), w, r, fold, lo, hi, map);
                    t.set_partial(at, img, egui::TextureOptions::NEAREST);
                }
                _ => {}
            }
        }

        // Pan and zoom; a drag near the dividing line moves it.
        u.pz.apply_fit(rect, w as f32, h as f32);
        let split_x = rect.left() + u.split * rect.width();
        if resp.drag_started() && resp.interact_pointer_pos().is_some_and(|q| (q.x - split_x).abs() < 8.0) {
            u.dragging_split = true;
        }
        if u.dragging_split {
            if let Some(q) = resp.interact_pointer_pos() {
                u.split = ((q.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
            }
            if !resp.dragged() {
                u.dragging_split = false;
            }
        } else {
            // Wheel, pinch and two-finger pan as everywhere (`picture::pane::gesture`).
            u.pz.input(ui, &resp, rect, true);
        }
        if resp.hover_pos().is_some_and(|q| (q.x - split_x).abs() < 8.0) || u.dragging_split {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        let pz = u.pz;
        let img_rect = Rect::from_min_max(pz.to_screen(rect, Vec2::ZERO), pz.to_screen(rect, Vec2::new(w as f32, h as f32)));
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        let split_x = rect.left() + u.split * rect.width();
        let left = Rect::from_min_max(rect.min, Pos2::new(split_x, rect.bottom()));
        let right = Rect::from_min_max(Pos2::new(split_x, rect.top()), rect.max);
        if let Some((t, _)) = &u.tex_orig {
            ui.painter_at(left).image(t.id(), img_rect, uv, Color32::WHITE);
        }
        let live_tex = u.tex_live.as_ref().filter(|_| of_here);
        match live_tex {
            Some(t) => {
                ui.painter_at(right).image(t.id(), img_rect, uv, Color32::WHITE);
            }
            None => {
                if let Some((t, _)) = &u.tex_orig {
                    ui.painter_at(right).image(t.id(), img_rect, uv, Color32::from_gray(70));
                }
            }
        }
        painter.line_segment([Pos2::new(split_x, rect.top()), Pos2::new(split_x, rect.bottom())], Stroke::new(1.5, Color32::WHITE));
        let tag = |at: Pos2, align: Align2, text: String| {
            let g = painter.layout_no_wrap(text, FontId::proportional(12.0), Color32::WHITE);
            let r = align.anchor_size(at, g.size()).expand(4.0);
            painter.rect_filled(r, 3.0, Color32::from_black_alpha(150));
            painter.galley(r.min + Vec2::splat(4.0), g, Color32::WHITE);
        };
        tag(Pos2::new(left.left() + 10.0, rect.top() + 10.0), Align2::LEFT_TOP, "Original".into());
        let right_text = if !of_here {
            if u.training() { "Training on another image".into() } else { "Noise2Void: press Train".into() }
        } else if u.live_done {
            format!("Noise2Void · {} steps", u.live_step)
        } else {
            format!("Noise2Void · step {}", u.live_step)
        };
        tag(Pos2::new(right.right() - 10.0, rect.top() + 10.0), Align2::RIGHT_TOP, right_text);

        // Large images: while training, update only the part on screen.
        if of_here && u.training() && w * h > WHOLE_LIVE {
            let a = pz.to_image(rect, right.min);
            let b = pz.to_image(rect, right.max);
            let x0 = (a.x.floor().max(0.0) as usize).min(w - 1);
            let y0 = (a.y.floor().max(0.0) as usize).min(h - 1);
            let x1 = (b.x.ceil().max(0.0) as usize).clamp(x0 + 1, w);
            let y1 = (b.y.ceil().max(0.0) as usize).clamp(y0 + 1, h);
            let want = [x0, y0, x1 - x0, y1 - y0];
            let due = u.region_at.is_none_or(|t| t.elapsed() > Duration::from_millis(300));
            // Not while the frames are on their way: the message would wait behind them.
            if u.region_sent != Some(want) && due && !resp.dragged() && u.busy.is_none() {
                if let Some(s) = &u.session {
                    let _ = s.set_region(Some(want), None);
                }
                u.region_sent = Some(want);
                u.region_at = Some(Instant::now());
            }
        }
    }

    fn n2v_panel(&mut self, ui: &mut egui::Ui, state: Option<&State>) {
        let p = self.pal;
        let shown = self.n2v_shown();
        let info = shown.as_ref().map(|(s, _)| ImageInfo::of(s));
        let nm = info.as_ref().and_then(|i| i.nm_per_px());
        let nframes = shown.as_ref().map_or(1, |(s, _)| s.nframes);
        let queue = self.n2v.each.running();
        let training = state.is_some_and(|st| st.training) || queue;
        let ticked = self.ticked_files().len();
        if ticked == 0 {
            self.n2v.train_on = TrainOn::Shown;
        }

        ui.horizontal(|ui| {
            ui.label(RichText::new("Noise2Void").size(15.0).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Close").clicked() {
                    self.n2v.open = false;
                }
            });
        });
        let device = state.and_then(|st| st.device.clone().map(|d| format!("{d}{}", st.precision.as_deref().map(|x| format!(" · {x}")).unwrap_or_default())));
        if let Some(d) = device {
            ui.label(RichText::new(d).size(11.0).color(p.text3));
        }
        ui.add_space(6.0);
        // Without the add-on, offer it first.
        if !self.n2v.addon.ready() || self.n2v.addon.installing() {
            self.n2v_addon_section(ui);
            if !self.n2v.addon.ready() {
                return;
            }
            self.n2v.problem = None;
            ui.add_space(8.0);
        }

        let u = &mut self.n2v;
        ui.add_enabled_ui(!training, |ui| {
            // Preset
            ui.horizontal(|ui| {
                ui.label("Preset");
                let name = u.preset_name();
                egui::ComboBox::from_id_salt("n2v preset").selected_text(&name).width(190.0).show_ui(ui, |ui| {
                    let list: Vec<Preset> = u.builtin.iter().chain(&u.mine).cloned().collect();
                    for pr in list {
                        let needs_nm = pr.settings.deco && nm.is_none();
                        let r = ui.add_enabled_ui(!needs_nm, |ui| ui.selectable_label(pr.name == name, &pr.name)).inner;
                        let r = if needs_nm { r.on_disabled_hover_text("Needs a pixel size") } else { r };
                        if r.clicked() {
                            let keep = (u.settings.output.clone(), u.settings.average_flips, u.settings.update_seconds);
                            u.settings = pr.settings.clone();
                            (u.settings.output, u.settings.average_flips, u.settings.update_seconds) = keep;
                        }
                    }
                });
            });
            ui.horizontal(|ui| {
                match &mut u.naming {
                    None => {
                        if ui.small_button("Save preset…").clicked() {
                            u.naming = Some(String::new());
                        }
                        let name = u.preset_name();
                        if let Some(i) = u.mine.iter().position(|m| m.name == name) {
                            if ui.small_button("Remove preset").clicked() {
                                u.mine.remove(i);
                                u.message = save_presets(&u.mine);
                            }
                        }
                    }
                    Some(text) => {
                        let r = ui.add(egui::TextEdit::singleline(text).hint_text("Name").desired_width(150.0));
                        let ok = !text.trim().is_empty();
                        if ui.add_enabled(ok, egui::Button::new("Save").small()).clicked() || (ok && r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
                            let name = text.trim().to_string();
                            u.mine.retain(|m| m.name != name);
                            u.mine.push(Preset { name, settings: u.settings.clone() });
                            u.message = save_presets(&u.mine);
                            u.naming = None;
                        } else if ui.small_button("Cancel").clicked() {
                            u.naming = None;
                        }
                    }
                }
            });
            ui.add_space(4.0);
            let s = &mut u.settings;
            egui::Grid::new("n2v main").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                ui.label("Steps");
                ui.add(egui::DragValue::new(&mut s.steps).range(10..=200_000).speed(10.0));
                ui.end_row();
                ui.label("Struct length");
                egui::ComboBox::from_id_salt("n2v struct").selected_text(s.struct_length.to_string()).show_ui(ui, |ui| {
                    for l in STRUCT_LENGTHS {
                        ui.selectable_value(&mut s.struct_length, l, if l == 1 { "1 (plain)".to_string() } else { l.to_string() });
                    }
                });
                ui.end_row();
                ui.label("DecoNoising");
                ui.add_enabled_ui(nm.is_some() || s.deco, |ui| ui.checkbox(&mut s.deco, "")).response.on_disabled_hover_text("Needs a pixel size");
                ui.end_row();
                if s.deco {
                    ui.label("Output");
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut s.output, "denoised".to_string(), "Denoised");
                        ui.radio_value(&mut s.output, "deconvolved".to_string(), "Deconvolved");
                    });
                    ui.end_row();
                }
            });
            egui::CollapsingHeader::new("More").id_salt("n2v more").show(ui, |ui| {
                egui::Grid::new("n2v more grid").num_columns(2).spacing([10.0, 5.0]).show(ui, |ui| {
                    ui.label("Learning rate");
                    let speed = s.lr * 0.02;
                    ui.add(egui::DragValue::new(&mut s.lr).range(1e-6..=1e-1).speed(speed).custom_formatter(|v, _| format!("{v:.1e}")));
                    ui.end_row();
                    ui.label("Batch");
                    ui.add(egui::DragValue::new(&mut s.batch).range(1..=128));
                    ui.end_row();
                    ui.label("Crop");
                    // From the smallest crop that holds a blind pixel with its margin.
                    let least = (2 * (s.spacing + s.jitter) + 1).div_ceil(32).max(2);
                    let mut c = s.crop / 32;
                    ui.add(egui::DragValue::new(&mut c).range(least..=32).custom_formatter(|v, _| format!("{} px", v as u32 * 32)).custom_parser(|t| t.trim_end_matches("px").trim().parse::<f64>().ok().map(|v| (v / 32.0).round())));
                    s.crop = c * 32;
                    ui.end_row();
                    ui.label("Seed");
                    ui.add(egui::DragValue::new(&mut s.seed));
                    ui.end_row();
                    ui.label("Hold out");
                    let mut pc = s.holdout * 100.0;
                    ui.add(egui::DragValue::new(&mut pc).range(0.0..=40.0).speed(0.5).suffix(" %"));
                    s.holdout = pc / 100.0;
                    ui.end_row();
                    if s.deco {
                        ui.label("Base width");
                        ui.add(egui::DragValue::new(&mut s.base_nm).range(0.001..=10.0).speed(0.001).suffix(" nm"));
                        ui.end_row();
                        ui.label("Target width");
                        ui.add(egui::DragValue::new(&mut s.target_nm).range(0.0..=10.0).speed(0.001).suffix(" nm"));
                        ui.end_row();
                        ui.label("Learn widths");
                        ui.checkbox(&mut s.learn_widths, "");
                        ui.end_row();
                        if s.learn_widths {
                            ui.label("Widths rate");
                            let speed = s.widths_lr * 0.02;
                            ui.add(egui::DragValue::new(&mut s.widths_lr).range(1e-5..=1.0).speed(speed).custom_formatter(|v, _| format!("{v:.1e}")));
                            ui.end_row();
                        }
                    }
                    ui.label("Average flips");
                    ui.checkbox(&mut s.average_flips, "").on_hover_text("4× slower");
                    ui.end_row();
                    ui.label("Update every");
                    ui.add(egui::DragValue::new(&mut s.update_seconds).range(0.2..=30.0).speed(0.1).suffix(" s"));
                    ui.end_row();
                });
            });
            if ticked > 0 {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Train on");
                    ui.radio_value(&mut u.train_on, TrainOn::Shown, "This image");
                    ui.radio_value(&mut u.train_on, TrainOn::Ticked, format!("Ticked ({ticked})")).on_hover_text("One model from all of them");
                });
            }
            if nframes > 1 && u.train_on == TrainOn::Shown {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Frames");
                    ui.radio_value(&mut u.frames, Frames::This, "This");
                    ui.radio_value(&mut u.frames, Frames::All, format!("All {nframes}"));
                    ui.radio_value(&mut u.frames, Frames::Range, "From");
                });
                if u.frames == Frames::Range {
                    ui.horizontal(|ui| {
                        let last = nframes - 1;
                        let mut a = u.range[0] + 1;
                        let mut b = u.range[1].max(u.range[0]) + 1;
                        ui.add(egui::DragValue::new(&mut a).range(1..=last + 1));
                        ui.label("to");
                        ui.add(egui::DragValue::new(&mut b).range(1..=last + 1));
                        u.range = [a.min(b) - 1, a.max(b) - 1];
                    });
                }
            }
        });

        if let Some(st) = state {
            if !st.losses.is_empty() {
                ui.add_space(6.0);
                crate::filter_tools::tool_plots::chart(ui, &p, &loss_chart(st));
                let mut facts = Vec::new();
                if let Some(l) = st.heldout.last() {
                    facts.push(format!("held-out {:.4}", l.1));
                }
                if let Some(w) = st.widths {
                    facts.push(format!("widths {:.3} × {:.3} nm", w[0], w[1]));
                }
                if !facts.is_empty() {
                    ui.label(RichText::new(facts.join("  ·  ")).size(11.0).color(p.text2));
                }
            }
        }

        ui.add_space(8.0);
        ui.separator();
        let has_weights = self.n2v.trained || self.n2v.loaded.is_some();
        let idle = !training && self.n2v.busy.is_none();
        // Many images: the model applied to the ticked files through Batch, or each file (or
        // frame) trained on by itself.
        let series = nframes > 1;
        if ticked > 0 || series {
            ui.horizontal(|ui| {
                if ticked > 0 {
                    let r = ui.add_enabled(idle && has_weights, egui::Button::new(format!("Apply to ticked ({ticked})…")));
                    let r = r.on_hover_text("Use as filter, then File › Batch").on_disabled_hover_text("Train a model, or load one, first");
                    if r.clicked() {
                        self.n2v.then_batch = true;
                        self.n2v_for_filter();
                    }
                }
                if ui.add_enabled(!training && self.n2v.busy.is_none(), egui::Button::new("Each on its own…")).on_hover_text("Train on each file or frame by itself, and save each result").clicked() {
                    self.open_n2v_each(ui.ctx());
                }
            });
        } else {
            ui.label(RichText::new("Tick files in the browser (T) to train on several or apply to many").size(11.0).color(p.text3));
        }
        if let Some((name, meta)) = &self.n2v.loaded {
            let steps = meta["steps_done"].as_u64().unwrap_or(0);
            ui.label(RichText::new(format!("Model: {name} · {steps} steps")).size(11.0).color(p.text2));
            if let Some(note) = meta["nm"].as_f64().zip(nm).and_then(|(a, b)| fsb_engine::n2v::filter::scale_note(a, b)) {
                ui.label(RichText::new(note).size(11.0).color(p.warn));
            }
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(idle && has_weights, egui::Button::new("Save model…")).clicked() {
                self.n2v_save_model();
            }
            if ui.add_enabled(idle, egui::Button::new("Load model…")).clicked() {
                self.n2v_load_model(ui.ctx());
            }
        });
    }

    /// Train (Stop while training) and Use as filter, big at the foot of the panel, with how the
    /// run is going above them. Laid out from the bottom up.
    fn n2v_actions(&mut self, ui: &mut egui::Ui, state: Option<&State>) {
        let p = self.pal;
        let info = self.n2v_shown().map(|(s, _)| ImageInfo::of(&s));
        let nm = info.as_ref().and_then(|i| i.nm_per_px());
        let queue = self.n2v.each.running();
        let training = state.is_some_and(|st| st.training);
        let idle = !training && self.n2v.busy.is_none() && !queue;
        let has_weights = self.n2v.trained || self.n2v.loaded.is_some();
        let problem = match &info {
            _ if queue => Some("Each on its own is running".to_string()),
            None => Some(match &self.n2v.input {
                Input::Working(..) => "Working out the image…".to_string(),
                Input::Failed(_, e) => e.clone(),
                _ => "No image to train on".to_string(),
            }),
            Some(i) => self.n2v.settings.problem(nm, i.w, i.h),
        };
        let w = ui.available_width();
        let big = |text: &str, fill: Color32, width: f32| egui::Button::new(RichText::new(text).size(15.0).strong().color(Color32::WHITE)).fill(fill).min_size(Vec2::new(width, BIG_H));
        let note = |ui: &mut egui::Ui, text: &str, colour: Color32| {
            ui.add(egui::Label::new(RichText::new(text).size(11.0).color(colour)).wrap());
        };

        // From the bottom: what the last action did, Use as filter, Train, then the run.
        if let Some((m, bad)) = &self.n2v.message {
            note(ui, m, if *bad { p.warn } else { p.text2 });
        }
        // Only once it has taken a moment, so that a quick one doesn't flash.
        if let Some((what, _, since)) = &self.n2v.busy {
            if since.elapsed() > Duration::from_millis(300) {
                note(ui, what, p.text2);
            }
        }
        let wait = if has_weights { "Wait until training ends" } else { "Train a model, or load one, first" };
        let for_box = self.n2v_box_here();
        let r = ui.add_enabled(idle && has_weights, big(if for_box.is_some() { "Use model" } else { "Use as filter" }, p.accent, w));
        if r.on_disabled_hover_text(wait).clicked() {
            self.n2v.then_batch = false;
            self.n2v_for_filter();
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if training && !queue {
                if ui.add(big("Stop", p.err, w)).clicked() {
                    self.n2v_stop();
                }
                return;
            }
            let from_model = self.n2v.loaded.is_some() && !self.n2v.trained;
            let can_continue = self.n2v.trained;
            let wide = if can_continue { w - CONTINUE_W - ui.spacing().item_spacing.x } else { w };
            let ok = problem.is_none() && self.n2v.busy.is_none();
            let why = problem.clone().unwrap_or_else(|| "Busy".into());
            let r = ui.add_enabled(ok, big(if from_model { "Train from model" } else { "Train" }, p.accent, wide));
            if r.on_disabled_hover_text(&why).clicked() {
                self.n2v_train(ui.ctx(), if from_model { From::Model } else { From::Scratch });
            }
            if can_continue {
                let r = ui.add_enabled(ok, egui::Button::new(RichText::new("Continue").size(13.0)).min_size(Vec2::new(CONTINUE_W, BIG_H)));
                if r.on_hover_text("Train Steps more").on_disabled_hover_text(&why).clicked() {
                    self.n2v_train(ui.ctx(), From::Current);
                }
            }
        });
        ui.add_space(4.0);
        // Before Train: how long it should take here, from earlier runs.
        if !training {
            if let Some(t) = state.and_then(|st| estimate(&self.n2v.times, st.device.as_deref()?, st.precision.as_deref(), &self.n2v.settings)) {
                note(ui, &format!("About {}", secs(t)), p.text2);
            }
        }
        if let Some(pr) = problem.as_ref().filter(|_| !training) {
            note(ui, pr, p.warn);
        }
        if let Some(e) = &self.n2v.problem {
            note(ui, e, p.warn);
        }
        if let Some(st) = state {
            if let Some(e) = &st.error {
                note(ui, e, p.err);
            }
            for n in st.notes.iter().rev() {
                note(ui, n, p.warn);
            }
            if st.training || st.finished.is_some() {
                let frac = if st.steps > 0 { st.step as f32 / st.steps as f32 } else { 0.0 };
                let text = match (st.training, st.finished) {
                    (true, _) if st.step == 0 => "Starting…".to_string(),
                    (true, _) => match st.seconds_left() {
                        Some(t) => format!("{}/{} · {} left", st.step, st.steps, secs(t)),
                        None => format!("{}/{}", st.step, st.steps),
                    },
                    (false, Some((n, true))) => format!("Stopped at step {n}"),
                    (false, Some((n, false))) => format!("Done: {n} steps"),
                    _ => String::new(),
                };
                ui.add(egui::ProgressBar::new(frac).desired_width(w).desired_height(14.0).text(RichText::new(text).size(11.0)));
            }
        }
        ui.add_space(4.0);
        ui.separator();
    }

    /// Ask the trainer to stop, from a thread: the frames for the run may still be on their way,
    /// and the message waits behind them.
    fn n2v_stop(&self) {
        if let Some(s) = self.n2v.session.clone() {
            std::thread::spawn(move || {
                let _ = s.stop();
            });
        }
    }

    fn n2v_train(&mut self, ctx: &egui::Context, from: From) {
        let Some((s, f)) = self.n2v_shown() else { return };
        let session = match self.n2v.session(ctx) {
            Ok(x) => x,
            Err(e) => {
                self.n2v.problem = Some(e);
                return;
            }
        };
        self.n2v.problem = None;
        self.n2v.message = None;
        let files = self.ticked_files();
        if self.n2v.train_on == TrainOn::Ticked && !files.is_empty() {
            // The ticked files' own images, whatever is wired into the filter.
            let Some((file, _)) = self.n2v_shown_file() else { return };
            self.n2v_train_set(file, files, session, from);
            return;
        }
        let (w, h) = (s.meta.w, s.meta.h);
        let nm = ImageInfo::of(&s).nm_per_px();
        let list: Vec<usize> = match self.n2v.frames {
            _ if s.nframes == 1 => vec![0],
            Frames::This => vec![f],
            Frames::All => (0..s.nframes).collect(),
            Frames::Range => (self.n2v.range[0].min(s.nframes - 1)..=self.n2v.range[1].min(s.nframes - 1)).collect(),
        };
        let show = list.iter().position(|&i| i == f).unwrap_or(0);
        let shown_frame = list[show];
        let region = (w * h > WHOLE_LIVE).then(|| self.n2v.region_sent).flatten();
        let name = s.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let of = Of { key: s.key, channel: s.channel, version: s.version, shown: shown_frame, w };
        if self.n2v.of.as_ref() != Some(&of) || self.n2v.live.len() != w * h {
            self.n2v.live = Arc::new(vec![f32::NAN; w * h]);
            self.n2v.tex_live = None;
        }
        self.n2v.of = Some(of);
        self.n2v.live_done = false;
        self.n2v.run_frames = list.clone();
        // The frames go from a thread: a long series takes a while to pass to the trainer.
        let settings = self.n2v.settings.clone();
        let t = Task::spawn(crate::repaint(&self.ctx), move |_| {
            let frames: Vec<Frame> = list.iter().map(|&i| Frame { w, h, nm, data: &s.data[i * w * h..(i + 1) * w * h] }).collect();
            Some(Done::Sent(session.train(&settings, &frames, show, region, from, &name).map(|_| None)))
        });
        self.n2v.busy = Some(("Starting…", t, Instant::now()));
    }

    /// Train once on the ticked files together: a few frames of each (`queue::set_frames`). The
    /// live image is of the image shown when it is one of them.
    fn n2v_train_set(&mut self, s: Arc<Loaded>, files: Vec<PathBuf>, session: Arc<Session>, from: From) {
        let (w, h) = (s.meta.w, s.meta.h);
        let in_set = files.contains(&s.path);
        if in_set {
            let of = Of { key: s.key, channel: s.channel, version: s.version, shown: 0, w };
            if self.n2v.of.as_ref() != Some(&of) || self.n2v.live.len() != w * h {
                self.n2v.live = Arc::new(vec![f32::NAN; w * h]);
                self.n2v.tex_live = None;
            }
            self.n2v.of = Some(of);
        } else {
            self.n2v.forget_live();
        }
        self.n2v.live_done = false;
        self.n2v.run_frames.clear();
        let settings = self.n2v.settings.clone();
        let name = self.shown_channel_name();
        let shown_path = s.path.clone();
        let t = Task::spawn(crate::repaint(&self.ctx), move |_| {
            let sent = fsb_engine::n2v::queue::set_frames(&files, &|p| fsb_engine::loader::channel_named(p, name.as_deref()), &settings).and_then(|(set, left_out)| {
                let show = set.iter().position(|f| f.file == shown_path).map_or(0, |i| set[..i].iter().map(|f| f.n).sum());
                let frames: Vec<Frame> = set.iter().flat_map(|f| f.frames()).collect();
                let source = format!("{} files", set.len());
                session.train(&settings, &frames, show, None, from, &source)?;
                Ok((!left_out.is_empty()).then(|| format!("Left out: {}", left_out.iter().map(|(n, e)| format!("{n} ({e})")).collect::<Vec<_>>().join(", "))))
            });
            Some(Done::Sent(sent))
        });
        self.n2v.busy = Some(("Reading the ticked files…", t, Instant::now()));
    }

    fn n2v_save_model(&mut self) {
        let Some(session) = self.n2v.session.clone() else { return };
        let stem = self.shown.as_ref().and_then(|s| s.path.file_stem().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "model".into());
        let dir = self.shown.as_ref().and_then(|s| s.path.parent().map(|d| d.to_path_buf()));
        let mut d = rfd::AsyncFileDialog::new().set_file_name(format!("{stem}_n2v.safetensors")).add_filter("Noise2Void model", &["safetensors"]);
        if let Some(dir) = dir {
            d = d.set_directory(dir);
        }
        let t = crate::jobs::ask_then(&self.ctx, d.save_file(), move |path, _| {
            let path = path?;
            // Written beside it and moved into place, so a full disk or a lost connection never
            // leaves part of a model where a good one was. The dialog asked about replacing.
            let saved = session.save(None).and_then(|b| b.ok_or_else(|| "The trainer sent no model".to_string())).and_then(|b| {
                fsb_save::safe::write_atomic(&path, fsb_save::IfExists::Replace, |w| {
                    w.write_all(&b)?;
                    Ok(())
                })
                .map_err(|e| e.to_string())?;
                Ok((path.clone(), n2v::filter::number_of(&b)))
            });
            Some(Done::Saved(saved))
        });
        self.n2v.busy = Some(("Saving the model…", t, Instant::now()));
    }

    fn n2v_load_model(&mut self, ctx: &egui::Context) {
        let session = match self.n2v.session(ctx) {
            Ok(x) => x,
            Err(e) => {
                self.n2v.problem = Some(e);
                return;
            }
        };
        let dialog = rfd::AsyncFileDialog::new().add_filter("Noise2Void model", &["safetensors"]).pick_file();
        let shown = self.n2v_shown();
        let cancel = self.n2v.cancel.clone();
        let t = crate::jobs::ask_then(&self.ctx, dialog, move |path, cx| {
            let path = path?;
            let got = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display())).and_then(|bytes| session.load(Err(&bytes)).map(|meta| (path.clone(), bytes, meta)));
            // Show what it does to the image on screen straight away.
            let preview = match (&got, shown) {
                (Ok(_), Some((s, f))) => Some(Task::spawn(cx.waker(), move |_| {
                    let (w, h) = (s.meta.w, s.meta.h);
                    let nm = ImageInfo::of(&s).nm_per_px();
                    let frame = Frame { w, h, nm, data: &s.data[f * w * h..(f + 1) * w * h] };
                    let of = Of { key: s.key, channel: s.channel, version: s.version, shown: f, w };
                    Some(Done::Preview(of, session.denoise(&frame, None, None, &|| cancel.load(Ordering::Relaxed))))
                })),
                _ => None,
            };
            Some(Done::Loaded(got, preview))
        });
        self.n2v.busy = Some(("Loading the model…", t, Instant::now()));
    }

    fn n2v_for_filter(&mut self) {
        let Some(session) = self.n2v.session.clone() else { return };
        let t = Task::spawn(crate::repaint(&self.ctx), move |_| {
            let got = session.save(None).and_then(|b| {
                let b = b.ok_or("The trainer sent no model")?;
                let meta = n2v::model_meta(&b).ok_or("The trainer's model has no header")?;
                Ok((b, meta))
            });
            Some(Done::ForFilter(got))
        });
        self.n2v.busy = Some(("Adding the filter…", t, Instant::now()));
    }

    fn n2v_done(&mut self, d: Done) {
        let u = &mut self.n2v;
        match d {
            Done::Loaded(Ok((path, bytes, meta)), _) => {
                n2v::filter::set_file(n2v::filter::number_of(&bytes), path.clone());
                if let Ok(s) = serde_json::from_value::<Settings>(meta["settings"].clone()) {
                    u.settings = s;
                }
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                u.loaded = Some((name, meta));
                u.trained = false;
                u.message = None;
            }
            Done::Loaded(Err(e), _) | Done::Saved(Err(e)) | Done::ForFilter(Err(e)) => u.message = Some((e, true)),
            Done::Saved(Ok((path, number))) => {
                n2v::filter::set_file(number, path.clone());
                u.message = Some((format!("Saved {}", path.display()), false));
            }
            Done::Preview(of, Ok(v)) => {
                u.of = Some(of);
                u.live = Arc::new(v);
                u.live_step = u.loaded.as_ref().and_then(|l| l.1["steps_done"].as_u64()).unwrap_or(0) as u32;
                u.live_done = true;
                u.live_dirty = None;
                u.tex_live = None;
            }
            Done::Preview(_, Err(e)) => u.message = Some((e, true)),
            Done::Sent(Ok(None)) => {}
            Done::Sent(Ok(Some(note))) => u.message = Some((note, false)),
            Done::Sent(Err(e)) => u.problem = Some(e),
            Done::ForFilter(Ok((bytes, meta))) => {
                let name = match &u.loaded {
                    Some((n, _)) if !u.trained => n.clone(),
                    _ => meta["source"].as_str().map(|s| format!("trained on {s}")).unwrap_or_else(|| "model".into()),
                };
                let model = Model::new(name, bytes, meta);
                // As the view showed it: its Average flips and Output.
                let set = [
                    (n2v::filter::FLIPS, fsb_engine::filters::Value::Choice(usize::from(u.settings.average_flips))),
                    (n2v::filter::OUTPUT, fsb_engine::filters::Value::Choice(usize::from(u.settings.output == "deconvolved"))),
                ];
                let done = match self.n2v_box_here() {
                    Some((file, id)) => {
                        self.layers.set_box_def(file, id.0, Arc::new(FilterBox(Arc::new(Noise2Void::with(model)))), &set);
                        true
                    }
                    None => self.use_model_filter(Arc::new(Noise2Void::with(model)), &set),
                };
                if done {
                    self.n2v.open = false;
                    if std::mem::take(&mut self.n2v.then_batch) {
                        self.open_batch();
                    }
                } else {
                    self.n2v.message = Some(("No image for the filter: select one, then Use as filter again".into(), true));
                }
            }
        }
    }
}

fn save_presets(mine: &[Preset]) -> Option<(String, bool)> {
    let Some(path) = presets_file() else { return Some(("No settings folder for presets".into(), true)) };
    match n2v::write_presets(&path, mine) {
        Ok(()) => None,
        Err(e) => Some((e, true)),
    }
}

pub(crate) fn secs(t: f64) -> String {
    if t < 90.0 { format!("{t:.0} s") } else { format!("{:.0} min", t / 60.0) }
}

/// The losses as a chart: the training loss smoothed over 10 steps, and the held-out loss.
fn loss_chart(st: &fsb_engine::n2v::client::State) -> Chart {
    let mut train = Vec::with_capacity(st.losses.len() / 10 + 1);
    for c in st.losses.chunks(10) {
        let x = c.last().unwrap().0 as f32;
        let y = c.iter().map(|q| q.1).sum::<f32>() / c.len() as f32;
        if y.is_finite() {
            train.push([x, y]);
        }
    }
    let held: Vec<[f32; 2]> = st.heldout.iter().map(|q| [q.0 as f32, q.1]).filter(|q| q[1].is_finite()).collect();
    let mut series = vec![Series { name: "Training".into(), points: train }];
    if !held.is_empty() {
        series.push(Series { name: "Held out".into(), points: held });
    }
    Chart { title: "Loss".into(), x_label: "Step".into(), y_label: "Loss".into(), series }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_estimate_comes_from_this_computer_s_runs() {
        let s = Settings::default();
        let mut times = std::collections::HashMap::new();
        assert_eq!(estimate(&times, "RTX 5090", Some("bfloat16"), &s), None);
        times.insert(time_key("RTX 5090", Some("bfloat16"), &s), 0.028);
        let same = estimate(&times, "RTX 5090", Some("bfloat16"), &s).unwrap();
        assert!((same - (2.0 + 0.028 * s.steps as f64)).abs() < 1e-9);
        // Half the batch: half the work a step, from the nearest run.
        let half = Settings { batch: s.batch / 2, ..s.clone() };
        let t = estimate(&times, "RTX 5090", Some("bfloat16"), &half).unwrap();
        assert!((t - (2.0 + 0.014 * s.steps as f64)).abs() < 1e-6);
        // Another computer's runs don't count.
        assert_eq!(estimate(&times, "CPU", Some("float32"), &s), None);
    }
}
