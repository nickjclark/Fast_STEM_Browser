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
use fsb_engine::graph::BoxId;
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

use super::around::{Around, Event};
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

impl N2vUi {
    /// Opens the view: from the menu, or for the filter `for_box` (file, box) of the graph, whose
    /// large button then puts the model on that filter.
    pub(crate) fn open_for(&mut self, for_box: Option<(u64, BoxId)>) {
        self.open = true;
        self.addon.look_again();
        self.message = None;
        self.for_box = for_box;
        self.input = Input::File;
    }

    /// Before the view is drawn: what is wired into the filter, what the trainer sent, and what
    /// finished off the window's thread.
    pub(crate) fn step(&mut self, a: &Around) -> Vec<Event> {
        let mut events = Vec::new();
        self.input_step(a);
        self.take_images();
        if let Some(d) = self.take_done() {
            events = self.done(d, a);
        }
        let state = self.session.as_ref().map(|s| s.state());
        // Weights count as trained once a run has done a step; a run that failed at the start
        // leaves the trainer's earlier weights.
        if let Some(st) = state.as_ref().filter(|st| st.runs != self.runs_seen) {
            self.runs_seen = st.runs;
            if st.finished.is_some_and(|f| f.0 > 0) {
                self.trained = true;
            }
            // A run of 20 steps or more: how long its steps took, under the settings it ran with,
            // for next time.
            if let (Some(t), Some(dev), Some((n, _)), Some(ran)) = (st.per_step, &st.device, st.finished, &st.ran_with) {
                if n >= 20 {
                    self.times.insert(time_key(dev, st.precision.as_deref(), ran), t);
                    if let Some(p) = times_file() {
                        if let Ok(j) = serde_json::to_string_pretty(&self.times) {
                            let _ = std::fs::write(p, j);
                        }
                    }
                }
            }
        }
        events
    }

    /// The view, in the image area.
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, a: &Around) {
        let all = ui.max_rect();
        let panel = Rect::from_min_max(Pos2::new(all.right() - PANEL_W, all.top()), all.max);
        let image = Rect::from_min_max(all.min, Pos2::new(panel.left(), all.bottom()));
        let state = self.session.as_ref().map(|s| s.state());
        self.image(ui, image, a);
        // Train and Use as filter stay at the foot of the panel; the settings scroll above them.
        let inner = panel.shrink2(Vec2::new(10.0, 8.0));
        let mut top = inner.bottom();
        if self.addon.ready() && !self.addon.installing() {
            let layout = egui::Layout::bottom_up(egui::Align::Min);
            top = ui.scope_builder(UiBuilder::new().max_rect(inner).layout(layout), |ui| self.actions(ui, state.as_ref(), a)).response.rect.top() - 4.0;
        }
        let above = Rect::from_min_max(inner.min, Pos2::new(inner.right(), top.max(inner.top())));
        ui.scope_builder(UiBuilder::new().max_rect(above), |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.panel(ui, state.as_ref(), a));
        });
        if state.as_ref().is_some_and(|st| st.training) || self.busy.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(250));
        }
    }

    /// The filter the view was opened for, when it is in the graph of the file on screen.
    fn box_here(&self, a: &Around) -> Option<(u64, BoxId)> {
        let (file, id) = self.for_box?;
        let on_screen = a.shown.as_ref().is_some_and(|s| s.key == file);
        (on_screen && a.layers.box_row(file, id.0).is_some()).then_some((file, id))
    }

    /// What is wired into the filter the view was opened for, worked out when it is not the
    /// file's own channel: the image the view shows and trains on.
    fn input_step(&mut self, a: &Around) {
        let Some((file, id)) = self.box_here(a) else {
            self.input = Input::File;
            return;
        };
        let Some((base, _)) = a.shown_file.clone() else { return };
        match a.layers.feed_of(file, id) {
            Feed::Own => self.input = Input::File,
            Feed::Nothing => self.input = Input::Nothing,
            Feed::Wired(w) => {
                let key = (id, w.name);
                if self.input.key() != Some(key) {
                    let t = Task::spawn(crate::repaint(a.ctx), move |cx| {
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
                    self.input = Input::Working(key, t);
                }
                if let Input::Working(k, t) = &mut self.input {
                    let k = *k;
                    match t.poll() {
                        Poll::Running => {}
                        Poll::Done(Ok(l)) => self.input = Input::Ready(k, l),
                        Poll::Done(Err(e)) => self.input = Input::Failed(k, e),
                        Poll::Lost => self.input = Input::Failed(k, "No image".into()),
                    }
                }
            }
        }
    }

    /// The image the view is of: the file's own, or what is wired into the filter it was opened for.
    pub(crate) fn shown(&self, a: &Around) -> Option<(Arc<Loaded>, usize)> {
        match &self.input {
            Input::File => a.shown_file.clone(),
            Input::Ready(_, l) => {
                a.shown_file.as_ref()?;
                Some((l.clone(), a.frame.min(l.nframes.saturating_sub(1))))
            }
            _ => None,
        }
    }

    fn for_filter(&mut self, a: &Around) {
        let Some(session) = self.session.clone() else { return };
        let t = Task::spawn(crate::repaint(a.ctx), move |_| {
            let got = session.save(None).and_then(|b| {
                let b = b.ok_or("The trainer sent no model")?;
                let meta = n2v::model_meta(&b).ok_or("The trainer's model has no header")?;
                Ok((b, meta))
            });
            Some(Done::ForFilter(got))
        });
        self.busy = Some(("Adding the filter…", t, Instant::now()));
    }

    /// The model's filter is on the image (or on the box the view was opened for): the view closes,
    /// and Batch opens when it was Apply to ticked. Not when there is no image to put it on.
    pub(crate) fn added(&mut self, done: bool) -> Vec<Event> {
        if done {
            self.open = false;
            if std::mem::take(&mut self.then_batch) {
                return vec![Event::OpenBatch];
            }
        } else {
            self.message = Some(("No image for the filter: select one, then Use as filter again".into(), true));
        }
        Vec::new()
    }
}

pub(crate) fn secs(t: f64) -> String {
    if t < 90.0 { format!("{t:.0} s") } else { format!("{:.0} min", t / 60.0) }
}

mod panel;
mod train;
use train::*;
