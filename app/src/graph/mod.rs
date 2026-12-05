//! The Layers section of the inspector, and what connects it to the image view. The stack and
//! all image work live in `fsb_engine::filters`; this file only draws controls and shows results.

use std::sync::Arc;

use fsb_engine::graph::{BoxId, Boxes, DEFAULT_BUDGET, Engine, OutRef, RunStatus};
use fsb_engine::filters::fft_view::Pixels;
use fsb_engine::filters::video::{self, Video};
use fsb_engine::filters::{Filter, ImageInfo, Layer, LayerView, OpensOn, Plane, Registry, ViewKind};
use fsb_engine::loader::Loaded;
use eframe::egui::{self, Color32, Pos2, Stroke};

use crate::picture::compare::{Compare, Probe, Shows, ViewMode, Which, probe_for_level};
use crate::{Args, picture::view};

pub(crate) mod around;
mod canvas;
pub(crate) mod glue;
pub(crate) mod asking;
pub(crate) mod follow;
pub(crate) mod box_run;
mod box_settings;
mod controls;
pub(crate) use controls::LOG_FROM_ZERO;
pub(crate) mod filter_ui;
mod add_menu;
mod book;
mod second;
mod graph_face;
mod pair;
mod pick;
mod recipes;
mod results;
mod runs;
pub(crate) mod rows;
mod scan_view;
mod section;
mod settings;
mod step;
pub(crate) mod places;
pub(crate) mod feed;
pub(crate) mod saved;
pub(crate) mod layer_views;
mod link;

use asking::{Asking, Source};

/// Which of a layer's settings to draw.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Show {
    /// Everything, in the layer's row: a filter with no settings bar.
    All,
    /// The one or two in the layer's row; the rest are in the settings bar.
    Main,
    /// The rest, in the settings bar under the main view, side by side.
    Bar,
}

/// What was done to a setting this frame: its value changed, it is being dragged, or it was let
/// go (a click is let go at once). Every control returns one, and `|=` adds them up.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Touched {
    pub changed: bool,
    pub dragging: bool,
    pub released: bool,
}

impl Touched {
    /// A value set in one go, as by a click: changed and let go.
    pub(crate) const SET: Touched = Touched { changed: true, dragging: false, released: true };
}

impl std::ops::BitOrAssign for Touched {
    fn bitor_assign(&mut self, o: Touched) {
        self.changed |= o.changed;
        self.dragging |= o.dragging;
        self.released |= o.released;
    }
}

/// Width of each setting in the settings bar.
const BAR_CELL: f32 = 230.0;
/// The settings bar's plots are no wider than this.
const BAR_PLOT: f32 = 620.0;

/// The canvas is never shorter than this.
pub(crate) const CANVAS_MIN: f32 = 240.0;
/// A box's size (`Node::size`) when it is opened out to hold its settings.
pub(crate) const OPEN: u8 = 2;

/// The number of the main window's frame: what the canvas and the browser date what they saw by,
/// the same in either window.
pub(crate) fn frame_nr(ctx: &egui::Context) -> u64 {
    ctx.cumulative_frame_nr_for(egui::ViewportId::ROOT)
}

/// The Original row at the bottom of the list: the file's own image. Layer ids start at 1.
pub const ORIGINAL: u64 = 0;

/// Marks results so their GPU copies are never confused with images from files.
const RESULT_BIT: u64 = 1 << 63;

/// The latest quick result, drawn over the image.
struct Preview {
    plane: Plane,
    rect: [usize; 4],
    step: usize,
    version: u64,
    stats: Stats,
}

/// A finished frame of a video, on screen.
struct VideoFrame {
    frame: usize,
    data: Arc<Vec<f32>>,
    version: u64,
    /// A smaller copy to draw, if the frame is over the graphics card's texture limit.
    reduced: Option<ReducedFrame>,
}

pub(crate) struct ReducedFrame {
    pub(crate) data: Arc<Vec<f32>>,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) step: usize,
}

/// Values behind the contrast limits and the histogram.
#[derive(Clone)]
pub struct Stats {
    pub sorted: Arc<Vec<f32>>,
    pub hist: Arc<Vec<u32>>,
    pub hist_range: (f32, f32),
}

impl Stats {
    pub fn percentile(&self, p: f64) -> f32 {
        fsb_engine::contrast::percentile(&self.sorted, p)
    }
    /// The percentile of a value.
    pub fn percent_of(&self, v: f32) -> f32 {
        if self.sorted.len() < 2 {
            return 0.0;
        }
        let i = self.sorted.partition_point(|x| *x < v).min(self.sorted.len() - 1);
        100.0 * i as f32 / (self.sorted.len() - 1) as f32
    }
    fn of(l: &Loaded) -> Self {
        Stats { sorted: Arc::new(l.sorted.clone()), hist: Arc::new(l.hist.clone()), hist_range: l.hist_range }
    }
}

/// The filters panel. Its state is in four parts, each in its own file: `book` (each file's
/// recipe), `link` (what was asked of the engine and what came back), `pick` (the selection and
/// the canvas) and `runs` (a video's background run, boxes that run on Run).
pub struct LayerPanel {
    /// Each file's recipe and what is kept with it, and what to put on the first image (`book.rs`).
    pub(crate) book: book::Book,
    /// What was asked of the engine and what came back (`link.rs`).
    pub(crate) link: link::Link,
    /// What is selected, and how the canvas stands (`pick.rs`).
    pub(crate) pick: pick::Pick,
    /// A video's background run, boxes that run on Run, guesses awaited (`runs.rs`).
    pub(crate) runs: runs::Runs,
    /// The image the panel works on: the frame on screen of the file's channel on screen.
    pub(crate) source: Option<Arc<Source>>,
    /// `source` still holds the pixels of an earlier frame: rebuilt when they are needed.
    pub(crate) source_stale: bool,
    /// Works out what is asked of a file's recipe, in the background.
    pub engine: Engine,
    /// Gives heavy jobs their turns, one at a time: runs, a Batch, an export.
    pub queue: Arc<fsb_engine::lanes::Queue>,
    pub reg: Registry,
    /// Every box the Add menu on the canvas offers: the filters, then the boxes that join.
    pub boxes: Boxes,
    /// What the selected layer adds outside its settings (`layer_tools.rs`).
    pub(crate) extras: crate::filter_tools::layer_tools::LayerTools,
    /// Filters > Keep filters when changing image.
    pub follow: follow::Follow,
    /// What the panel asks of the rest of the window, done by `glue.rs` after each call.
    pub(crate) events: Vec<around::Event>,
}

impl LayerPanel {
    pub fn new(ctx: &egui::Context, args: &Args) -> Self {
        let c = ctx.clone();
        let c2 = ctx.clone();
        // At most half the cores, so the window and everything else stay responsive.
        let cores = fsb_engine::lanes::cores();
        let queue = fsb_engine::lanes::Queue::new();
        LayerPanel {
            book: book::Book::new(args),
            link: Default::default(),
            pick: pick::Pick::new(args),
            runs: runs::Runs::new(Video::with_queue((cores / 2).max(1), video::default_budget(), queue.clone(), Box::new(move || c2.request_repaint()))),
            source: None,
            source_stale: false,
            engine: Engine::with_queue(DEFAULT_BUDGET, None, queue.clone(), Box::new(move || c.request_repaint())),
            queue,
            reg: Registry::builtin(),
            boxes: Boxes::builtin(),
            extras: Default::default(),
            follow: follow::Follow::new(),
            events: Vec::new(),
        }
    }

    /// What is known about the image the layers work on.
    pub fn source_info(&self) -> Option<ImageInfo> {
        self.source.as_ref().map(|s| s.info.clone())
    }

    /// The one selected layer.
    pub fn selected_one(&self) -> Option<u64> {
        self.pick.solo()
    }

    /// Brings a box's tool beside the picture (or puts it away with None). Until another box or
    /// row is clicked.
    pub(crate) fn set_edit(&mut self, id: Option<u64>) {
        self.pick.edit = id;
        self.link.dirty = true;
    }

    /// Layer `id`'s row has its settings open in the list, which is its box opened out on the canvas.
    pub fn row_open(&self, id: u64) -> bool {
        self.source.as_ref().is_some_and(|s| self.book.is_open(s.id.0, id))
    }

    /// Opens the box of the image on screen out.
    fn open_here(&mut self, id: u64) {
        if let Some(file) = self.source.as_ref().map(|s| s.id.0) {
            self.book.set_open(file, id, true);
        }
    }

    /// Select one layer and open its row, and nothing else a selection does: for filters added at
    /// the start and the scripted checks.
    pub(crate) fn select_quietly(&mut self, id: u64) {
        self.pick.selected = Some(id);
        self.pick.group.clear();
        self.pick.edit = None;
        self.open_here(id);
    }

    /// The selection after a click on a row: one row clicked alone opens too, even if it was
    /// selected and closed.
    fn select_clicked(&mut self, ids: Vec<u64>) {
        if let [one] = ids.as_slice() {
            self.open_here(*one);
        }
        self.set_selection(ids);
    }

    /// Select these layers: one newly selected opens its row (other open rows stay open), several
    /// show no settings bar. [`ORIGINAL`] alone shows the file's own image; it is never selected
    /// together with layers.
    pub fn set_selection(&mut self, ids: Vec<u64>) {
        let was = self.pick.original;
        self.select_ids(ids);
        // The start of a list that starts at a box is a result of its own to ask for.
        if was != self.pick.original && self.source.as_ref().and_then(|s| self.asking(s)).is_some_and(|a| a.start_apart || a.start_data) {
            self.link.dirty = true;
        }
    }

    fn select_ids(&mut self, mut ids: Vec<u64>) {
        self.pick.group.clear();
        self.pick.edit = None;
        if ids.len() > 1 {
            ids.retain(|x| *x != ORIGINAL);
        }
        let changed = ids != self.pick.selection();
        if changed {
            self.pick.before = false;
            self.unpick();
        }
        self.pick.original = ids == [ORIGINAL];
        if self.pick.original {
            self.pick.selected = None;
            self.pick.several.clear();
            // A line that starts at a 4D scan or a spectrum image shows that by itself, in its
            // own view: there is no Before picture to switch to.
            let data = self.source.as_ref().is_some_and(|s| self.start_output_name((s.id.0, s.id.1)).is_some());
            self.pick.before = !data;
            self.pick.opens = Some(ViewMode::After);
            return;
        }
        if let [one] = ids.as_slice() {
            self.pick.selected = Some(*one);
            self.pick.several.clear();
            // A layer just selected opens its row, and on the view that suits it.
            if changed {
                // On the canvas, in the panel or its own window, a click picks a box without
                // opening it out.
                if !self.graph_on_screen() {
                    self.open_here(*one);
                }
                if let Some(mode) = self.active_rows().iter().find(|l| l.id == *one).map(|l| opens_on(l.filter.as_ref())) {
                    self.pick.opens = Some(mode);
                }
            }
        } else {
            self.pick.selected = None;
            self.pick.several = ids;
        }
        if self.pick.selected.is_none() && self.pick.several.is_empty() {
            self.pick.anchor = None;
            // Back to the final image, so that nobody is left in a split.
            self.pick.opens = Some(ViewMode::After);
        }
    }

    pub fn deselect(&mut self) {
        self.set_selection(Vec::new());
    }

    /// Which two outputs of this image's graph the selection and the view `mode` ask to compare.
    fn wanted_probe(&self, file: (u64, usize), mode: ViewMode) -> Option<Probe> {
        if !self.has_list(file) {
            return None;
        }
        // Two outputs picked, or the two a Compare box reads: those, whatever the view.
        if let Some(probe) = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == file).and_then(|s| self.asking(s)).and_then(|a| self.pair_probe(&a)) {
            return Some(probe);
        }
        // The tool of a box that is not the selected one: its input on the FFT beside the picture
        // of the selection.
        if let Some(edit) = self.pick.edit.filter(|e| self.pick.solo() != Some(*e)) {
            let a = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == file).and_then(|s| self.asking(s));
            let has_pane = self.fft_beside() || self.box_at(file.0, edit).is_some_and(|o| filter_ui::of(o.filter.as_ref()).is_some_and(|x| x.edit.is_some()));
            if let Some(a) = a.filter(|_| has_pane) {
                let before = a.input_of(edit)?;
                let after = a.first_of(&self.pick.selection()).cloned().unwrap_or_else(|| a.picture().clone());
                return Some(Probe { from_file: a.is_own(&before), before, after, more: Vec::new() });
            }
        }
        // Every box on the list, a filter's or not, has the picture after it.
        let line = self.line(file);
        let sel = self.pick.selection();
        let on: Vec<bool> = line.iter().map(|l| l.on).collect();
        let selected: Vec<bool> = line.iter().map(|l| sel.contains(&l.id)).collect();
        // One selected layer may show a lower level as its Before (Patch-PCA: where its patches
        // come from). As layers, a "With" says the level its wire comes from.
        let level = match sel.as_slice() {
            [one] => self.as_layers(file).iter().find(|l| l.id == *one).and_then(|l| l.filter.before_level(&l.params)).map(|level| self.point_of_level(file, level)),
            _ => None,
        };
        // A layer worked on its input's FFT always needs its Before, even on After at the top.
        let mode = if self.fft_beside() && mode == ViewMode::After { ViewMode::Before } else { mode };
        let (before, after) = probe_for_level(&on, &selected, mode, level)?;
        let a = self.asking(self.source.as_ref().filter(|s| (s.id.0, s.id.1) == file)?)?;
        // Pictures are compared: a 4D scan or a spectrum image is no Before or After.
        let data = |o: &OutRef| a.kind_of(o).is_some_and(|kind| !matches!(kind, fsb_engine::graph::DataKind::Image | fsb_engine::graph::DataKind::Colour));
        if data(a.point(before)) || data(a.point(after)) {
            return None;
        }
        Some(Probe { before: a.point(before).clone(), after: a.point(after).clone(), from_file: a.is_own(a.point(before)), more: Vec::new() })
    }

    /// A right-click on the FFT deleted a Bragg aperture this frame.
    pub(crate) fn bragg_took_right(&self) -> bool {
        self.extras.bragg.took_right
    }

    /// The one selected layer is worked on the FFT of its input (Bragg).
    pub fn fft_beside(&self) -> bool {
        if let Some(file) = self.pick.edit.and(self.source.as_ref()).map(|s| s.id.0) {
            return self.pick.edit.and_then(|id| self.box_at(file, id)).is_some_and(|o| o.filter.fft_beside());
        }
        let Some(id) = self.pick.solo().filter(|_| self.pick.second.is_none()) else { return false };
        self.active_rows().iter().any(|l| l.id == id && l.on && l.filter.fft_beside())
    }

    /// The views of the one selected layer's own.
    pub fn layer_views(&self) -> &'static [LayerView] {
        let Some(id) = self.pick.solo().filter(|_| self.pick.second.is_none()) else { return &[] };
        self.active_rows().iter().find(|l| l.id == id).map_or(&[], |l| l.filter.views())
    }

    /// Every view on the bar for the current selection, in order.
    pub fn view_modes(&self) -> Vec<ViewMode> {
        if let Some(modes) = self.pair_modes() {
            return modes;
        }
        let kinds: Vec<ViewKind> = self.layer_views().iter().map(|v| v.kind).collect();
        ViewMode::with_layer_views(&kinds)
    }

    /// Before and After share a contrast unless a selected layer's output is another quantity.
    fn shares_contrast(&self, file: (u64, usize)) -> bool {
        let sel = self.pick.selection();
        !self.rows(file).iter().any(|l| l.on && sel.contains(&l.id) && l.filter.output_is_other_quantity(&l.params))
    }

    /// The statistics a picture of this version takes its contrast from.
    pub fn stats_for(&mut self, w: Which, image: &Arc<Loaded>, cmp: &Compare) -> Stats {
        // Until a side's result comes, the image's own, from `raw_stats` (copying its 1 MB sample
        // each time cost about 3 MB a frame in a comparison).
        let found = match w {
            Which::Final => return self.display_stats(image),
            Which::Residual | Which::Before => cmp.stats_of(w),
            Which::After | Which::Third | Which::Fourth => {
                let from = if cmp.shared { Which::Before } else { w };
                cmp.stats_of(from).or_else(|| cmp.stats_of(w))
            }
        };
        found.unwrap_or_else(|| self.image_stats(image))
    }

    /// The rows of the current image, top to bottom, ending with the Original row.
    pub fn row_order(&self) -> Vec<u64> {
        if self.source.is_none() {
            return Vec::new();
        }
        let mut rows: Vec<u64> = self.source.as_ref().map_or_else(Vec::new, |s| self.line((s.id.0, s.id.1))).iter().rev().map(|l| l.id).collect();
        rows.push(ORIGINAL);
        rows
    }

    /// What the picture shows is a result of the engine's, not the file's own image: the list's
    /// end when that is not the file's own image, or the list's start when that is selected and
    /// is a box's output.
    /// The picture is a colour one, drawn from its own bytes.
    pub fn colour_picture(&self) -> bool {
        self.link.colour.is_shown() && self.showing_result()
    }

    fn showing_result(&self) -> bool {
        let Some(a) = self.source.as_ref().and_then(|s| self.asking(s)) else { return false };
        a.lead_start || a.view_out.is_some() || (!self.pick.before && !a.is_own(a.end()))
    }

    /// How the image `w` shows is best coloured: as its filter says (`Filter::shading`). The end
    /// of the stack is the top filter that is on; After is the highest selected one.
    pub fn shading_for(&self, w: Which) -> fsb_engine::filters::Shading {
        let none = fsb_engine::filters::Shading::Image;
        let rows = self.active_rows();
        let layer = match w {
            Which::Final if self.showing_result() => rows.iter().rev().find(|l| l.on),
            Which::After => {
                let sel = self.pick.selection();
                rows.iter().rev().find(|l| l.on && sel.contains(&l.id))
            }
            _ => None,
        };
        layer.map_or(none, |l| l.filter.shading(&l.params))
    }

    /// The rows of the image the panel works on.
    fn active_rows(&self) -> Vec<recipes::Row> {
        self.source.as_ref().map_or_else(Vec::new, |s| self.rows((s.id.0, s.id.1)))
    }

    /// What is asked about the image the panel works on, if that is `raw`'s channel and it has a
    /// list.
    fn asking_for(&self, raw: &Loaded) -> Option<Arc<Asking>> {
        let src = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == (raw.key, raw.channel))?;
        self.asking(src)
    }

    /// How many switched-on filters the list of an image has: when it has none but its picture is
    /// not the file's own image (it starts at a box's output, a box that is no filter makes it, or
    /// it is of a scan or a spectrum image), that is something to work out, and counts as one.
    pub(crate) fn active_count(&self, k: (u64, usize), layers: &[Layer]) -> usize {
        let on = layers.iter().filter(|l| l.on).count();
        let work = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == k).and_then(|s| self.asking(s)).is_some_and(|a| a.start_apart || a.view_out.is_some() || !a.is_own(a.end()));
        if on == 0 && work { 1 } else { on }
    }

    /// What the picture is to show of the image the panel works on: the outputs of its graph,
    /// with the list's result if that is on screen. None if its channel has no list.
    pub fn shows(&self) -> Option<Shows> {
        let a = self.asking(self.source.as_ref()?)?;
        let end = self.showing_result().then(|| a.picture().clone());
        Some(a.shows(end))
    }

    /// The size and pixel size of the list's result of `raw` when it is on screen, else of `raw`.
    fn final_info(&self, raw: &Loaded) -> ImageInfo {
        let a = self.asking_for(raw).filter(|_| self.showing_result());
        a.and_then(|a| a.info_of(a.picture())).unwrap_or_else(|| ImageInfo::of(raw))
    }

    /// The image a layer of image `k` works on, at full size: `src`, or the result of a crop, bin
    /// or rotate below it.
    pub(crate) fn layer_input(&self, k: (u64, usize), id: u64, src: &ImageInfo) -> ImageInfo {
        let a = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == k).and_then(|s| self.asking(s));
        a.and_then(|a| a.info_of(&a.input_of(id)?)).unwrap_or_else(|| src.clone())
    }

    /// The corners of what the selected layer keeps of its input (a crop, a rotate), in its
    /// input's pixels, if it changes the size and `at`, the version on screen, is its input.
    pub fn kept_outline(&self, at: &ImageInfo) -> Option<Vec<[f64; 2]>> {
        let id = self.pick.in_hand()?;
        let a = self.asking(self.source.as_ref()?)?;
        // A row switched off has no place among the list's points.
        let out = a.points.iter().find(|o| o.node == BoxId(id))?;
        let input = a.input_of(id)?;
        let (from, to) = (a.info_of(&input)?, a.info_of(out)?);
        if !crate::picture::main_view::same_frame(&from, at) || crate::picture::main_view::same_frame(&from, &to) {
            return None;
        }
        let (w, h) = (to.w as f64, to.h as f64);
        [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].iter().map(|c| a.map(out, &input, *c)).collect()
    }

    /// A layer switched on in this stack changes the image's size or pixel size.
    fn changes_size(layers: &[Layer], src: &ImageInfo) -> bool {
        layers.iter().any(|l| l.on && l.filter.output_info(&l.params, src).is_some())
    }

    /// The image to draw underneath: the latest full result, or the original.
    pub fn base_image(&self, raw: &Arc<Loaded>) -> Arc<Loaded> {
        if self.showing_result() {
            if let Some(f) = &self.link.full {
                return f.clone();
            }
        }
        raw.clone()
    }

    /// Contrast limits and histogram of what is on screen.
    pub fn display_stats(&mut self, image: &Arc<Loaded>) -> Stats {
        if self.showing_result() {
            if self.runs.video_frame.is_some() {
                if let Some(v) = self.runs.video.stats() {
                    return Stats { sorted: v.sorted, hist: v.hist, hist_range: v.hist_range };
                }
            }
            if let Some(p) = &self.link.preview {
                return p.stats.clone();
            }
            if let (Some(_), Some(s)) = (&self.link.full, &self.link.full_stats) {
                return s.clone();
            }
        }
        self.image_stats(image)
    }

    /// The image's own statistics, made once for it.
    fn image_stats(&mut self, image: &Arc<Loaded>) -> Stats {
        // The version too: a 4D-STEM file's image changes with its detector.
        let id = (image.key, image.channel, image.version);
        if self.link.raw_stats.as_ref().is_none_or(|r| r.0 != id) {
            self.link.raw_stats = Some((id, Stats::of(image)));
        }
        self.link.raw_stats.as_ref().unwrap().1.clone()
    }

    /// The preview, placed over the image by adjusting the image's own drawing numbers.
    pub fn overlay(&self, u: &view::Uniforms, px_per_image_px: f32) -> Option<view::Overlay> {
        if !self.showing_result() {
            return None;
        }
        if let Some(v) = &self.runs.video_frame {
            let source = self.source.as_ref()?;
            let (data, pw, ph, step) = match &v.reduced {
                Some(r) => (r.data.clone(), r.w, r.h, r.step),
                None => (v.data.clone(), source.info.w, source.info.h, 1),
            };
            return Some(crate::picture::compare::whole_overlay(u, data, pw, ph, step, v.version | 1 << 63));
        }
        let p = self.link.preview.as_ref()?;
        let (w, h) = (p.plane.w as u32, p.plane.h as u32);
        let mut o = *u;
        o.origin = [u.origin[0] + p.rect[0] as f32 * px_per_image_px, u.origin[1] + p.rect[1] as f32 * px_per_image_px];
        o.pps = u.pps / p.step as f32;
        o.ppsy = u.ppsy / p.step as f32;
        o.w = w;
        o.h = h;
        o.ts = w.max(h).max(1);
        o.ntx = 1;
        o.frame = 0;
        o.ntiles = 1;
        o.sf = 0;
        o.sw = 0;
        o.sh = 0;
        o.smooth = (p.step > 1) as u32;
        Some(view::Overlay { w: p.plane.w, h: p.plane.h, data: p.plane.data.clone(), version: p.version, u: o })
    }

    /// The pixels of the final image of this frame, with an identity that changes when they do.
    /// A quick preview counts if it covers the whole image.
    pub fn final_pixels(&self, raw: &Arc<Loaded>, frame: usize) -> (u64, Pixels) {
        // The result's own size and pixel size: a crop, bin or rotate changes them.
        let at = self.final_info(raw);
        let (w, h, nm_per_px) = (at.w, at.h, at.nm_per_px());
        if self.showing_result() {
            if let Some(v) = &self.runs.video_frame {
                return (v.version | 1 << 62, Pixels { data: v.data.clone(), offset: 0, w, h, step: 1, nm_per_px });
            }
            if let Some(q) = self.link.preview.as_ref().filter(|q| q.step > 1 && q.rect == [0, 0, w, h]) {
                return (q.version | 1 << 61, Pixels { data: q.plane.data.buffer().0.clone(), offset: q.plane.data.buffer().1, w: q.plane.w, h: q.plane.h, step: q.step, nm_per_px });
            }
            if let Some(f) = &self.link.full {
                return (f.key, Pixels { data: f.data.clone(), offset: 0, w: f.meta.w, h: f.meta.h, step: 1, nm_per_px: nm_of(f) });
            }
        }
        crate::picture::compare::raw_pixels(raw, frame, nm_of(raw))
    }

    /// The real value under the pointer in what is on screen.
    pub fn value_at(&self, x: usize, y: usize) -> Option<f32> {
        if !self.showing_result() {
            return None;
        }
        if let (Some(v), Some(source)) = (&self.runs.video_frame, &self.source) {
            return v.data.get(y * source.info.w + x).copied().filter(|_| x < source.info.w);
        }
        if let Some(p) = &self.link.preview {
            if x >= p.rect[0] && x < p.rect[2] && y >= p.rect[1] && y < p.rect[3] {
                let (px, py) = ((x - p.rect[0]) / p.step, (y - p.rect[1]) / p.step);
                return p.plane.data.get(py * p.plane.w + px).copied();
            }
        }
        let f = self.link.full.as_ref().filter(|f| x < f.meta.w && y < f.meta.h)?;
        f.data.get(y * f.meta.w + x).copied()
    }

    /// A slow layer is working: its progress is redrawn a few times a second (nothing else wakes
    /// the window while it works, so its line under the row moved only when the mouse did).
    pub fn slow_running(&self) -> bool {
        self.engine.running()
    }

    pub fn needs_repaint(&self) -> bool {
        self.link.pending.is_some() || self.engine.progress().is_some()
    }

    /// A slow layer on this frame is still to start or still working, or its final result has
    /// not reached the screen.
    fn slow_pending(&self) -> bool {
        let Some(src) = &self.source else { return false };
        let rows = self.active_rows();
        let slow: Vec<&recipes::Row> = rows.iter().filter(|l| l.on && l.filter.slow()).collect();
        if slow.is_empty() || self.runs.video_key.is_some() {
            return false;
        }
        let waiting = slow.iter().any(|l| {
            self.runs.slow_want.contains(&BoxId(l.id)) || (self.runs.slow_frame.get(&BoxId(l.id)) == Some(&src.id.2) && !self.engine.run_status(BoxId(l.id)).is_some_and(|x| x.current && !x.running))
        });
        waiting || self.link.full.as_ref().is_none_or(|f| self.result_key(src).is_none_or(|key| f.key != key | RESULT_BIT))
    }

    /// Nothing is on its way: what is on screen is the final result.
    pub fn settled(&self, cmp: &Compare) -> bool {
        if self.runs.video_key.is_some() {
            let now = self.source.as_ref().map(|x| x.id.2);
            // A comparison taken from the background run: its versions of this frame.
            if cmp.probe.is_some() && self.run_compares(cmp.mode) {
                return cmp.pair.as_ref().map(|p| p.frame) == now;
            }
            return !self.showing_result() || self.runs.video_frame.as_ref().map(|v| v.frame) == now;
        }
        !self.showing_result() || (!self.slow_pending() && self.link.full.is_some() && self.link.pending.is_none() && self.link.preview.is_none() && !self.link.waiting_full && !self.link.dirty && cmp.settled())
    }

    /// The result of the layers is what is on screen.
    pub fn showing_processed(&self) -> bool {
        self.showing_result()
    }
}

/// What to say about a slow layer's result on this frame. A layer without one passes its input
/// through, which would otherwise look as if it had removed nothing.
fn slow_note(name: &str, status: Option<RunStatus>, wanted: bool) -> Option<String> {
    match status {
        Some(x) if x.current && x.queued => Some(format!("{name}: waiting")),
        Some(x) if x.current && x.running && x.iterations == 0 => Some(format!("{name}: running")),
        Some(x) if x.current && x.running && !x.complete => Some(format!("{name}: preview, running")),
        Some(x) if x.current && !x.complete && x.iterations > 0 => Some(format!("{name}: preview only")),
        Some(x) if x.current && !x.running && x.iterations == 0 => Some(format!("{name}: no result")),
        Some(x) if x.current => None,
        _ if wanted => None,
        _ => Some(format!("{name}: not run")),
    }
}

fn draw_eye(painter: &egui::Painter, c: Pos2, on: bool, col: Color32) {
    // Two arcs and a pupil.
    let (w, h) = (8.0f32, 4.5f32);
    let arc = |sign: f32| -> Vec<Pos2> { (0..=16).map(|i| { let t = i as f32 / 16.0 * 2.0 - 1.0; Pos2::new(c.x + t * w, c.y + sign * h * (1.0 - t * t)) }).collect() };
    painter.add(egui::Shape::line(arc(1.0), Stroke::new(1.3, col)));
    painter.add(egui::Shape::line(arc(-1.0), Stroke::new(1.3, col)));
    if on {
        painter.circle_filled(c, 2.3, col);
    } else {
        painter.line_segment([c + egui::vec2(-7.0, 6.0), c + egui::vec2(7.0, -6.0)], Stroke::new(1.5, col));
    }
}

/// Nanometres per pixel, if the image is calibrated in a length.
pub(crate) fn nm_of(s: &Loaded) -> Option<f64> {
    ImageInfo::of(s).nm_per_px()
}

/// What Residual says across a crop, bin or rotate.
pub(crate) const NO_RESIDUAL: &str = "none across a size change";

/// The view a filter opens on when its layer is selected: After, except Crop and Rotate, whose
/// rectangle is drawn on their input. Set aside: the view each filter asks for
/// ([`Filter::opens_on`]: Split image, Split FFT or Residual), as Residual for Background flatten
/// was odd to open on.
pub(crate) fn opens_on(f: &dyn Filter) -> ViewMode {
    match f.opens_on() {
        OpensOn::Beside if matches!(f.id(), "crop" | "rotate") => ViewMode::SplitImage,
        _ => ViewMode::After,
    }
}

/// A filter's item in the Add menus: its name, with "…" when it opens a view of its own.
pub(crate) fn add_label(f: &dyn Filter) -> String {
    if f.added_from_view() { format!("{}…", f.name()) } else { f.name().to_string() }
}

/// What the screenshot waits for (dev build).
#[cfg(feature = "dev")]
impl LayerPanel {
    /// The selected layer's extras are still being worked out.
    pub(crate) fn tool_busy(&self) -> bool {
        self.extras.bragg.fft.busy() || self.extras.gpa.fft.busy() || self.extras.data_job.is_some()
    }

    /// The filters have run on every frame of the series `s` that they keep, where they run on
    /// the whole of it (for `--screenshot`).
    pub(crate) fn video_settled(&self, s: &fsb_engine::loader::Loaded) -> bool {
        let Some(src) = self.source.as_ref().filter(|x| (x.id.0, x.id.1) == (s.key, s.channel)) else { return true };
        let file = (src.id.0, src.id.1);
        let layers = self.as_layers(file);
        if !layers.iter().any(|l| l.on) {
            return self.runs.video_key.is_none();
        }
        if s.nframes < 2 || !s.complete || !self.runs_as_video(file, &layers) {
            return true;
        }
        self.runs.video_key.is_some() && self.runs.video_key == self.whole_key(file) && self.runs.video.status().is_some_and(|x| x.finished)
    }
}
