//! The Layers section of the inspector, and what connects it to the image view. The stack and
//! all image work live in `fsb_engine::layers`; this file only draws controls and shows results.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use fsb_engine::layers::engine::{DEFAULT_BUDGET, Engine, Published, SlowStatus, Source, ViewHint};
use fsb_engine::layers::fft_view::Pixels;
use fsb_engine::layers::filters::{show_len, show_period};
use fsb_engine::layers::video::{self, Video, VideoSource};
use fsb_engine::layers::{self, Filter, ImageInfo, Kind, Layer, LayerView, OpensOn, ParamDef, Params, Plane, Plot, Registry, Stack, Unit, Value, ViewKind, pca_layer};
use fsb_engine::loader::Loaded;
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};

use crate::compare::{Compare, ViewMode, Which, probe_for_level, side_note};
use crate::routing::{ArrowsOn, nudged};
use crate::style::Pal;
use crate::{App, Args, view};

pub(crate) mod follow;
mod bragg_ui;
pub(crate) mod filter_ui;
mod crop_ui;
mod gpa_ui;
mod nodes;
mod rows;
pub(crate) mod saved;
#[cfg(feature = "dev")]
mod scripts;

#[cfg(feature = "dev")]
use scripts::{PcaBench, Script, VideoBench};
pub(crate) mod tool_plots;
mod layer_tools;
pub(crate) mod layer_views;

/// Which of a layer's settings to draw.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Show {
    /// Everything, as in its window.
    All,
    /// The one or two in the layer's row.
    Main,
    /// The rest, in the settings bar under the main view, side by side.
    Bar,
}

/// Width of each setting in the settings bar.
const BAR_CELL: f32 = 230.0;
/// The settings bar's plots are no wider than this.
const BAR_PLOT: f32 = 620.0;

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

struct ReducedFrame {
    data: Arc<Vec<f32>>,
    w: usize,
    h: usize,
    step: usize,
}

/// A copy of a frame small enough for one texture, if it needs one.
fn reduced_for_gpu(data: &[f32], w: usize, h: usize, max_side: usize) -> Option<ReducedFrame> {
    let step = w.max(h).div_ceil(max_side.max(1));
    if step <= 1 {
        return None;
    }
    let (d, rw, rh) = fsb_engine::layers::dsp::box_down(data, w, h, step);
    Some(ReducedFrame { data: Arc::new(d), w: rw, h: rh, step })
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
        fsb_engine::layers::engine::percentile(&self.sorted, p)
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

pub struct LayerPanel {
    pub engine: Engine,
    pub reg: Registry,
    /// One stack per image: (file key, channel).
    stacks: HashMap<(u64, usize), Stack>,
    /// The one selected layer, whose row is open.
    selected: Option<u64>,
    /// The layers selected when there are several. Their settings aren't shown.
    several: Vec<u64>,
    /// Where a Shift-click extends from.
    anchor: Option<u64>,
    /// The Original row is selected: the file's own image is on screen.
    original: bool,
    /// The stack shown as nodes instead of the list.
    nodes: bool,
    /// Where the open row's settings are, so that a click there doesn't count as empty space.
    open_area: Option<Rect>,
    before: bool,
    source: Option<Arc<Source>>,
    /// Full-resolution result on screen, and the one still being copied to the GPU.
    full: Option<Arc<Loaded>>,
    full_stats: Option<Stats>,
    pending: Option<Arc<Loaded>>,
    /// The pending result has been handed to the GPU copier.
    offered: bool,
    preview: Option<Preview>,
    raw_stats: Option<((u64, usize, u64), Stats)>,
    version: u64,
    /// The stack changed and has to be sent to the engine.
    dirty: bool,
    dragging_slider: bool,
    released: bool,
    /// An arrow key is held down on a setting (`nudge_held`).
    nudging: bool,
    /// Each Patch-PCA filter's left-out list as last taken from a refit (`refit_left_out`).
    left_out_taken: HashMap<u64, Vec<usize>>,
    view: Option<ViewHint>,
    errors: HashMap<u64, String>,
    notes: HashMap<u64, String>,
    waiting_full: bool,
    drag_row: Option<u64>,
    start_with: Vec<String>,
    /// Layers saved last time, waiting for their image.
    waiting: Option<saved::Waiting>,
    /// The view to start in once a layer is selected (`--view`).
    start_view: Option<String>,
    /// Places of controls on screen, for the scripted test.
    rects: HashMap<String, Rect>,
    #[cfg(feature = "dev")]
    script: Option<Script>,
    /// Processes whole videos in the background.
    video: Video,
    /// The stack the background run is for.
    video_key: Option<u64>,
    video_frame: Option<VideoFrame>,
    video_version: u64,
    /// `source` still holds the pixels of an earlier frame: rebuilt when they are needed.
    source_stale: bool,
    #[cfg(feature = "dev")]
    video_bench: Option<VideoBench>,
    #[cfg(feature = "dev")]
    pca_bench: Option<PcaBench>,
    /// Slow layers to start at the next chance.
    slow_want: HashSet<u64>,
    /// The request each slow layer was last started for, and on which frame.
    slow_issued: HashMap<u64, u64>,
    slow_frame: HashMap<u64, usize>,
    /// The stack the user asked to run on the whole video.
    whole: Option<u64>,
    /// Each image's result size and pixel size when last seen: measurements made before a crop,
    /// bin or rotate changed them are dropped.
    result_frames: HashMap<(u64, usize), (usize, usize, Option<f64>)>,
    /// The optional larger window for the selected layer.
    /// What the selected layer adds outside its settings (`layer_tools.rs`).
    extras: layer_tools::LayerTools,
    /// What the selected layers are compared with.
    pub cmp: Compare,
    /// Filters > Keep filters when changing image.
    pub follow: follow::Follow,
}

impl LayerPanel {
    pub fn new(ctx: &egui::Context, args: &Args) -> Self {
        let c = ctx.clone();
        let c2 = ctx.clone();
        // At most half the cores, so the window and everything else stay responsive.
        let cores = args.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
        LayerPanel {
            video: Video::new((cores / 2).max(1), video::default_budget(), Box::new(move || c2.request_repaint())),
            video_key: None,
            video_frame: None,
            video_version: 0,
            source_stale: false,
            #[cfg(feature = "dev")]
            video_bench: args.dev.bench_video.as_ref().map(|p| VideoBench::new(p.clone())),
            #[cfg(feature = "dev")]
            pca_bench: args.dev.bench_pca.as_ref().map(|p| PcaBench { out: p.clone(), step: 0, t: Instant::now(), t0: Instant::now(), first: None, res: Default::default(), done: 0 }),
            slow_want: HashSet::new(),
            slow_issued: HashMap::new(),
            slow_frame: HashMap::new(),
            whole: None,
            result_frames: HashMap::new(),
            extras: Default::default(),
            cmp: Compare::default(),
            follow: follow::Follow::new(),
            nodes: false,
            engine: Engine::with_threads(DEFAULT_BUDGET, args.threads, Box::new(move || c.request_repaint())),
            reg: Registry::builtin(),
            stacks: HashMap::new(),
            selected: None,
            several: Vec::new(),
            anchor: None,
            original: false,
            open_area: None,
            before: args.before,
            source: None,
            full: None,
            full_stats: None,
            pending: None,
            offered: false,
            preview: None,
            raw_stats: None,
            version: 0,
            dirty: false,
            dragging_slider: false,
            nudging: false,
            left_out_taken: HashMap::new(),
            released: false,
            view: None,
            errors: HashMap::new(),
            notes: HashMap::new(),
            waiting_full: false,
            drag_row: None,
            start_with: args.layers.clone(),
            waiting: None,
            start_view: args.view.clone(),
            rects: HashMap::new(),
            #[cfg(feature = "dev")]
            script: args.dev.bench_layers.as_ref().map(|p| Script::new(p.clone())),
        }
    }

    /// The selected layer's extras are still being worked out.
    #[cfg(feature = "dev")]
    pub fn tool_busy(&self) -> bool {
        self.extras.busy()
    }

    /// What is known about the image the layers work on.
    pub fn source_info(&self) -> Option<ImageInfo> {
        self.source.as_ref().map(|s| s.info.clone())
    }

    /// Remember where a control is, for the scripted test (dev build).
    pub fn note_rect(&mut self, name: &str, r: Rect) {
        #[cfg(feature = "dev")]
        if self.script.is_some() {
            self.rects.insert(name.to_string(), r);
        }
        #[cfg(not(feature = "dev"))]
        let _ = (name, r);
    }

    /// The one selected layer, whose row is open.
    pub fn selected_one(&self) -> Option<u64> {
        self.selected
    }

    /// The selected layers, or [`ORIGINAL`] alone.
    pub fn selection(&self) -> Vec<u64> {
        if self.original {
            return vec![ORIGINAL];
        }
        match self.selected {
            Some(id) => vec![id],
            None => self.several.clone(),
        }
    }

    pub fn has_selection(&self) -> bool {
        self.selected.is_some() || !self.several.is_empty() || self.original
    }

    /// The Original row is selected.
    pub fn original_selected(&self) -> bool {
        self.original
    }

    /// Select these layers: one opens its row, several show no settings. [`ORIGINAL`] alone shows
    /// the file's own image; it is never selected together with layers.
    pub fn set_selection(&mut self, mut ids: Vec<u64>) {
        if ids.len() > 1 {
            ids.retain(|x| *x != ORIGINAL);
        }
        let changed = ids != self.selection();
        if changed {
            self.before = false;
        }
        self.original = ids == [ORIGINAL];
        if self.original {
            self.selected = None;
            self.several.clear();
            self.open_area = None;
            self.before = true;
            self.cmp.mode = ViewMode::After;
            return;
        }
        if let [one] = ids.as_slice() {
            self.selected = Some(*one);
            self.several.clear();
            // A layer just selected opens on the view that suits it.
            if changed {
                if let Some(l) = self.active_stack().and_then(|st| st.layers.iter().find(|l| l.id == *one)) {
                    self.cmp.mode = opens_on(l.filter.as_ref());
                }
            }
        } else {
            self.selected = None;
            self.several = ids;
        }
        if self.selected.is_none() && self.several.is_empty() {
            self.anchor = None;
            self.open_area = None;
            // Back to the final image, so that nobody is left in a split.
            self.cmp.mode = ViewMode::After;
        }
    }

    pub fn deselect(&mut self) {
        self.set_selection(Vec::new());
    }

    /// Which two points of this image's stack the selection and view ask to compare.
    fn wanted_probe(&self, file: (u64, usize)) -> Option<fsb_engine::layers::engine::Probe> {
        let st = self.stacks.get(&file)?;
        let sel = self.selection();
        let on: Vec<bool> = st.layers.iter().map(|l| l.on).collect();
        let selected: Vec<bool> = st.layers.iter().map(|l| sel.contains(&l.id)).collect();
        // One selected layer may show a lower level as its Before (Patch-PCA: where its patches
        // come from).
        let level = match sel.as_slice() {
            [one] => st.layers.iter().find(|l| l.id == *one).and_then(|l| l.filter.before_level(&l.params)),
            _ => None,
        };
        // A layer worked on its input's FFT always needs its Before, even on After at the top.
        let mode = if self.fft_beside() && self.cmp.mode == ViewMode::After { ViewMode::Before } else { self.cmp.mode };
        probe_for_level(&on, &selected, mode, level)
    }

    /// A right-click on the FFT deleted a Bragg aperture this frame.
    pub(crate) fn bragg_took_right(&self) -> bool {
        self.extras.bragg.took_right
    }

    /// The one selected layer is worked on the FFT of its input (Bragg).
    pub fn fft_beside(&self) -> bool {
        let Some(id) = self.selected else { return false };
        self.active_stack().and_then(|st| st.layers.iter().find(|l| l.id == id)).is_some_and(|l| l.on && l.filter.fft_beside())
    }

    /// The views of the one selected layer's own.
    pub fn layer_views(&self) -> &'static [LayerView] {
        let Some(id) = self.selected else { return &[] };
        self.active_stack().and_then(|st| st.layers.iter().find(|l| l.id == id)).map_or(&[], |l| l.filter.views())
    }

    /// Every view on the bar for the current selection, in order.
    pub fn view_modes(&self) -> Vec<ViewMode> {
        let kinds: Vec<ViewKind> = self.layer_views().iter().map(|v| v.kind).collect();
        ViewMode::with_layer_views(&kinds)
    }

    /// Before and After share a contrast unless a selected layer's output is another quantity.
    fn shares_contrast(&self, file: (u64, usize)) -> bool {
        let sel = self.selection();
        self.stacks.get(&file).is_none_or(|st| !st.layers.iter().any(|l| l.on && sel.contains(&l.id) && l.filter.output_is_other_quantity(&l.params)))
    }

    /// The statistics a picture of this version takes its contrast from.
    pub fn stats_for(&mut self, w: Which, image: &Arc<Loaded>) -> Stats {
        let own = |s: Option<&crate::compare::Side>| s.and_then(|x| x.preview.as_ref().map(|q| q.stats.clone()).or_else(|| x.stats.clone()));
        // Until a side's result comes, the image's own, from `raw_stats` (copying its 1 MB sample
        // each time cost about 3 MB a frame in a comparison).
        let found = match w {
            Which::Final => return self.display_stats(image),
            Which::Residual | Which::Before => own(self.cmp.side(w)),
            Which::After => {
                let from = if self.cmp.shared { Which::Before } else { Which::After };
                own(self.cmp.side(from)).or_else(|| own(self.cmp.side(Which::After)))
            }
        };
        found.unwrap_or_else(|| self.image_stats(image))
    }

    /// The rows of the current image, top to bottom, ending with the Original row.
    pub fn row_order(&self) -> Vec<u64> {
        if self.source.is_none() {
            return Vec::new();
        }
        let mut rows: Vec<u64> = self.active_stack().map_or_else(Vec::new, |s| s.layers.iter().rev().map(|l| l.id).collect());
        rows.push(ORIGINAL);
        rows
    }

    fn showing_result(&self) -> bool {
        !self.before && self.source.is_some() && self.active_stack().is_some_and(|s| s.active() > 0)
    }

    /// How the image `w` shows is best coloured: as its filter says (`Filter::shading`). The end
    /// of the stack is the top filter that is on; After is the highest selected one.
    pub fn shading_for(&self, w: Which) -> fsb_engine::layers::Shading {
        let none = fsb_engine::layers::Shading::Image;
        let Some(stack) = self.active_stack() else { return none };
        let layer = match w {
            Which::Final if self.showing_result() => stack.layers.iter().rev().find(|l| l.on),
            Which::After => {
                let sel = self.selection();
                stack.layers.iter().rev().find(|l| l.on && sel.contains(&l.id))
            }
            _ => None,
        };
        layer.map_or(none, |l| l.filter.shading(&l.params))
    }

    fn active_stack(&self) -> Option<&Stack> {
        let s = self.source.as_ref()?;
        self.stacks.get(&(s.id.0, s.id.1))
    }

    /// Results that must stay on the GPU.
    pub fn gpu_ids(&self) -> Vec<(u64, usize)> {
        self.full.iter().chain(self.pending.iter()).map(|l| (l.key, l.channel)).chain(self.cmp.gpu_ids()).collect()
    }

    /// The whole image a pane of version `w` shows, at full size: its size and pixel size, which
    /// a crop, bin or rotate in the stack changes. The pane is fitted, measured and labelled in
    /// these pixels.
    pub fn frame_info(&self, w: Which, raw: &Loaded) -> ImageInfo {
        let own = s_info(raw);
        let ours = self.source.as_ref().is_some_and(|s| (s.id.0, s.id.1) == (raw.key, raw.channel));
        let Some(st) = self.active_stack().filter(|_| ours) else { return own };
        let level = match (w, self.cmp.probe) {
            (Which::Final, _) if self.showing_result() => usize::MAX,
            (Which::Before, Some(p)) => p.before,
            (Which::After | Which::Residual, Some(p)) => p.after,
            _ => 0,
        };
        if level == 0 {
            return own;
        }
        let mut all = layers::infos(&st.layers, &own);
        let at = level.min(all.len() - 1);
        all.swap_remove(at)
    }

    /// The image a layer of image `k` works on, at full size: `src`, or the result of a crop, bin
    /// or rotate below it.
    pub(crate) fn layer_input(&self, k: (u64, usize), id: u64, src: &ImageInfo) -> ImageInfo {
        let Some(st) = self.stacks.get(&k) else { return src.clone() };
        let Some(i) = st.index(id) else { return src.clone() };
        let below = st.layers[..i].iter().filter(|l| l.on).count();
        layers::infos(&st.layers, src).swap_remove(below)
    }

    /// The view of the second half of a split, when Before and After are of different sizes or
    /// pixel sizes: `first`, the first half's, moved to the same place through the layers
    /// between and zoomed to the same scale on screen. `None` when both are in the same pixels.
    pub fn split_view(&self, first: crate::pane::PanZoom, raw: &Loaded) -> Option<crate::pane::PanZoom> {
        let p = self.cmp.probe?;
        let (a, b) = (self.frame_info(Which::Before, raw), self.frame_info(Which::After, raw));
        if crate::main_view::same_frame(&a, &b) {
            return None;
        }
        let st = self.active_stack()?;
        let src = s_info(raw);
        let c = layers::map_between(&st.layers, &src, p.before, p.after, [first.center.x as f64, first.center.y as f64]);
        // Pixels a bin made larger are shown larger, so that both halves show the same area.
        let one = layers::infos(&st.layers, &ImageInfo { scale: Some(1.0), ..src });
        let size = |l: usize| one[l.min(one.len() - 1)].scale.unwrap_or(1.0);
        let grow = (size(p.after) / size(p.before)) as f32;
        Some(crate::pane::PanZoom { zoom: first.zoom * grow, center: Vec2::new(c[0] as f32, c[1] as f32), fit: first.fit })
    }

    /// A point of Before at the same place of After, or with `back` the other way, through the
    /// layers between.
    pub fn map_split(&self, p: [f64; 2], raw: &Loaded, back: bool) -> Option<[f64; 2]> {
        let pr = self.cmp.probe?;
        let st = self.active_stack()?;
        let (from, to) = if back { (pr.after, pr.before) } else { (pr.before, pr.after) };
        Some(layers::map_between(&st.layers, &s_info(raw), from, to, p))
    }

    /// The corners of what the selected layer keeps of its input (a crop, a rotate), in its
    /// input's pixels, if it changes the size and `at`, the version on screen, is its input.
    pub fn kept_outline(&self, at: &ImageInfo) -> Option<Vec<[f64; 2]>> {
        let src = self.source.as_ref()?;
        let k = (src.id.0, src.id.1);
        let id = self.selected?;
        let st = self.stacks.get(&k)?;
        let l = &st.layers[st.index(id)?];
        let input = self.layer_input(k, id, &src.info);
        if !l.on || !crate::main_view::same_frame(&input, at) {
            return None;
        }
        let out = l.filter.output_info(&l.params, &input)?;
        let (w, h) = (out.w as f64, out.h as f64);
        Some([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].iter().map(|c| l.filter.map_point(&l.params, &input, *c, true)).collect())
    }

    /// How many times larger the result's pixels are than the file's (a bin), when the result is
    /// on screen.
    pub fn result_growth(&self, raw: &Loaded) -> f64 {
        match self.active_stack() {
            Some(st) if self.showing_result() => layers::pixel_growth(&st.layers, &s_info(raw)),
            _ => 1.0,
        }
    }

    /// A layer switched on in this stack changes the image's size or pixel size.
    fn changes_size(layers: &[Layer], src: &ImageInfo) -> bool {
        layers.iter().any(|l| l.on && l.filter.output_info(&l.params, src).is_some())
    }

    /// The image to draw underneath: the latest full result, or the original.
    pub fn base_image(&self, raw: &Arc<Loaded>) -> Arc<Loaded> {
        if self.showing_result() {
            if let Some(f) = &self.full {
                return f.clone();
            }
        }
        raw.clone()
    }

    /// Contrast limits and histogram of what is on screen.
    pub fn display_stats(&mut self, image: &Arc<Loaded>) -> Stats {
        if self.showing_result() {
            if self.video_frame.is_some() {
                if let Some(v) = self.video.stats() {
                    return Stats { sorted: v.sorted, hist: v.hist, hist_range: v.hist_range };
                }
            }
            if let Some(p) = &self.preview {
                return p.stats.clone();
            }
            if let (Some(_), Some(s)) = (&self.full, &self.full_stats) {
                return s.clone();
            }
        }
        self.image_stats(image)
    }

    /// The image's own statistics, made once for it.
    fn image_stats(&mut self, image: &Arc<Loaded>) -> Stats {
        // The version too: a 4D-STEM file's image changes with its detector.
        let id = (image.key, image.channel, image.version);
        if self.raw_stats.as_ref().is_none_or(|r| r.0 != id) {
            self.raw_stats = Some((id, Stats::of(image)));
        }
        self.raw_stats.as_ref().unwrap().1.clone()
    }

    /// The preview, placed over the image by adjusting the image's own drawing numbers.
    pub fn overlay(&self, u: &view::Uniforms, px_per_image_px: f32) -> Option<view::Overlay> {
        if !self.showing_result() {
            return None;
        }
        if let Some(v) = &self.video_frame {
            let source = self.source.as_ref()?;
            let (data, pw, ph, step) = match &v.reduced {
                Some(r) => (r.data.clone(), r.w, r.h, r.step),
                None => (v.data.clone(), source.info.w, source.info.h, 1),
            };
            let (w, h) = (pw as u32, ph as u32);
            let mut o = *u;
            o.pps = u.pps / step as f32;
            o.ppsy = u.ppsy / step as f32;
            o.w = w;
            o.h = h;
            o.ts = w.max(h).max(1);
            o.ntx = 1;
            o.frame = 0;
            o.ntiles = 1;
            o.sf = 0;
            o.sw = 0;
            o.sh = 0;
            o.smooth = (step > 1) as u32;
            return Some(view::Overlay { w: pw, h: ph, data: data.into(), version: v.version | 1 << 63, u: o });
        }
        let p = self.preview.as_ref()?;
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

    /// A layer's setting is being dragged.
    pub fn is_dragging(&self) -> bool {
        self.dragging_slider
    }

    /// Once a frame, before the layers are worked out: an arrow key held on a setting is a drag,
    /// so each repeat is only previewed; letting it go is the release, as for a slider. Without
    /// this, every repeat (about 30 a second) started full-resolution work that the next stopped.
    pub fn nudge_held(&mut self, held: bool) {
        if held {
            self.dragging_slider = true;
        } else if self.nudging {
            self.released = true;
        }
        self.nudging = held;
    }

    /// Once a frame, before any control is drawn. A drag lasts only while a control still reports
    /// it, so it ends even if the control that started it is no longer drawn.
    pub fn begin_controls(&mut self) {
        self.dragging_slider = false;
    }

    /// The pixels of the final image of this frame, with an identity that changes when they do.
    /// A quick preview counts if it covers the whole image.
    pub fn final_pixels(&self, raw: &Arc<Loaded>, frame: usize) -> (u64, Pixels) {
        // The result's own size and pixel size: a crop, bin or rotate changes them.
        let at = self.frame_info(Which::Final, raw);
        let (w, h, nm_per_px) = (at.w, at.h, at.nm_per_px());
        if self.showing_result() {
            if let Some(v) = &self.video_frame {
                return (v.version | 1 << 62, Pixels { data: v.data.clone(), offset: 0, w, h, step: 1, nm_per_px });
            }
            if let Some(q) = self.preview.as_ref().filter(|q| q.step > 1 && q.rect == [0, 0, w, h]) {
                return (q.version | 1 << 61, Pixels { data: q.plane.data.buffer().0.clone(), offset: q.plane.data.buffer().1, w: q.plane.w, h: q.plane.h, step: q.step, nm_per_px });
            }
            if let Some(f) = &self.full {
                return (f.key, Pixels { data: f.data.clone(), offset: 0, w: f.meta.w, h: f.meta.h, step: 1, nm_per_px: nm_of(f) });
            }
        }
        crate::compare::raw_pixels(raw, frame, nm_of(raw))
    }

    /// The real value under the pointer in what is on screen.
    pub fn value_at(&self, x: usize, y: usize) -> Option<f32> {
        if !self.showing_result() {
            return None;
        }
        if let (Some(v), Some(source)) = (&self.video_frame, &self.source) {
            return v.data.get(y * source.info.w + x).copied().filter(|_| x < source.info.w);
        }
        if let Some(p) = &self.preview {
            if x >= p.rect[0] && x < p.rect[2] && y >= p.rect[1] && y < p.rect[3] {
                let (px, py) = ((x - p.rect[0]) / p.step, (y - p.rect[1]) / p.step);
                return p.plane.data.get(py * p.plane.w + px).copied();
            }
        }
        let f = self.full.as_ref().filter(|f| x < f.meta.w && y < f.meta.h)?;
        f.data.get(y * f.meta.w + x).copied()
    }

    /// A slow layer is working: its progress is redrawn a few times a second (nothing else wakes
    /// the window while it works, so its line under the row moved only when the mouse did).
    pub fn slow_running(&self) -> bool {
        self.engine.slow_running()
    }

    pub fn needs_repaint(&self) -> bool {
        #[cfg(feature = "dev")]
        if self.script.is_some() || self.video_bench.is_some() || self.pca_bench.is_some() {
            return true;
        }
        self.pending.is_some() || self.engine.progress().is_some()
    }

    /// A slow layer on this frame is still to start or still working, or its final result has
    /// not reached the screen.
    fn slow_pending(&self) -> bool {
        let (Some(st), Some(src)) = (self.active_stack(), &self.source) else { return false };
        let slow: Vec<&Layer> = st.layers.iter().filter(|l| l.on && l.filter.slow()).collect();
        if slow.is_empty() || self.video_key.is_some() {
            return false;
        }
        let waiting = slow.iter().any(|l| {
            self.slow_want.contains(&l.id) || (self.slow_frame.get(&l.id) == Some(&src.id.2) && !self.engine.slow_status(l.id).is_some_and(|x| x.current && !x.running))
        });
        waiting || self.full.as_ref().is_none_or(|f| f.key != self.engine.result_key(src, &st.layers) | RESULT_BIT)
    }

    /// Nothing is on its way: what is on screen is the final result.
    pub fn settled(&self) -> bool {
        if self.video_key.is_some() {
            let now = self.source.as_ref().map(|x| x.id.2);
            return !self.showing_result() || self.video_frame.as_ref().map(|v| v.frame) == now;
        }
        !self.showing_result() || (!self.slow_pending() && self.full.is_some() && self.pending.is_none() && self.preview.is_none() && !self.waiting_full && !self.dirty && self.cmp.settled())
    }

    /// The result of the layers is what is on screen.
    pub fn showing_processed(&self) -> bool {
        self.showing_result()
    }

    /// The stack of an image.
    /// Put back an image's filters, as the undo history had them.
    pub(crate) fn set_layers(&mut self, image: (u64, usize), layers: Vec<Layer>) {
        let ids: Vec<u64> = layers.iter().map(|l| l.id).collect();
        self.stacks.entry(image).or_default().layers = layers;
        // A selection of a filter no longer there goes.
        if self.selection().iter().any(|id| *id != ORIGINAL && !ids.contains(id)) {
            self.deselect();
        }
        self.dirty = true;
    }

    pub fn current_layers(&self, key: u64, channel: usize) -> Vec<Layer> {
        self.stacks.get(&(key, channel)).map_or_else(Vec::new, |s| s.layers.clone())
    }

    /// Frames already processed with the present stack, so that saving doesn't repeat them.
    pub fn finished_frames(&self, nframes: usize) -> Vec<Option<Arc<Vec<f32>>>> {
        if self.video_key.is_some() {
            return (0..nframes).map(|f| self.video.finished_frame(f)).collect();
        }
        let mut out = vec![None; nframes];
        if nframes == 1 && !self.dirty && !self.waiting_full && self.pending.is_none() && !self.dragging_slider {
            // A slow layer must have finished on this image for the result to include it.
            let slow_done = self.active_stack().is_none_or(|st| {
                st.layers.iter().filter(|l| l.on && l.filter.slow()).all(|l| {
                    self.engine.slow_status(l.id).is_some_and(|x| x.current && !x.running && x.complete) && self.engine.slow_detail(l.id).is_some_and(|d| d.2.is_none())
                })
            });
            // Only if what is on screen is the result of the stack as it is now.
            let exact = match (self.active_stack(), &self.source, &self.full) {
                (Some(st), Some(src), Some(f)) => f.key == self.engine.result_key(src, &st.layers) | RESULT_BIT,
                _ => false,
            };
            if slow_done && exact && self.errors.is_empty() {
                out[0] = self.full.as_ref().map(|f| f.data.clone());
            }
        }
        out
    }

    /// Whether playback or a held key may move on to this frame.
    pub fn frame_ready(&self, f: usize) -> bool {
        self.before || self.video_key.is_none() || self.video.is_ready(f)
    }

    /// Whether this stack is processed for the whole video: always, unless it has a slow layer,
    /// which runs on all frames only when asked.
    fn runs_as_video(&self, file: (u64, usize), layers: &[Layer]) -> bool {
        // A crop, bin or rotate: each frame is worked out as it is shown, as is a slow layer's.
        let src = self.source.as_ref().map(|s| s.info.clone()).unwrap_or_default();
        if Self::changes_size(layers, &src) {
            return false;
        }
        !layers.iter().any(|l| l.on && l.filter.slow()) || self.whole == Some(video::stack_key(file, layers))
    }

    /// Stop the background run and forget its frames.
    fn stop_video(&mut self) {
        if self.video_key.take().is_some() {
            self.video.cancel();
        }
        self.video_frame = None;
    }

    /// A note beside the frame counter when the whole video can't be kept.
    pub fn video_label(&self) -> String {
        match self.video_key.and_then(|_| self.video.status()) {
            Some(st) => st.limit.map_or(String::new(), |n| format!("  (keeps {n} frames)")),
            None => String::new(),
        }
    }

    /// Says what is on screen when it isn't the frame asked for.
    pub fn video_badge(&self, f: usize) -> Option<String> {
        if self.before {
            return None;
        }
        if self.video_key.is_none() {
            return self.slow_note_upto(usize::MAX);
        }
        if self.video.is_paused() && !self.video.is_ready(f) {
            return Some(match &self.video_frame {
                Some(v) => format!("Frame {} not processed  ·  showing {}", f + 1, v.frame + 1),
                None => format!("Frame {} not processed", f + 1),
            });
        }
        match &self.video_frame {
            Some(v) if v.frame == f => None,
            Some(v) => Some(format!("Processing frame {}  ·  showing {}", f + 1, v.frame + 1)),
            None if self.full.is_some() || self.preview.is_some() => Some(format!("Processing frame {}", f + 1)),
            None => Some(format!("Processing frame {}  ·  showing original", f + 1)),
        }
    }

    /// What the first of the lowest `upto` layers with something to say about its slow run says.
    fn slow_note_upto(&self, upto: usize) -> Option<String> {
        let st = self.active_stack()?;
        st.layers.iter().filter(|l| l.on).take(upto).filter(|l| l.filter.slow()).find_map(|l| slow_note(l.filter.name(), self.engine.slow_status(l.id), self.slow_want.contains(&l.id)))
    }

    /// What a comparison's label should add for this version: that it is waiting, is a quick
    /// preview, or that a slow layer in it hasn't run.
    pub fn compare_note(&self, w: Which) -> Option<String> {
        let source = self.source.as_ref()?;
        let probe = self.cmp.probe?;
        if w == Which::Residual && self.cmp.no_residual {
            return Some(NO_RESIDUAL.to_string());
        }
        let upto = if w == Which::Before { probe.before } else { probe.after };
        side_note(self.cmp.state_of(w, source.id), self.waiting_full || self.dirty, self.slow_note_upto(upto))
    }

    /// Finished frames, marked under the frame slider like a video buffer bar.
    pub fn draw_frame_bar(&self, ui: &egui::Ui, slider: &egui::Response, nf: usize, p: &Pal) {
        if self.video_key.is_none() || nf < 2 {
            return;
        }
        let Some(st) = self.video.status() else { return };
        let r = slider.rect;
        let inset = r.height() / 2.5;
        let (x0, x1, y) = (r.left() + inset, r.right() - inset, r.bottom() - 1.5);
        let at = |f: f32| x0 + (x1 - x0) * f / (nf - 1) as f32;
        let painter = ui.painter();
        painter.line_segment([Pos2::new(x0, y), Pos2::new(x1, y)], Stroke::new(2.0, p.line2));
        for (a, b) in self.video.ready_runs() {
            painter.line_segment([Pos2::new(at(a as f32) - 0.5, y), Pos2::new(at(b as f32) + 0.5, y)], Stroke::new(2.0, p.accent));
        }
        if slider.hovered() {
            let t = match st.limit {
                Some(n) => format!("{} of {} frames processed  ·  {n} kept", st.done, st.total),
                None => format!("{} of {} frames processed", st.done, st.total),
            };
            egui::Tooltip::always_open(ui.ctx().clone(), ui.layer_id(), slider.id.with("buffer"), egui::PopupAnchor::Pointer).show(|ui| {
                ui.label(t);
            });
        }
    }

    fn clear_results(&mut self) {
        self.full = None;
        self.full_stats = None;
        self.pending = None;
        self.preview = None;
        self.waiting_full = false;
    }

    fn take(&mut self, mut p: Published, template: &Arc<Loaded>) {
        if let Some(c) = p.compare.take() {
            let frame = p.source.2;
            // The whole image is each version's own, whatever its size.
            let region = (p.rect != [0, 0, p.info.w, p.info.h]).then_some(p.rect);
            self.cmp.take(c, p.full, region, p.step, template, frame, RESULT_BIT);
        }
        self.errors = p.errors.iter().cloned().collect();
        self.notes.extend(p.notes.iter().cloned());
        self.version += 1;
        #[cfg(feature = "dev")]
        crate::dev::trace::got(&p, self.version);
        let stats = Stats { sorted: Arc::new(p.sorted), hist: Arc::new(p.hist), hist_range: p.hist_range };
        if !p.full {
            self.preview = Some(Preview { plane: p.plane, rect: p.rect, step: p.step, version: self.version, stats });
            return;
        }
        self.waiting_full = false;
        let key = p.key | RESULT_BIT;
        if self.full.as_ref().is_some_and(|f| f.key == key) {
            self.preview = None;
            self.pending = None;
            return;
        }
        let (small, small_wh) = std::mem::take(&mut p.small);
        // The result's own size and pixel size: a crop, bin or rotate changes them.
        let meta = crate::compare::result_meta(template, &p.info);
        let l = Loaded {
            key,
            channel: 0,
            path: template.path.clone(),
            meta,
            data: p.plane.data.to_arc(),
            nframes: 1,
            small,
            small_wh,
            complete: true,
            shown_now: false,
            sorted: stats.sorted.to_vec(),
            hist: stats.hist.to_vec(),
            hist_range: stats.hist_range,
            read_ms: 0.0,
            stats_ms: 0.0,
            version: 0,
        };
        self.pending = Some(Arc::new(l));
        self.offered = false;
    }
}

/// The left-out list a Patch-PCA refit renumbered, if the settings should take it now: each list
/// a refit hands back is taken once. The report keeps its list until the next refit, so taking it
/// every frame undid any component left out or put back after a refit. A run that kept the fit
/// reports no list, which ends the note: a later refit is taken even when its list is the same.
fn refit_left_out(taken: &mut HashMap<u64, Vec<usize>>, layer: u64, report: Option<Vec<usize>>, now: &[usize]) -> Option<Vec<usize>> {
    let Some(out) = report else {
        taken.remove(&layer);
        return None;
    };
    if taken.get(&layer) == Some(&out) {
        return None;
    }
    taken.insert(layer, out.clone());
    (out.as_slice() != now).then_some(out)
}

impl App {
    fn layer_source(&self, s: &Arc<Loaded>) -> Arc<Source> {
        let f = self.frame.min(s.nframes.saturating_sub(1));
        let (w, h) = (s.meta.w, s.meta.h);
        // A frame of a series is handed over where it lies in the series' pixels: never copied
        // here, on the window's thread (7 ms at 4096 x 4096).
        let plane = if s.nframes == 1 { Plane { w, h, data: s.data.clone().into() } } else { Plane::frame_of(s.data.clone(), w, h, f) };
        let info = ImageInfo { w, h, scale: s.meta.scale, unit: s.meta.unit.clone(), channels: s.meta.channels.clone(), channel: s.channel, timing: s.meta.timing.clone() };
        Arc::new(Source { id: (s.key, s.channel, f), version: s.version, info, plane, path: s.path.clone() })
    }

    /// Once a frame: follow the image shown, send changes to the engine, take in results.
    pub(crate) fn layers_step(&mut self, ctx: &egui::Context) {
        // A 4D file's image with its filters off is shown as it is.
        let shown = self.shown.clone().filter(|s| self.sel_entry().is_some_and(|e| e.key == s.key) && s.channel == self.channel && !self.filters_hidden());
        let Some(s) = shown else {
            if self.layers.source.take().is_some() {
                self.layers.clear_results();
                self.layers.engine.clear();
                self.layers.stop_video();
            }
            // No image will arrive, so the arrow keys go back to moving between files.
            let unreadable = self.sel_entry().is_some_and(|e| e.online || matches!(self.loader.get(e.key, self.channel), Some(Err(_))));
            if unreadable && self.layers.has_selection() {
                self.layers.deselect();
            }
            return;
        };
        let f = self.frame.min(s.nframes.saturating_sub(1));
        // A new version (a 4D detector, a pixel size set by hand) is a new image to work on, of
        // the same frame. It used to be added to the frame number, and the comparisons then read
        // that "frame" from the image's pixels, past their end: the viewer closed.
        let id = (s.key, s.channel, f);
        if self.layers.source.as_ref().is_none_or(|x| x.id != id || x.version != s.version) {
            let same_image = self.layers.source.as_ref().is_some_and(|x| (x.id.0, x.id.1) == (id.0, id.1));
            if !same_image {
                let p = &mut self.layers;
                let engine = &p.engine;
                p.follow.arrive(&mut p.stacks, (id.0, id.1), &s_info(&s), Instant::now(), &|l| engine.slow_status(l).is_some());
                for l in p.follow.take_leaving() {
                    p.engine.stop_slow(l);
                }
                let carried = self.layers.current_layers(id.0, id.1);
                self.history.window_layers((id.0, id.1), carried);
            }
            let active = self.layers.stacks.get(&(id.0, id.1)).map_or(0, |x| x.active());
            let runs_whole = self.layers.stacks.get(&(id.0, id.1)).is_some_and(|x| self.layers.runs_as_video((id.0, id.1), &x.layers));
            // A comparison needs this frame's pixels.
            let comparing = self.layers.cmp.probe.is_some() && !self.playing;
            if same_image && !comparing && frame_copy_avoidable(active, s.complete, self.layers.dragging_slider, runs_whole) {
                // Moving through a video with no layers on, or with a background run that has the
                // frames: don't copy this one. It is copied if a layer needs it later.
                let mut moved = (**self.layers.source.as_ref().unwrap()).clone();
                moved.id = id;
                self.layers.source = Some(Arc::new(moved));
                self.layers.source_stale = true;
            } else {
                self.layers.source = Some(self.layer_source(&s));
                self.layers.source_stale = false;
                self.layers.dirty = true;
            }
            if !same_image {
                self.layers.clear_results();
                self.layers.cmp.clear();
                self.layers.stop_video();
                self.layers.deselect();
                if self.layers.follow.on {
                    // Whatever was running for the last image is no longer wanted.
                    self.layers.engine.clear();
                }
            }
        }
        // Filters asked for on the command line go on the first image.
        if !self.layers.start_with.is_empty() {
            let names = std::mem::take(&mut self.layers.start_with);
            let info = self.layers.source.as_ref().unwrap().info.clone();
            let st = self.layers.stacks.entry((id.0, id.1)).or_default();
            for n in names {
                let Some((fl, set)) = self.layers.reg.by_name(&n) else {
                    eprintln!("No filter called {n}");
                    continue;
                };
                let slow = fl.slow();
                let mut layer = Layer::new(fl, &info);
                for (i, v) in set {
                    layer.params[i] = v;
                }
                let lid = st.add(layer);
                self.layers.selected = Some(lid);
                if slow {
                    self.layers.slow_want.insert(lid);
                }
            }
            self.layers.dirty = true;
        }
        // Layers saved last time go back on their image, if it is the first one on screen.
        if let Some(w) = self.layers.waiting.take() {
            let src = self.layers.source.clone().unwrap();
            let fresh = self.layers.stacks.get(&(id.0, id.1)).is_none_or(|st| st.layers.is_empty());
            if fresh && src.path == w.file {
                if let Some(list) = saved::layers_from(&w.raw, &self.layers.reg, &src.info) {
                    let st = self.layers.stacks.entry((id.0, id.1)).or_default();
                    for l in list {
                        if l.on && l.filter.slow() {
                            self.layers.slow_want.insert(l.id);
                        }
                        st.add(l);
                    }
                    self.layers.dirty = true;
                }
            }
        }
        // The view asked for on the command line, once there is a layer to show it for.
        if self.layers.has_selection() {
            if let Some(name) = self.layers.start_view.take() {
                let own = self.layers.layer_views();
                let wanted = name.to_lowercase().replace('_', " ");
                for m in self.layers.view_modes() {
                    let n = match m {
                        ViewMode::Layer(k) => own.iter().find(|v| v.kind == k).map_or("", |v| v.name),
                        _ => m.name(),
                    };
                    if n.to_lowercase() == wanted {
                        self.layers.cmp.mode = m;
                    }
                }
            }
        }
        // A view of a layer's own that the selected layer doesn't offer goes back to After.
        if let ViewMode::Layer(k) = self.layers.cmp.mode {
            if !self.layers.layer_views().iter().any(|v| v.kind == k) {
                self.layers.cmp.mode = ViewMode::After;
            }
        }
        // Which two points of the stack to compare. Not while a video plays.
        let probe = if self.playing { None } else { self.layers.wanted_probe((id.0, id.1)) };
        if probe != self.layers.cmp.probe {
            self.layers.cmp.set_probe(probe);
            self.layers.cmp.shared = self.layers.shares_contrast((id.0, id.1));
            self.layers.dirty = true;
        }
        // The selected layer's extras use this frame's pixels and what the layer makes of them.
        // While a video plays they wait instead, as copying every frame would hold up playback.
        let tool_wants_frame = tool_needs_frame(self.layer_tools_active(), self.playing);
        if (self.layers.dirty || self.layers.released || tool_wants_frame) && self.layers.source_stale {
            self.layers.source = Some(self.layer_source(&s));
            self.layers.source_stale = false;
            self.layers.dirty |= tool_wants_frame;
        }
        // With Keep layers on, layers wait until the image has stayed on screen, so that holding a
        // key starts no work. Off, this is never true.
        let key_held = self.layers.follow.on && !self.layers.has_selection() && {
            use egui::Key::{ArrowDown, ArrowLeft, ArrowRight, ArrowUp};
            // On a video, Up and Down change the frame, not the image.
            let video = s.meta.frames > 1;
            let (sel, n) = (self.sel.unwrap_or(0), self.order.len());
            ctx.input(|i| ((i.key_down(ArrowRight) || (!video && i.key_down(ArrowDown))) && sel + 1 < n) || ((i.key_down(ArrowLeft) || (!video && i.key_down(ArrowUp))) && sel > 0))
        };
        let passing = self.layers.follow.passing(Instant::now(), key_held);
        let p = &mut self.layers;
        let src = p.source.clone().unwrap();
        let active = p.stacks.get(&(id.0, id.1)).map_or(0, |x| x.active());
        let stack: Vec<Layer> = if active > 0 { p.stacks[&(id.0, id.1)].layers.clone() } else { Vec::new() };
        if passing && active > 0 {
            ctx.request_repaint_after(follow::QUIET);
        } else if p.dirty || p.released {
            if active == 0 {
                p.clear_results();
                p.engine.clear();
                // No row is left with a Stop button for it.
                p.engine.stop_slow_of((id.0, id.1));
            } else {
                let settled = !p.dragging_slider;
                let layers = p.stacks[&(id.0, id.1)].layers.clone();
                let probe = p.cmp.probe;
                p.cmp.shared = p.shares_contrast((id.0, id.1));
                p.engine.submit_compare(src.clone(), &layers, p.view, settled, probe);
                #[cfg(feature = "dev")]
                crate::dev::trace::sent(|| Engine::content_of(&src, &layers), settled);
                p.waiting_full = true;
            }
            p.dirty = false;
            p.released = false;
        }
        // A video with layers is processed whole in the background. While a layer's slider is
        // being dragged only the current frame is live; the run restarts when the drag stops.
        let has_slow = stack.iter().any(|l| l.on && l.filter.slow());
        if !passing && !p.dragging_slider && !(has_slow && p.whole == Some(video::stack_key((id.0, id.1), &stack))) {
            // Keep a slow layer's result in step with its settings and the layers below it, on
            // the frame it was run on. It never starts by itself on another frame.
            let content = Engine::content_of(&src, &stack);
            // Slow layers that came with this image's copy start once it has stayed on screen.
            let now = Instant::now();
            let engine = &p.engine;
            for l in p.follow.slow_due((id.0, id.1), &stack, now, &|l| engine.slow_status(l).is_some_and(|x| x.complete)) {
                p.slow_want.insert(l);
            }
            if let Some(wait) = p.follow.slow_wait(&stack, now) {
                ctx.request_repaint_after(wait);
            }
            for l in stack.iter().filter(|l| l.on && l.filter.slow()) {
                let want = p.slow_want.remove(&l.id);
                let follow = p.slow_frame.get(&l.id) == Some(&f) && p.slow_issued.get(&l.id) != Some(&content);
                if want || follow {
                    p.engine.run_slow(l.id);
                    p.slow_issued.insert(l.id, content);
                    p.slow_frame.insert(l.id, f);
                }
            }
        }
        if passing && active > 0 {
            p.stop_video();
        } else if s.nframes > 1 && s.complete && active > 0 && p.runs_as_video((id.0, id.1), &stack) && p.video_key.is_none() && p.follow.video_waits(Instant::now()) {
            ctx.request_repaint_after(follow::VIDEO_QUIET);
        } else if s.nframes > 1 && s.complete && active > 0 && p.runs_as_video((id.0, id.1), &stack) {
            let key = video::stack_key((id.0, id.1), &stack);
            if p.dragging_slider {
                p.stop_video();
            } else if p.video_key != Some(key) {
                p.stop_video();
                let vs = VideoSource { file: (id.0, id.1), info: src.info.clone(), nframes: s.nframes, data: s.data.clone(), path: s.path.clone() };
                p.video.start(Arc::new(vs), &stack, f, key, has_slow);
                p.video_key = Some(key);
            }
            if p.video_key.is_some() {
                p.video.set_focus(f);
            }
        } else {
            p.stop_video();
        }
        // Settings layers take from others in the stack (a Bragg lattice gives Strain (GPA) its
        // two spots and Patch-PCA its automatic peak distance).
        if let Some(st) = p.stacks.get_mut(&(id.0, id.1)) {
            for (i, setting, want) in layers::links_due(&st.layers, &src.info) {
                let l = &mut st.layers[i];
                self.history.window_set((id.0, id.1), l.id, setting, &want);
                l.params[setting] = want;
                p.dirty = true;
            }
        }
        // A new fit of a slow layer may renumber a setting (Patch-PCA's components, and with
        // them the list left out): it follows what the fit found, once; a change made after that
        // stands.
        if let Some(st) = p.stacks.get_mut(&(id.0, id.1)) {
            for l in st.layers.iter_mut() {
                let Some(setting) = l.filter.renumbers().filter(|s| *s < l.params.len()) else { continue };
                let report = p.engine.slow_detail(l.id).and_then(|d| d.0.left_out.clone());
                if let Some(out) = refit_left_out(&mut p.left_out_taken, l.id, report, &l.params[setting].numbers()) {
                    let v = Value::Weights(out.iter().map(|n| *n as f64).collect());
                    self.history.window_set((id.0, id.1), l.id, setting, &v);
                    l.params[setting] = v;
                    p.dirty = true;
                }
            }
        }
        while let Some(r) = p.engine.poll() {
            if r.source == id && r.version == s.version && active > 0 {
                // The window has just computed this frame: the background run needn't.
                if let (true, Some(key), false) = (r.full, p.video_key, has_slow) {
                    if r.errors.is_empty() && r.content == Engine::content_of(&src, &stack) {
                        let st = video::FrameStats { sorted: Arc::new(r.sorted.clone()), hist: Arc::new(r.hist.clone()), hist_range: r.hist_range };
                        p.video.offer(key, f, r.plane.data.to_arc(), st);
                    }
                }
                p.take(r, &s);
            }
        }
        if p.video_key.is_some() {
            if let Some(d) = p.video.frame(f) {
                if p.video_frame.as_ref().is_none_or(|v| v.frame != f || !Arc::ptr_eq(&v.data, &d)) {
                    p.video_version += 1;
                    let reduced = reduced_for_gpu(&d, s.meta.w, s.meta.h, self.gpu.max_side as usize);
                    p.video_frame = Some(VideoFrame { frame: f, data: d, version: p.video_version, reduced });
                }
            }
        }
        p.cmp.step(&self.gpu);
        // Measurements are in the result's pixels: a crop, bin or rotate added, changed or
        // switched off moves them, so they go.
        let fin = layers::infos(p.stacks.get(&(id.0, id.1)).map_or(&[][..], |st| &st.layers), &src.info).pop().unwrap_or_else(|| src.info.clone());
        let now = (fin.w, fin.h, fin.scale);
        if p.result_frames.insert((id.0, id.1), now).is_some_and(|was| was != now) {
            self.measure_restore((id.0, id.1), Vec::new());
            self.marks.clear((id.0, id.1));
        }
        let p = &mut self.layers;
        // Show a full result once its copy on the GPU is complete.
        if let Some(l) = p.pending.clone() {
            let lid = (l.key, l.channel);
            if self.gpu.on_gpu(lid) {
                #[cfg(feature = "dev")]
                crate::dev::trace::on_card(l.key);
                p.full_stats = Some(Stats::of(&l));
                p.full = Some(l);
                p.pending = None;
                if !p.waiting_full {
                    p.preview = None;
                }
            } else if !p.offered {
                p.offered = true;
                self.gpu.offer(&l);
                ctx.request_repaint();
            }
        }
    }

    /// The view moved: previews should cover what is now on screen.
    pub(crate) fn layers_view_changed(&mut self, s: &Arc<Loaded>, rect: Rect, origin: Pos2, zoom: f32) {
        let z = zoom.max(1e-6);
        let v = ViewHint {
            x0: ((rect.left() - origin.x) / z).max(0.0),
            y0: ((rect.top() - origin.y) / z).max(0.0),
            x1: ((rect.right() - origin.x) / z).min(s.meta.w as f32),
            y1: ((rect.bottom() - origin.y) / z).min(s.meta.h as f32),
        };
        if self.layers.view != Some(v) {
            self.layers.view = Some(v);
        }
    }

    pub(crate) fn layers_section(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let info = self.layers.source.as_ref().map(|s| s.info.clone());
        let key = self.layers.source.as_ref().map(|s| (s.id.0, s.id.1));
        // Behind the rows: a click on empty space deselects.
        let area = ui.max_rect();
        let empty = ui.interact(area, ui.scope_id().with("layers background"), Sense::click());
        if matches!(self.arrows_now(), ArrowsOn::Layers | ArrowsOn::Slider(..)) {
            // The arrow keys are on the layers.
            ui.painter().line_segment([area.left_top() - Vec2::new(4.0, 0.0), area.left_bottom() - Vec2::new(4.0, 0.0)], Stroke::new(2.0, p.accent));
        }
        if empty.clicked() {
            let inside = empty.interact_pointer_pos().is_some_and(|q| self.layers.open_area.is_some_and(|r| r.contains(q)));
            if !inside {
                self.layers.deselect();
            }
        }
        ui.add_space(6.0);
        let (Some(k), Some(info)) = (key, info) else { return };
        // The same stack two ways: the list, or nodes with the levels a filter also reads.
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.selectable_label(self.layers.nodes, RichText::new("Nodes").size(11.0)).clicked() {
                    self.layers.nodes = true;
                }
                if ui.selectable_label(!self.layers.nodes, RichText::new("List").size(11.0)).clicked() {
                    self.layers.nodes = false;
                }
            });
        });
        if self.layers.nodes {
            self.layer_nodes(ui, k, &info);
        } else {
            self.layer_rows(ui, k, &info);
        }
        // What the engine is doing.
        ui.add_space(3.0);
        if let Some(st) = self.layers.video_key.and_then(|_| self.layers.video.status()) {
            let mb = st.bytes as f64 / (1u64 << 20) as f64;
            let t = match (st.limit, st.finished) {
                (Some(n), _) => format!("Video: {n} of {} frames kept  ·  limit {:.1} GB", st.total, st.budget as f64 / (1u64 << 30) as f64),
                (None, true) => format!("Video: {} frames  ·  {mb:.0} MB", st.total),
                (None, false) => format!("Video: {} of {} frames", st.done, st.total),
            };
            ui.label(RichText::new(t).size(11.0).color(p.text3));
            if let Some(e) = st.error {
                ui.label(RichText::new(e).size(11.0).color(p.warn));
            }
        }
        if let Some(fr) = self.layers.engine.progress().filter(|_| self.layers.waiting_full) {
            ui.horizontal(|ui| {
                if ui.small_button("Stop").clicked() {
                    self.layers.engine.stop_current();
                    self.layers.waiting_full = false;
                }
                ui.add(egui::ProgressBar::new(fr).desired_height(10.0).desired_width(ui.available_width()).text(RichText::new("Full resolution").size(10.0)));
            });
        }
    }

    /// Add this filter on top of the current image's stack and select it. False if there is no
    /// image to add it to.
    pub(crate) fn add_layer(&mut self, f: Arc<dyn Filter>) -> bool {
        let Some(src) = self.layers.source.clone() else { return false };
        let st = self.layers.stacks.entry((src.id.0, src.id.1)).or_default();
        let slow = f.slow();
        // On the image at the top of the stack, which a crop, bin or rotate may have changed.
        let top = layers::infos(&st.layers, &src.info).pop().unwrap_or_else(|| src.info.clone());
        let id = st.add(Layer::new(f, &top));
        self.layers.set_selection(vec![id]);
        self.layers.before = false;
        self.layers.dirty = true;
        if slow {
            // One click gives a fully automatic result, on the current frame.
            self.layers.slow_want.insert(id);
        }
        true
    }

    /// Put a model's filter (Noise2Void) in the image's stack with settings `set` (setting,
    /// value): in the place of one of the same filter already there, which would denoise the
    /// image a second time, else at the bottom, on the image as the model learnt it. Select it and
    /// run it. False if there is no image.
    pub(crate) fn use_model_filter(&mut self, f: Arc<dyn Filter>, set: &[(usize, Value)]) -> bool {
        let Some(src) = self.layers.source.clone() else { return false };
        let st = self.layers.stacks.entry((src.id.0, src.id.1)).or_default();
        let mut layer = Layer::new(f, &src.info);
        for (i, v) in set {
            if let Some(p) = layer.params.get_mut(*i) {
                *p = v.clone();
            }
        }
        let id = layer.id;
        match st.layers.iter().position(|l| l.filter.id() == layer.filter.id()) {
            Some(i) => st.layers[i] = layer,
            None => st.layers.insert(0, layer),
        }
        self.layers.set_selection(vec![id]);
        self.layers.before = false;
        self.layers.dirty = true;
        self.layers.slow_want.insert(id);
        true
    }

    /// Add a new layer of the same filter just above layer `below`, select it, and open its first
    /// view of its own (Patch-PCA's Peaks), if it has one.
    pub(crate) fn add_layer_above(&mut self, below: u64) {
        let Some(src) = self.layers.source.clone() else { return };
        let Some(st) = self.layers.stacks.get_mut(&(src.id.0, src.id.1)) else { return };
        let Some(i) = st.index(below) else { return };
        let f = st.layers[i].filter.clone();
        let input = layers::infos(&st.layers, &src.info).swap_remove(st.layers[..=i].iter().filter(|l| l.on).count());
        let id = st.add(Layer::new(f.clone(), &input));
        st.move_to(id, i + 1);
        self.layers.set_selection(vec![id]);
        self.layers.before = false;
        self.layers.dirty = true;
        if let Some(v) = f.views().first() {
            self.layers.cmp.mode = ViewMode::Layer(v.kind);
        }
        if f.slow() {
            self.layers.slow_want.insert(id);
        }
    }

    /// Every filter under its heading; clicking one adds it as a layer. Used by the Filters menu
    /// and by the tools bar when there is no room for a menu per group.
    pub(crate) fn filter_list(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        ui.set_min_width(200.0);
        let Some(src) = self.layers.source.clone() else { return };
        let (mut add, mut view) = (None, None::<fn(&mut App)>);
        for (k, (group, filters)) in self.layers.reg.grouped().into_iter().enumerate() {
            if k > 0 {
                ui.add_space(3.0);
            }
            ui.label(RichText::new(group).size(11.0).color(p.text3));
            for f in filters {
                // A filter added from a view of its own opens that view, as in the tools bar
                // (Noise2Void, trained there: added here it had no model and failed).
                let item = ui.add_enabled(f.available(&src.info), egui::Button::new(add_label(f.as_ref())));
                self.layers.rects.insert(format!("add_{}", f.id()), item.rect);
                if item.clicked() {
                    match filter_ui::of(f.as_ref()).and_then(|x| x.open_view).filter(|_| f.added_from_view()) {
                        Some(open) => view = Some(open),
                        None => add = Some(f),
                    }
                    ui.close();
                }
            }
        }
        if let Some(open) = view {
            open(self);
        } else if let Some(f) = add {
            self.add_layer(f);
        }
    }

    /// The image's radial FFT with the filter's response over it, and draggable cut-offs.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn response_plot(&mut self, ui: &mut egui::Ui, plot: &Plot, id: u64, k: (u64, usize), info: &ImageInfo, defs: &[ParamDef], vals: &mut Params, height: f32) -> (bool, bool, bool) {
        let p = self.pal;
        let (mut changed, mut dragging, mut released) = (false, false, false);
        let Some(src) = self.layers.source.clone() else { return (false, false, false) };
        let layers = self.layers.stacks[&k].layers.clone();
        let profile = if self.layers.source_stale { self.layers.engine.last_profile() } else { self.layers.engine.profile_for(&src, &layers, id) };
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), height), Sense::hover());
        let area = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.bottom() - 16.0));
        let painter = ui.painter_at(rect);
        painter.rect_filled(area, 3.0, p.bgv);
        let (fmin, fmax) = (1.0 / info.w.max(info.h).max(4) as f64, 0.5f64);
        let span = (fmax / fmin).ln();
        let to_x = |f: f64| area.left() + area.width() * ((f / fmin).ln() / span) as f32;
        let to_f = |x: f32| (fmin * (((x - area.left()) / area.width()) as f64 * span).exp()).clamp(fmin, fmax);
        // Dark where the filter removes.
        let columns = 120;
        for c in 0..columns {
            let (x0, x1) = (area.left() + area.width() * c as f32 / columns as f32, area.left() + area.width() * (c + 1) as f32 / columns as f32);
            let g = (plot.response)(to_f((x0 + x1) / 2.0));
            let a = ((1.0 - g) * 150.0) as u8;
            if a > 0 {
                painter.rect_filled(Rect::from_min_max(Pos2::new(x0, area.top()), Pos2::new(x1 + 0.5, area.bottom())), 0.0, Color32::from_black_alpha(a));
            }
        }
        if let Some(pr) = profile.as_ref().filter(|q| !q.power.is_empty()) {
            let (lo, hi) = pr.power.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            let h = (hi - lo).max(1e-3);
            let pts: Vec<Pos2> = pr.freq.iter().zip(&pr.power).filter(|(f, _)| **f as f64 >= fmin).map(|(f, v)| Pos2::new(to_x(*f as f64), area.bottom() - 2.0 - (v - lo) / h * (area.height() - 4.0))).collect();
            painter.add(egui::Shape::line(pts, Stroke::new(1.0, p.text2)));
        }
        let curve: Vec<Pos2> = (0..=160)
            .map(|i| {
                let x = area.left() + area.width() * i as f32 / 160.0;
                Pos2::new(x, area.bottom() - 2.0 - (plot.response)(to_f(x)) as f32 * (area.height() - 4.0))
            })
            .collect();
        painter.add(egui::Shape::line(curve, Stroke::new(1.6, p.accent)));
        // Frequency axis.
        let (scale, unit) = match info.nm_per_px() {
            Some(nm) => (1.0 / nm, "/nm"),
            None => (1.0, "/px"),
        };
        let (a, b) = ((fmin * scale).log10().ceil() as i32, (fmax * scale).log10().floor() as i32);
        for e in a..=b {
            let v = 10f64.powi(e);
            let x = to_x(v / scale);
            painter.line_segment([Pos2::new(x, area.bottom()), Pos2::new(x, area.bottom() + 3.0)], Stroke::new(1.0, p.text3));
            let t = if e >= 0 { format!("{v:.0}") } else { format!("{v}") };
            painter.text(Pos2::new(x, area.bottom() + 4.0), egui::Align2::CENTER_TOP, t, egui::FontId::proportional(10.0), p.text3);
        }
        painter.text(Pos2::new(area.right(), area.bottom() + 4.0), egui::Align2::RIGHT_TOP, unit, egui::FontId::proportional(10.0), p.text3);
        // Cut-offs: drag them.
        let px = info.px_len();
        for &pi in &plot.cutoffs {
            let Kind::Num { min, max, .. } = defs[pi].kind else { continue };
            let f = px / vals[pi].num();
            let x = to_x(f);
            let hit = Rect::from_center_size(Pos2::new(x, area.center().y), egui::vec2(12.0, area.height()));
            let r = ui.interact(hit, ui.scope_id().with(("cutoff", id, pi)), Sense::drag()).on_hover_cursor(egui::CursorIcon::ResizeHorizontal).on_hover_text(defs[pi].label);
            self.layers.rects.insert(format!("cut{pi}"), hit);
            let strong = r.hovered() || r.dragged();
            painter.line_segment([Pos2::new(x, area.top()), Pos2::new(x, area.bottom())], Stroke::new(if strong { 2.0 } else { 1.2 }, p.accent));
            painter.circle_filled(Pos2::new(x, area.top() + 5.0), if strong { 4.5 } else { 3.5 }, p.accent);
            if r.dragged() {
                if let Some(q) = r.interact_pointer_pos() {
                    vals[pi] = Value::Num((px / to_f(q.x)).clamp(min, max));
                    changed = true;
                }
                dragging = true;
            }
            released |= r.drag_stopped();
        }
        if let Some(q) = resp.hover_pos().filter(|q| area.contains(*q)) {
            let f = to_f(q.x);
            let text = format!("{}  ·  keeps {:.0} %", show_period(px / f, info), (plot.response)(f) * 100.0);
            painter.text(area.left_top() + egui::vec2(4.0, 2.0), egui::Align2::LEFT_TOP, text, egui::FontId::proportional(10.5), p.text);
        }
        (changed, dragging, released)
    }

    /// A layer's settings. Returns whether they changed, are being dragged, or were released.
    #[allow(clippy::too_many_arguments)]
    fn layer_controls(&mut self, ui: &mut egui::Ui, k: (u64, usize), info: &ImageInfo, id: u64, filter: &Arc<dyn Filter>, defs: &[ParamDef], vals: &mut Params, show: Show) -> (bool, bool, bool) {
        let p = self.pal;
        let (mut changed, mut dragging, mut released) = (false, false, false);
        let main = filter.main_settings();
        let bar = show == Show::Bar;
        // The plot, then the settings. In the bar they sit side by side. A filter with its plot in
        // its row (the FFT filter) has it there, over its settings.
        let in_row = filter.plot_in_row();
        let side = filter.plot(vals, info).is_some() && if in_row { show == Show::Main } else { show != Show::Main };
        // Which settings show now, for the pairs drawn as one slider with two handles.
        let showing: Vec<bool> = defs.iter().map(|d| d.show_if.is_none_or(|(c, allowed)| allowed.contains(&vals[c].choice()))).collect();
        let pairs = filter.range_pairs();
        let mut all = |ui: &mut egui::Ui, with_plot: bool| {
            if with_plot {
                if let Some(plot) = filter.plot(vals, info) {
                    // Shorter in a row, where the settings follow under it.
                    let h = if show == Show::Main { 84.0 } else { 124.0 };
                    let (c, d, r) = self.response_plot(ui, &plot, id, k, info, defs, vals, h);
                    changed |= c;
                    dragging |= d;
                    released |= r;
                }
                return;
            }
            for (pi, d) in defs.iter().enumerate() {
                let wanted = match show {
                    Show::All => true,
                    Show::Main => main.contains(&pi),
                    Show::Bar => !main.contains(&pi),
                };
                if !wanted {
                    continue;
                }
                if let Some((c, allowed)) = d.show_if {
                    if !allowed.contains(&vals[c].choice()) {
                        continue;
                    }
                }
                // Two settings of a pair, both showing: one slider with two handles, drawn at the
                // first of them.
                if pairs.iter().any(|&(a, b)| b == pi && showing[a]) {
                    continue;
                }
                if let Some(&(a, b)) = pairs.iter().find(|&&(a, b)| a == pi && showing[b]) {
                    let mut pair = |ui: &mut egui::Ui| self.range_control(ui, id, info, defs, vals, a, b);
                    let (c, d2, r) = if bar {
                        ui.allocate_ui_with_layout(egui::vec2(BAR_CELL, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                            ui.set_width(BAR_CELL);
                            pair(ui)
                        })
                        .inner
                    } else {
                        pair(ui)
                    };
                    changed |= c;
                    dragging |= d2;
                    released |= r;
                    continue;
                }
                // In the bar each setting has a cell of its own, side by side.
                let mut one = |ui: &mut egui::Ui| match &d.kind {
                    Kind::Num { min, max, log, int, unit } => {
                        let mut v = vals[pi].num();
                        let text = match unit {
                            Unit::Length => show_len(v, info),
                            Unit::Period => show_period(v, info),
                            Unit::Px if *int => format!("{v:.0} px"),
                            Unit::Px => format!("{v:.1} px"),
                            Unit::None if *int => format!("{v:.0}"),
                            Unit::None => format!("{v:.2}"),
                        };
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(d.label).size(12.0).color(p.text2));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(RichText::new(text).size(12.0));
                            });
                        });
                        ui.spacing_mut().slider_width = ui.available_width() - 2.0;
                        let mut s = egui::Slider::new(&mut v, *min..=*max).show_value(false).logarithmic(*log);
                        if *int {
                            s = s.integer();
                        }
                        let r = ui.add(s);
                        self.slider_for_arrows(ui, r.rect, id, pi);
                        self.layers.rects.insert(format!("slider{pi}"), r.rect);
                        self.open_followed_view(id, filter, pi, &r);
                        dragging |= r.dragged();
                        released |= r.drag_stopped();
                        if r.changed() {
                            vals[pi] = Value::Num(v);
                            changed = true;
                        }
                    }
                    Kind::Auto { min, max, log, int, unit } => {
                        let is_auto = vals[pi].num().is_nan();
                        // What Auto chose: worked out at once by the tool if it can (Patch-PCA's
                        // peak settings), otherwise reported by the last run.
                        let source = self.layers.source.as_ref().map(|x| x.id);
                        let live = self.layers.extras.shown_for(id, source).and_then(|d| d.data.values.iter().find(|q| q.0 == pi).map(|q| q.1));
                        let found = live.or_else(|| self.layers.engine.slow_detail(id).and_then(|x| x.0.values.iter().find(|q| q.0 == pi).map(|q| q.1)));
                        let mut v = if is_auto { found.unwrap_or(if *log { (min * max).sqrt() } else { (min + max) / 2.0 }) } else { vals[pi].num() };
                        let text = match (is_auto && found.is_none(), unit, *int) {
                            (true, ..) => "…".to_string(),
                            (_, Unit::Length, _) => show_len(v, info),
                            (_, Unit::Period, _) => show_period(v, info),
                            (_, Unit::Px, true) => format!("{v:.0} px"),
                            (_, Unit::Px, false) => format!("{v:.1} px"),
                            (_, _, true) => format!("{v:.0}"),
                            _ => format!("{v:.2}"),
                        };
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(d.label).size(12.0).color(p.text2));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.selectable_label(is_auto, RichText::new("Auto").size(11.0)).clicked() {
                                    vals[pi] = if is_auto { Value::Num(v) } else { Value::Num(f64::NAN) };
                                    changed = true;
                                    released = true;
                                }
                                ui.label(RichText::new(text).size(12.0).color(if is_auto { p.text2 } else { p.text }));
                            });
                        });
                        ui.spacing_mut().slider_width = ui.available_width() - 2.0;
                        let mut s = egui::Slider::new(&mut v, *min..=*max).show_value(false).logarithmic(*log);
                        if *int {
                            s = s.integer();
                        }
                        let r = ui.add(s);
                        self.slider_for_arrows(ui, r.rect, id, pi);
                        self.layers.rects.insert(format!("slider{pi}"), r.rect);
                        self.open_followed_view(id, filter, pi, &r);
                        dragging |= r.dragged();
                        released |= r.drag_stopped();
                        // Only the user's hand ends Auto: a slider rounding its value doesn't.
                        if r.changed() && (r.dragged() || r.drag_started() || r.clicked()) {
                            vals[pi] = Value::Num(v);
                            changed = true;
                        }
                        if let Some(n) = filter.in_pixels(pi, if is_auto && found.is_none() { f64::NAN } else { v }, info) {
                            ui.label(RichText::new(format!("{n} px")).size(11.0).color(p.text3));
                        }
                    }
                    Kind::Choice(opts) => {
                        if !d.label.is_empty() {
                            ui.label(RichText::new(d.label).size(12.0).color(p.text2));
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
                            let cur = vals[pi].choice();
                            for (o, name) in opts.iter().enumerate() {
                                if ui.selectable_label(cur == o, *name).clicked() && cur != o {
                                    vals[pi] = Value::Choice(o);
                                    changed = true;
                                    released = true;
                                }
                            }
                        });
                    }
                    Kind::Flags(opts) => {
                        ui.label(RichText::new(d.label).size(12.0).color(p.text2));
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
                            let cur = vals[pi].choice();
                            for (o, name) in opts.iter().enumerate() {
                                let on = cur >> o & 1 == 1;
                                if ui.selectable_label(on, *name).clicked() {
                                    vals[pi] = Value::Choice(cur ^ (1 << o));
                                    changed = true;
                                    released = true;
                                }
                            }
                        });
                    }
                    Kind::Typed { min, max, suffix } => {
                        let mut v = vals[pi].num();
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(d.label).size(12.0).color(p.text2));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let r = ui.add(egui::DragValue::new(&mut v).range(*min..=*max).suffix(*suffix).speed(0.1).max_decimals(3));
                                if r.changed() {
                                    vals[pi] = Value::Num(v);
                                    changed = true;
                                    released |= !r.dragged();
                                }
                                dragging |= r.dragged();
                                released |= r.drag_stopped();
                            });
                        });
                    }
                    Kind::Points => {}
                    Kind::Level => {
                        // The levels below this layer, bottom first: the image itself, then the
                        // result of each layer switched on. The last is this layer's own input.
                        let mut names = vec!["Original".to_string()];
                        if let Some(st) = self.layers.stacks.get(&k) {
                            for l in st.layers.iter().take_while(|l| l.id != id).filter(|l| l.on) {
                                names.push(format!("After {}", l.filter.name()));
                            }
                        }
                        let last = names.len() - 1;
                        if last > 0 {
                            names[last] += " (this filter's input)";
                        }
                        let cur = vals[pi].choice().min(last);
                        ui.label(RichText::new(d.label).size(12.0).color(p.text2));
                        let mut pick = cur;
                        egui::ComboBox::from_id_salt(("level", id, pi)).width(ui.available_width() - 4.0).selected_text(names[cur].as_str()).show_ui(ui, |ui| {
                            for (j, n) in names.iter().enumerate() {
                                ui.selectable_value(&mut pick, j, n.as_str());
                            }
                        });
                        if pick != cur {
                            vals[pi] = Value::Choice(pick);
                            changed = true;
                            released = true;
                        }
                    }
                    Kind::Weights => {
                        let Value::Weights(ws) = &mut vals[pi] else { return };
                        ui.label(RichText::new(d.label).size(12.0).color(p.text2));
                        for (c, w) in ws.iter_mut().enumerate() {
                            let name = info.channels.get(c).cloned().unwrap_or_else(|| format!("Channel {}", c + 1));
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(name).size(12.0).color(p.text2));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(RichText::new(format!("{w:.2}")).size(12.0));
                                });
                            });
                            ui.spacing_mut().slider_width = ui.available_width() - 2.0;
                            let r = ui.add(egui::Slider::new(w, -2.0..=2.0).show_value(false));
                            dragging |= r.dragged();
                            released |= r.drag_stopped();
                            changed |= r.changed();
                        }
                    }
                };
                if bar {
                    ui.allocate_ui_with_layout(egui::vec2(BAR_CELL, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                        ui.set_width(BAR_CELL);
                        one(ui)
                    });
                } else {
                    one(ui);
                }
            }
        };
        if bar {
            ui.horizontal_top(|ui| {
                if side {
                    let w = (ui.available_width() * 0.5).min(BAR_PLOT);
                    ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                        ui.set_width(w);
                        all(ui, true)
                    });
                    ui.add_space(16.0);
                }
                ui.vertical(|ui| {
                    // Cells side by side, tops in line, wrapping onto a new row when full.
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::TOP).with_main_wrap(true), |ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(20.0, 10.0);
                        all(ui, false)
                    });
                });
            });
        } else {
            if side {
                all(ui, true);
            }
            all(ui, false);
        }
        // With no settings bar, its switch for the drawing over the FFT is in the row.
        if in_row && show == Show::Main && filter.fft_overlay() {
            let mut on = !self.layers.extras.hide_mask;
            if ui.checkbox(&mut on, RichText::new("Show on FFT").size(12.0)).changed() {
                self.layers.extras.hide_mask = !on;
            }
        }
        if filter.slow() && show != Show::Main {
            let (c, r) = self.slow_controls(ui, k, id, &filter.name().to_string(), vals, show == Show::All);
            changed |= c;
            released |= r;
        }
        if show != Show::Bar {
            if let Some(n) = self.layers.notes.get(&id).filter(|_| !self.layers.errors.contains_key(&id)) {
                ui.add_space(3.0);
                ui.label(RichText::new(n.as_str()).size(11.5).color(p.text2));
            }
        }
        (changed, dragging, released)
    }

    /// Two settings, a smaller and a larger length, as one slider with two handles: the FFT
    /// filter's band. A handle is dragged, or a click on the track moves the nearer one; the two
    /// never cross. Returns whether they changed, are being dragged, or were let go.
    #[allow(clippy::too_many_arguments)]
    fn range_control(&mut self, ui: &mut egui::Ui, id: u64, info: &ImageInfo, defs: &[ParamDef], vals: &mut Params, a: usize, b: usize) -> (bool, bool, bool) {
        let p = self.pal;
        let (Kind::Num { min, max, log, .. }, Kind::Num { .. }) = (&defs[a].kind, &defs[b].kind) else { return (false, false, false) };
        let (min, max, log) = (*min, *max, *log);
        let (mut lo, mut hi) = (vals[a].num().min(vals[b].num()), vals[a].num().max(vals[b].num()));
        let short = |v: f64| match defs[a].kind {
            Kind::Num { unit: Unit::Period, .. } => show_period(v, info).split(" · ").next().unwrap_or("").to_string(),
            Kind::Num { unit: Unit::Length, .. } => show_len(v, info),
            _ => format!("{v:.2}"),
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new("Kept").size(12.0).color(p.text2));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("{} – {}", short(lo), short(hi))).size(12.0));
            });
        });
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width() - 2.0, 20.0), Sense::click_and_drag());
        self.layers.rects.insert(format!("range{a}"), rect);
        let track = rect.shrink2(egui::vec2(7.0, 0.0));
        let to_t = |v: f64| if log { (v / min).ln() / (max / min).ln() } else { (v - min) / (max - min) };
        let from_t = |t: f64| if log { min * (max / min).powf(t) } else { min + t * (max - min) };
        let x_of = |v: f64| track.left() + track.width() * to_t(v).clamp(0.0, 1.0) as f32;
        let v_at = |x: f32| from_t((((x - track.left()) / track.width().max(1.0)) as f64).clamp(0.0, 1.0));
        // Which handle the drag holds: the nearer one where it began.
        let held_id = ui.make_persistent_id(("range handle", id, a));
        let nearer_hi = |x: f32| (x - x_of(hi)).abs() < (x - x_of(lo)).abs() || (x_of(hi) - x_of(lo)).abs() < 1.0 && x > x_of(hi);
        if resp.drag_started() {
            if let Some(q) = ui.input(|i| i.pointer.press_origin()) {
                ui.data_mut(|d| d.insert_temp(held_id, nearer_hi(q.x)));
            }
        }
        let gap = |v: f64| if log { v * 1.02 } else { v + (max - min) * 0.01 };
        let ungap = |v: f64| if log { v / 1.02 } else { v - (max - min) * 0.01 };
        let mut moved = false;
        if let Some(q) = resp.interact_pointer_pos().filter(|_| resp.dragged() || resp.clicked()) {
            let upper = if resp.clicked() { nearer_hi(q.x) } else { ui.data(|d| d.get_temp(held_id)).unwrap_or(false) };
            let v = v_at(q.x);
            if upper {
                hi = v.max(gap(lo)).min(max);
            } else {
                lo = v.min(ungap(hi)).max(min);
            }
            moved = true;
        }
        let painter = ui.painter_at(rect.expand(2.0));
        let y = rect.center().y;
        painter.line_segment([egui::pos2(track.left(), y), egui::pos2(track.right(), y)], Stroke::new(3.0, p.line2));
        painter.line_segment([egui::pos2(x_of(lo), y), egui::pos2(x_of(hi), y)], Stroke::new(3.0, p.accent));
        for v in [lo, hi] {
            painter.circle_filled(egui::pos2(x_of(v), y), 6.0, p.text);
            painter.circle_stroke(egui::pos2(x_of(v), y), 6.0, Stroke::new(1.5, p.accent));
        }
        let changed = moved && (lo != vals[a].num() || hi != vals[b].num());
        if changed {
            vals[a] = Value::Num(lo);
            vals[b] = Value::Num(hi);
        }
        (changed, resp.dragged(), resp.drag_stopped() || resp.clicked())
    }

    /// Starting to drag a setting one of the selected layer's own views follows puts that view on
    /// screen (Patch-PCA's peak settings open Peaks). It stays there after the drag.
    fn open_followed_view(&mut self, id: u64, filter: &Arc<dyn Filter>, pi: usize, r: &egui::Response) {
        if !r.drag_started() || self.layers.selected != Some(id) {
            return;
        }
        if let Some(v) = filter.views().iter().find(|v| v.follows.contains(&pi)) {
            self.layers.cmp.mode = ViewMode::Layer(v.kind);
        }
    }

    /// A slider the arrows can belong to: record where it is, and outline it while they do.
    fn slider_for_arrows(&mut self, ui: &egui::Ui, r: Rect, id: u64, pi: usize) {
        self.arrow_area(r, ArrowsOn::Slider(id, pi));
        if self.arrows_now() == ArrowsOn::Slider(id, pi) {
            ui.painter().rect_stroke(r.expand2(egui::vec2(3.0, 2.0)), 3.0, Stroke::new(1.0, self.pal.accent), egui::StrokeKind::Outside);
        }
    }

    /// Left or Right on a layer: one small step of one of its settings, the main one unless `pi`
    /// names another. A setting on Auto starts from the value the program chose.
    pub(crate) fn nudge_setting(&mut self, pi: Option<usize>, up: bool) {
        let Some(mut o) = self.open_layer() else { return };
        let Some(pi) = pi.or_else(|| o.filter.main_settings().first().copied()) else { return };
        let Some(d) = o.defs.get(pi) else { return };
        o.vals[pi] = match &d.kind {
            Kind::Num { min, max, log, int, .. } | Kind::Auto { min, max, log, int, .. } => {
                let mut v = o.vals[pi].num();
                if v.is_nan() {
                    let found = self.layers.engine.slow_detail(o.id).and_then(|x| x.0.values.iter().find(|q| q.0 == pi).map(|q| q.1));
                    let Some(f) = found else { return };
                    v = f;
                }
                Value::Num(nudged(v, *min, *max, *log, *int, up))
            }
            Kind::Choice(opts) if !opts.is_empty() => {
                let c = o.vals[pi].choice() as isize + if up { 1 } else { -1 };
                Value::Choice(c.clamp(0, opts.len() as isize - 1) as usize)
            }
            _ => return,
        };
        self.apply_settings(&o, (true, false, true));
    }

    /// Run and Stop for a slow layer, its progress, the scree plot and the peaks overlay.
    fn slow_controls(&mut self, ui: &mut egui::Ui, k: (u64, usize), id: u64, name: &str, vals: &mut Params, with_run: bool) -> (bool, bool) {
        let p = self.pal;
        let (mut changed, mut released) = (false, false);
        let frames = self.shown.as_ref().map_or(1, |s| s.nframes);
        let frame = self.frame.min(frames.saturating_sub(1));
        let status = self.layers.engine.slow_status(id);
        let detail = self.layers.engine.slow_detail(id);
        let layers = self.layers.stacks[&k].layers.clone();
        let stack_key = video::stack_key(k, &layers);
        let whole = self.layers.whole == Some(stack_key);
        ui.add_space(3.0);
        let running = status.as_ref().is_some_and(|x| x.running && x.current);
        if !with_run {
            // The row itself has Run, Stop and the progress.
        } else if running {
            let fraction = detail.as_ref().map_or(0.0, |d| d.1);
            ui.horizontal(|ui| {
                if ui.small_button("Stop").clicked() {
                    self.layers.engine.stop_slow(id);
                }
                ui.add(egui::ProgressBar::new(fraction).desired_height(10.0).desired_width(ui.available_width()).text(RichText::new(name).size(10.0)));
            });
        } else if !whole {
            ui.horizontal(|ui| {
                let label = if frames > 1 { format!("Run on frame {}", frame + 1) } else { "Run".to_string() };
                if ui.small_button(label).clicked() {
                    self.layers.slow_issued.remove(&id);
                    self.layers.slow_want.insert(id);
                }
            });
        }
        if frames > 1 {
            ui.horizontal(|ui| {
                if !whole {
                    if ui.small_button(format!("Run on all {frames} frames")).clicked() {
                        self.layers.engine.stop_slow(id);
                        self.layers.whole = Some(stack_key);
                        self.layers.dirty = true;
                    }
                } else if self.layers.video.status().is_some_and(|x| !x.finished) {
                    let paused = self.layers.video.is_paused();
                    if ui.small_button(if paused { "Resume" } else { "Stop" }).clicked() {
                        self.layers.video.set_paused(!paused);
                    }
                }
            });
        }
        if let Some(e) = detail.as_ref().and_then(|d| d.2.clone()) {
            ui.label(RichText::new(e).size(11.5).color(p.warn));
        }
        let current = status.as_ref().is_some_and(|x| x.current);
        if let Some((report, _, _)) = &detail {
            if current && !report.text.is_empty() {
                ui.label(RichText::new(&report.text).size(11.5).color(p.text2));
            }
            // In the settings bar (no Run here) it goes beside the components instead.
            if !report.scree.is_empty() && with_run {
                if let Some(n) = scree_plot(ui, &p, &report.scree, report.used, report.suggested) {
                    vals[pca_layer::COMPONENTS_PARAM] = Value::Num(n as f64);
                    changed = true;
                    released = true;
                }
            }
        }
        (changed, released)
    }
}

/// What to say about a slow layer's result on this frame. A layer without one passes its input
/// through, which would otherwise look as if it had removed nothing.
fn slow_note(name: &str, status: Option<SlowStatus>, wanted: bool) -> Option<String> {
    match status {
        Some(x) if x.current && x.running && x.iterations == 0 => Some(format!("{name}: running")),
        Some(x) if x.current && x.running && !x.complete => Some(format!("{name}: preview, running")),
        Some(x) if x.current && !x.complete && x.iterations > 0 => Some(format!("{name}: preview only")),
        Some(x) if x.current && !x.running && x.iterations == 0 => Some(format!("{name}: no result")),
        Some(x) if x.current => None,
        _ if wanted => None,
        _ => Some(format!("{name}: not run")),
    }
}

/// Whether the open tool window needs the pixels of the frame on screen now.
fn tool_needs_frame(open: bool, playing: bool) -> bool {
    open && !playing
}

/// Whether moving to another frame can skip copying it for the layers.
fn frame_copy_avoidable(active: usize, complete: bool, dragging: bool, runs_whole: bool) -> bool {
    active == 0 || (complete && !dragging && runs_whole)
}

/// Bars of the variance per component on a log scale. Returns a component count if clicked.
fn scree_plot(ui: &mut egui::Ui, p: &Pal, scree: &[f64], used: usize, suggested: usize) -> Option<usize> {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 84.0), Sense::click());
    let area = Rect::from_min_max(rect.min + Vec2::new(0.0, 2.0), rect.max - Vec2::new(0.0, 2.0));
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, p.bgv);
    let logs: Vec<f64> = scree.iter().map(|v| v.max(1e-12).log10()).collect();
    let (lo, hi) = logs.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let span = (hi - lo).max(1e-6);
    let n = scree.len();
    let bw = area.width() / n as f32;
    for (i, v) in logs.iter().enumerate() {
        let t = (((v - lo) / span) as f32 * 0.92 + 0.08) * area.height();
        let x = area.left() + i as f32 * bw;
        let bar = Rect::from_min_max(Pos2::new(x + 0.5, area.bottom() - t), Pos2::new(x + bw.max(1.5) - 0.5, area.bottom()));
        painter.rect_filled(bar, 0.0, if i < used { p.accent } else { p.text3 });
    }
    if suggested > 0 && suggested <= n {
        let x = area.left() + suggested as f32 * bw;
        painter.line_segment([Pos2::new(x, area.top()), Pos2::new(x, area.bottom())], Stroke::new(1.0, p.text2));
    }
    let at = |q: Pos2| (((q.x - area.left()) / bw).floor().max(0.0) as usize + 1).min(n);
    let resp = match resp.hover_pos() {
        Some(q) => {
            let c = at(q);
            resp.on_hover_text(format!("Component {c}: {:.3} %", scree[c - 1] * 100.0))
        }
        None => resp,
    };
    if resp.clicked() { resp.interact_pointer_pos().map(at) } else { None }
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
    s_info(s).nm_per_px()
}

fn s_info(s: &Loaded) -> ImageInfo {
    ImageInfo { w: s.meta.w, h: s.meta.h, scale: s.meta.scale, unit: s.meta.unit.clone(), channels: s.meta.channels.clone(), channel: s.channel, timing: s.meta.timing.clone() }
}

/// What Residual says across a crop, bin or rotate.
pub(crate) const NO_RESIDUAL: &str = "none across a size change";

/// The view a filter opens on when its layer is selected ([`Filter::opens_on`]).
pub(crate) fn opens_on(f: &dyn Filter) -> ViewMode {
    match f.opens_on() {
        OpensOn::Beside => ViewMode::SplitImage,
        OpensOn::BesideFft => ViewMode::SplitFft,
        OpensOn::Removed => ViewMode::Residual,
        OpensOn::After => ViewMode::After,
    }
}

/// A filter's item in the Add menus: its name, with "…" when it opens a view of its own.
pub(crate) fn add_label(f: &dyn Filter) -> String {
    if f.added_from_view() { format!("{}…", f.name()) } else { f.name().to_string() }
}

#[cfg(test)]
mod tests {
    use super::{LayerPanel, SlowStatus, frame_copy_avoidable, opens_on, reduced_for_gpu, refit_left_out, slow_note};
    use std::collections::HashMap;
    use crate::compare::ViewMode;

    mod sizes {
        use super::super::{LayerPanel, Which, s_info};
        use fsb_engine::layers::engine::{Probe, Published, Source};
        use fsb_engine::layers::geometry::{Bin, Crop};
        use fsb_engine::layers::{Filter, Layer, Plane, Value};
        use fsb_engine::loader::Loaded;
        use std::sync::Arc;

        /// An 8 x 6 image of 0.1 nm pixels, 0 to 47, on screen with no layers yet.
        fn panel(key: u64) -> (LayerPanel, Arc<Loaded>) {
            let meta = fsb_engine::thumb::ThumbMeta { w: 8, h: 6, frames: 1, scale: Some(0.1), unit: "nm".into(), ..Default::default() };
            let data: Vec<f32> = (0..48).map(|v| v as f32).collect();
            let raw = Arc::new(Loaded { key, channel: 0, path: Default::default(), meta, data: Arc::new(data.clone()), nframes: 1, small: Vec::new(), small_wh: (0, 0), complete: true, shown_now: false, sorted: Vec::new(), hist: Vec::new(), hist_range: (0.0, 1.0), read_ms: 0.0, stats_ms: 0.0, version: 0 });
            let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
            p.source = Some(Arc::new(Source { id: (key, 0, 0), version: 0, info: s_info(&raw), plane: Plane::new(8, 6, data), path: Default::default() }));
            (p, raw)
        }

        fn add(p: &mut LayerPanel, key: u64, f: Arc<dyn Filter>, params: Option<Vec<Value>>) -> u64 {
            let info = p.source.as_ref().unwrap().info.clone();
            let mut l = Layer::new(f, &info);
            if let Some(v) = params {
                l.params = v;
            }
            p.stacks.entry((key, 0)).or_default().add(l)
        }

        /// The engine's full result of a stack, as it hands it over.
        fn result(p: &LayerPanel, plane: Plane) -> Published {
            let src = p.source.clone().unwrap();
            let st = &p.stacks[&(src.id.0, 0)];
            let info = fsb_engine::layers::infos(&st.layers, &src.info).pop().unwrap();
            Published { source: src.id, version: 0, key: 77, content: 0, full: true, rect: [0, 0, info.w, info.h], info, plane, step: 1, sorted: vec![0.0, 1.0], hist: vec![0; 256], hist_range: (0.0, 1.0), small: (Vec::new(), (0, 0)), ms: 0.0, at: std::time::Instant::now(), cached: false, work_ms: 0.0, passed_through: false, errors: Vec::new(), notes: Vec::new(), compare: None }
        }

        #[test]
        fn a_binned_result_is_shown_measured_and_labelled_in_its_own_pixels() {
            let (mut p, raw) = panel(1);
            let bin = add(&mut p, 1, Arc::new(Bin), None);
            let at = p.frame_info(Which::Final, &raw);
            assert_eq!((at.w, at.h, at.scale), (4, 3, Some(0.2)));
            // Until the result comes, the original's pixels go to the FFT and measuring, labelled as
            // the original: never its buffer with the result's size.
            let (_, px) = p.final_pixels(&raw, 0);
            assert_eq!((px.w, px.h, px.nm_per_px), (8, 6, Some(0.1)));
            // The result: its own size and pixel size, for the GPU copy, the view and the scale bar.
            p.take(result(&p, Plane::new(4, 3, vec![5.0; 12])), &raw);
            let l = p.pending.take().unwrap();
            assert_eq!((l.meta.w, l.meta.h, l.meta.scale, l.data.len()), (4, 3, Some(0.2), 12));
            p.full = Some(l);
            let (_, px) = p.final_pixels(&raw, 0);
            assert_eq!((px.w, px.h, px.nm_per_px, px.frame().map(|f| f.len())), (4, 3, Some(0.2), Some(12)));
            // The value under the pointer: inside the result, or nothing; never past its end.
            assert_eq!(p.value_at(3, 2), Some(5.0));
            assert_eq!(p.value_at(7, 5), None);
            assert_eq!(p.value_at(4, 0), None);
            // A layer added above works on the binned image; the bin itself on the original.
            let src = p.source.as_ref().unwrap().info.clone();
            let above = add(&mut p, 1, Arc::new(Crop), None);
            assert_eq!(p.layer_input((1, 0), above, &src).w, 4);
            assert_eq!(p.layer_input((1, 0), bin, &src).w, 8);
            // A series with it is worked out frame by frame as shown, not as a whole video.
            let layers = p.stacks[&(1, 0)].layers.clone();
            assert!(!p.runs_as_video((1, 0), &layers));
        }

        #[test]
        fn split_halves_across_a_bin_show_the_same_place() {
            let (mut p, raw) = panel(2);
            add(&mut p, 2, Arc::new(Bin), None);
            p.cmp.set_probe(Some(Probe { before: 0, after: 1 }));
            let (b, a) = (p.frame_info(Which::Before, &raw), p.frame_info(Which::After, &raw));
            assert_eq!(((b.w, b.h), (a.w, a.h)), ((8, 6), (4, 3)));
            assert_eq!(p.frame_info(Which::Residual, &raw).w, 4);
            // The After half follows the Before half: the same place, its pixels shown twice as large.
            let first = crate::pane::PanZoom { zoom: 2.0, center: eframe::egui::vec2(4.0, 2.0), fit: false };
            let v = p.split_view(first, &raw).unwrap();
            assert_eq!((v.zoom, v.center, v.fit), (4.0, eframe::egui::vec2(2.0, 1.0), false));
            assert_eq!(p.map_split([4.0, 2.0], &raw, false), Some([2.0, 1.0]));
            assert_eq!(p.map_split([2.0, 1.0], &raw, true), Some([4.0, 2.0]));
            // Halves of one size share the view as they always did.
            p.cmp.set_probe(Some(Probe { before: 1, after: 1 }));
            assert!(p.split_view(first, &raw).is_none());
        }

        #[test]
        fn a_selected_crop_shows_what_it_keeps_on_its_input() {
            let (mut p, raw) = panel(3);
            let crop = add(&mut p, 3, Arc::new(Crop), Some(vec![Value::Num(1.0), Value::Num(2.0), Value::Num(5.0), Value::Num(3.0)]));
            p.selected = Some(crop);
            let input = s_info(&raw);
            assert_eq!(p.kept_outline(&input), Some(vec![[1.0, 2.0], [6.0, 2.0], [6.0, 5.0], [1.0, 5.0]]));
            // Not on a version of another size.
            let out = p.frame_info(Which::Final, &raw);
            assert_eq!((out.w, out.h), (5, 3));
            assert_eq!(p.kept_outline(&out), None);
        }
    }

    #[test]
    fn every_filter_opens_on_a_view_and_its_choice_is_deliberate() {
        let reg = fsb_engine::layers::Registry::builtin();
        for (_, fs) in reg.grouped() {
            for f in fs {
                let m = opens_on(f.as_ref());
                // Only these keep After: Bragg (its own layout) and outputs of another quantity.
                if m == ViewMode::After {
                    assert!(["bragg", "gpa", "sobel", "entropy", "mix"].contains(&f.id()), "{} opens on After", f.id());
                }
            }
        }
        // The list the window kept before each filter said for itself.
        for f in &reg.filters {
            let was = match f.id() {
                "gaussian" | "median" | "local_wiener" | "nlm" | "despike" | "scanlines" | "mains" | "clahe" | "patch_pca" | "noise2void" | "mask" | "blend" | "crop" | "bin" | "rotate" => ViewMode::SplitImage,
                "fft" | "fourier_noise" => ViewMode::SplitFft,
                "flatten" => ViewMode::Residual,
                _ => ViewMode::After,
            };
            assert_eq!(opens_on(f.as_ref()), was, "{}", f.id());
        }
    }

    #[test]
    fn a_frame_over_the_texture_limit_gets_a_copy_that_fits() {
        assert!(reduced_for_gpu(&vec![1.0; 8192 * 2], 8192, 2, 8192).is_none());
        let r = reduced_for_gpu(&vec![1.0; 9000 * 4], 9000, 4, 8192).unwrap();
        assert_eq!((r.step, r.w, r.h), (2, 4500, 2));
        assert!(r.data.iter().all(|v| (*v - 1.0).abs() < 1e-6));
        // Exactly twice the limit, and just over it.
        assert_eq!(reduced_for_gpu(&vec![0.0; 16384], 16384, 1, 8192).unwrap().w, 8192);
        assert!(reduced_for_gpu(&vec![0.0; 16385], 16385, 1, 8192).unwrap().w <= 8192);
    }

    #[test]
    fn a_slow_layer_without_a_final_result_is_named() {
        let st = |running, iterations, current, complete| Some(SlowStatus { running, iterations, current, complete });
        assert_eq!(slow_note("PCA", None, false).unwrap(), "PCA: not run");
        assert_eq!(slow_note("PCA", None, true), None);
        assert_eq!(slow_note("PCA", st(true, 0, true, false), false).unwrap(), "PCA: running");
        assert_eq!(slow_note("PCA", st(true, 3, true, false), false).unwrap(), "PCA: preview, running");
        assert_eq!(slow_note("PCA", st(false, 3, true, false), false).unwrap(), "PCA: preview only");
        // Stopped before its first result: it is passing its input through.
        assert_eq!(slow_note("PCA", st(false, 0, true, false), false).unwrap(), "PCA: no result");
        assert_eq!(slow_note("PCA", st(false, 3, true, true), false), None);
        // Its result is for another frame.
        assert_eq!(slow_note("PCA", st(false, 3, false, true), false).unwrap(), "PCA: not run");
    }

    #[test]
    fn a_refit_s_left_out_list_is_taken_once_then_the_user_s_changes_stand() {
        let mut taken = HashMap::new();
        // A refit renumbered component 3 as 1: taken.
        assert_eq!(refit_left_out(&mut taken, 7, Some(vec![1]), &[3]), Some(vec![1]));
        // Component 3 left out too afterwards: the same report doesn't undo it.
        assert_eq!(refit_left_out(&mut taken, 7, Some(vec![1]), &[1, 3]), None);
        // The next refit's list is taken again.
        assert_eq!(refit_left_out(&mut taken, 7, Some(vec![2, 4]), &[1, 3]), Some(vec![2, 4]));
        // A run that kept the fit reports no list; a later refit with the same list is taken.
        assert_eq!(refit_left_out(&mut taken, 7, None, &[2, 4, 5]), None);
        assert_eq!(refit_left_out(&mut taken, 7, Some(vec![2, 4]), &[2, 4, 5]), Some(vec![2, 4]));
        // The settings already right: nothing to do.
        assert_eq!(refit_left_out(&mut taken, 9, Some(vec![2]), &[2]), None);
    }

    #[test]
    fn a_held_arrow_on_a_setting_is_a_drag_until_let_go() {
        let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
        p.nudge_held(true);
        assert!(p.is_dragging() && !p.released);
        p.begin_controls();
        // Still down, between repeats: still a drag.
        p.nudge_held(true);
        assert!(p.is_dragging());
        p.begin_controls();
        // Let go: the release, so the full result is worked out.
        p.nudge_held(false);
        assert!(!p.is_dragging() && p.released);
        p.released = false;
        // Nothing held: nothing happens.
        p.nudge_held(false);
        assert!(!p.released);
            // A drag ends when no control reports it.
        {
            let mut p = LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default());
            p.dragging_slider = true;
            p.released = true;
            p.begin_controls();
            assert!(!p.is_dragging());
            // A release still has to be acted on.
            assert!(p.released);
    
        }
    }

    #[test]
    fn playing_without_layers_copies_no_frames() {
        // No layers: nothing uses the frame, whatever else is going on.
        assert!(frame_copy_avoidable(0, false, false, false));
        assert!(frame_copy_avoidable(0, true, true, true));
        // Layers with a background run over the whole video.
        assert!(frame_copy_avoidable(2, true, false, true));
        // These recalculate this frame, so they need its pixels.
        assert!(!frame_copy_avoidable(2, true, true, true));
        assert!(!frame_copy_avoidable(2, true, false, false));
        assert!(!frame_copy_avoidable(2, false, false, true));
    }
}
