//! The Layers section of the inspector, and what connects it to the image view. The stack and
//! all image work live in `fsb_engine::layers`; this file only draws controls and shows results.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use fsb_engine::graph::{BoxId, Boxes, DEFAULT_BUDGET, Engine, OnScreen, OutRef, Recipe, RunStatus};
use fsb_engine::layers::fft_view::Pixels;
use fsb_engine::layers::video::{self, Video};
use fsb_engine::layers::{Filter, ImageInfo, Layer, LayerView, OpensOn, Plane, Registry, ViewKind};
use fsb_engine::loader::Loaded;
use eframe::egui::{self, Color32, Pos2, Rect, Stroke};

use crate::picture::compare::{Compare, Probe, Shows, ViewMode, Which, probe_for_level};
use crate::{Args, picture::view};

mod canvas;
pub(crate) mod asking;
pub(crate) mod follow;
mod box_run;
mod box_settings;
mod bragg_ui;
mod controls;
pub(crate) use controls::LOG_FROM_ZERO;
pub(crate) mod filter_ui;
mod crop_ui;
mod fft_spots;
mod gpa_ui;
mod add_menu;
mod second;
mod graph_face;
mod pair;
mod recipes;
mod results;
pub(crate) mod rows;
mod scan_view;
mod section;
mod settings;
mod step;
pub(crate) mod places;
pub(crate) mod feed;
pub(crate) mod saved;
#[cfg(feature = "dev")]
pub(crate) mod graph_script;
#[cfg(feature = "dev")]
pub(crate) mod scripts;
pub(crate) mod tool_plots;
mod layer_tools;
pub(crate) mod layer_views;

use asking::{Asking, CompNow, Profiles, ScanNow, Sent, Source};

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

pub struct LayerPanel {
    /// Works out what is asked of a file's recipe, in the background.
    pub engine: Engine,
    /// Gives heavy jobs their turns, one at a time: runs, a Batch, an export.
    pub queue: Arc<fsb_engine::lanes::Queue>,
    /// What is asked about the image on screen, as last made (`asking.rs`).
    asking: RefCell<Option<Arc<Asking>>>,
    /// The latest requests sent, newest first: results are read by the request they answer.
    sent: Vec<Arc<Sent>>,
    /// The radial FFT of a row's input, for its plot.
    profiles: Arc<Profiles>,
    pub reg: Registry,
    /// Every box the Add menu on the canvas offers: the filters, then the boxes that join.
    pub boxes: Boxes,
    /// One recipe per file, by file key: the file's box, and each channel's filters as a line of
    /// boxes from it. Read and changed through the functions in `recipes.rs`.
    recipes: HashMap<u64, Recipe>,
    /// Each file's channel keys in its recipe, in the channels' order.
    keys: HashMap<u64, Vec<String>>,
    /// The channel each file's recipe was last looked at on (`look_at`): what it shows is of that
    /// channel's list.
    looked: HashMap<u64, usize>,
    /// The files that were given a first row for a scan or a spectrum image since it was last
    /// asked (`take_first_rows`).
    first_rows: Vec<u64>,
    /// What the engine last sent for the scan or spectrum image the picture area draws its own
    /// pane of, for the file on screen.
    scan_now: Option<ScanNow>,
    /// The curves the engine last sent for the picture area's plot (a spectrum, a profile), and
    /// the file they are of.
    plot_now: Option<(u64, Arc<fsb_engine::graph::Curves>)>,
    /// The components of the PCA or NMF box that is the 4D view's tool, as the engine last sent them.
    comp_now: Option<CompNow>,
    /// The box that finds components, and the one of them the picture and the pattern show.
    comp: (BoxId, usize),
    /// Boxes that run on Run, not filters', to start at the next chance.
    box_run: HashSet<BoxId>,
    /// Boxes whose guess is awaited, with their file and the count of guesses asked for: what it finds goes to
    /// their settings once it has run.
    guessing: HashMap<BoxId, (u64, u64)>,
    /// What the last request sent to the engine was identified by.
    last_asked: u64,
    /// What the last finished result taken answered.
    answered: Option<u64>,
    /// The convergence semi-angle in mrad typed for a file's scan, by its path.
    convergence: HashMap<std::path::PathBuf, f64>,
    /// The one selected layer: the views compare it, and the settings bar is for it.
    selected: Option<u64>,
    /// The layers selected when there are several. The settings bar isn't shown for them.
    several: Vec<u64>,
    /// Where a Shift-click extends from.
    anchor: Option<u64>,
    /// The boxes selected together on the canvas, the one clicked last among them (the picture is
    /// of that one); empty unless there are two or more. Boxes only, the file's included.
    group: Vec<u64>,
    /// The box whose tool is beside the picture without it being selected (its Edit button was
    /// pressed): the settings bar and the tools are its, the picture stays on the selection.
    edit: Option<u64>,
    /// The boxes copied on the canvas, for pasting in this file or another's.
    clip: Option<fsb_engine::graph::Clip>,
    /// The output Ctrl+click picked as the second of a comparison with the one selected.
    second: Option<OutRef>,
    /// The third and fourth outputs picked with Ctrl.
    more: Vec<OutRef>,
    /// The Original row is selected: the file's own image is on screen.
    original: bool,
    /// The switch at the top of the Filters section says Graph, not List. One choice for the
    /// program: a file whose filters are a graph shows as Graph whatever it says.
    pub(crate) graph_face: bool,
    /// The canvas is in a window of its own: the Filters section holds the list.
    pub(crate) window_open: bool,
    /// The canvas window is drawn inside the main window (a saved picture of it).
    pub(crate) window_embedded: bool,
    /// The graph's boxes and wires on the canvas: its pan and zoom for each file, the order the
    /// boxes are drawn in, and a box being dragged.
    canvas: canvas::Canvas,
    /// The boxes were laid out again after one was placed by hand: the step is Tidy.
    tidied: bool,
    /// The frame the canvas was last drawn in.
    canvas_seen: u64,
    /// Small pictures are asked for with this request: the canvas was drawn last frame.
    small_on: bool,
    /// The small pictures the canvas last wanted (`small_wanted`), to ask again when they change.
    small_seen: Vec<(fsb_engine::graph::OutRef, usize, u32)>,
    /// The file and version the small pictures were last asked for.
    small_for: Option<(u64, u64)>,
    /// The files whose filters are a graph, with the stamps of the recipes it was worked out from
    /// (`graph_files`).
    graph_marks: RefCell<(Vec<(u64, u64)>, HashSet<u64>)>,
    /// A fixed graph to put on the first image (`--graph-demo`).
    #[cfg(feature = "dev")]
    demo: Option<String>,
    /// A box was moved by the window itself, to make room for one opened out: not a step of Undo
    /// (`take_shifted`).
    shifted: bool,
    /// Where the open rows' settings are, so that a click there doesn't count as empty space.
    open_areas: Vec<Rect>,
    before: bool,
    source: Option<Arc<Source>>,
    /// Full-resolution result on screen, and the one still being copied to the GPU.
    full: Option<Arc<Loaded>>,
    full_stats: Option<Stats>,
    pending: Option<Arc<Loaded>>,
    /// The pending result has been handed to the GPU copier.
    offered: bool,
    preview: Option<Preview>,
    /// The result when it is a colour picture (an Overlay's).
    pub(crate) colour: crate::picture::colour::ColourShown,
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
    view: Option<OnScreen>,
    errors: HashMap<u64, String>,
    /// The files of the graph's second file boxes, and the files being read for one.
    seconds: second::Seconds,
    notes: HashMap<u64, String>,
    waiting_full: bool,
    drag_row: Option<u64>,
    start_with: Vec<String>,
    /// Layers saved last time, waiting for their image.
    waiting: Option<saved::Waiting>,
    /// The view to start in once a layer is selected (`--view`).
    start_view: Option<String>,
    /// Processes whole videos in the background.
    video: Video,
    /// The background run's key: the list's end on every frame of the file (`Asking::whole`).
    video_key: Option<u64>,
    video_frame: Option<VideoFrame>,
    video_version: u64,
    /// `source` still holds the pixels of an earlier frame: rebuilt when they are needed.
    source_stale: bool,
    /// The file's other channels the loader holds, handed to the engine with the image on screen.
    siblings: Vec<Arc<Source>>,
    /// Boxes that run on Run to start at the next chance.
    slow_want: HashSet<BoxId>,
    /// The request each such box was last started for, and on which frame.
    slow_issued: HashMap<BoxId, u64>,
    slow_frame: HashMap<BoxId, usize>,
    /// The key of the run the user asked for on the whole video (`Asking::whole`).
    whole: Option<u64>,
    /// Each image's result size and pixel size when last seen: measurements are kept with the
    /// size they were made at, and shown only on a picture of that size.
    result_frames: HashMap<(u64, usize), (usize, usize, Option<f64>)>,
    /// The optional larger window for the selected layer.
    /// What the selected layer adds outside its settings (`layer_tools.rs`).
    extras: layer_tools::LayerTools,
    /// A view the picture is to open, as a layer just selected asks (`Filters › opens_on`).
    pub(crate) opens: Option<ViewMode>,
    /// Filters > Keep filters when changing image.
    pub follow: follow::Follow,
}

impl LayerPanel {
    pub fn new(ctx: &egui::Context, args: &Args) -> Self {
        let c = ctx.clone();
        let c2 = ctx.clone();
        // At most half the cores, so the window and everything else stay responsive.
        let cores = fsb_engine::lanes::cores();
        let queue = fsb_engine::lanes::Queue::new();
        LayerPanel {
            video: Video::with_queue((cores / 2).max(1), video::default_budget(), queue.clone(), Box::new(move || c2.request_repaint())),
            video_key: None,
            video_frame: None,
            video_version: 0,
            source_stale: false,
            siblings: Vec::new(),
            slow_want: HashSet::new(),
            slow_issued: HashMap::new(),
            slow_frame: HashMap::new(),
            whole: None,
            result_frames: HashMap::new(),
            extras: Default::default(),
            opens: None,
            follow: follow::Follow::new(),
            graph_face: args.graph,
            window_open: false,
            window_embedded: false,
            canvas: Default::default(),
            tidied: false,
            canvas_seen: 0,
            small_on: false,
            small_seen: Vec::new(),
            small_for: None,
            graph_marks: RefCell::new((Vec::new(), HashSet::new())),
            #[cfg(feature = "dev")]
            demo: args.dev.graph_demo.clone(),
            engine: Engine::with_queue(DEFAULT_BUDGET, None, queue.clone(), Box::new(move || c.request_repaint())),
            queue,
            asking: RefCell::new(None),
            sent: Vec::new(),
            profiles: Arc::default(),
            reg: Registry::builtin(),
            boxes: Boxes::builtin(),
            recipes: HashMap::new(),
            keys: HashMap::new(),
            looked: HashMap::new(),
            first_rows: Vec::new(),
            scan_now: None,
            plot_now: None,
            comp_now: None,
            comp: (BoxId(0), 0),
            box_run: HashSet::new(),
            guessing: HashMap::new(),
            last_asked: 0,
            answered: None,
            convergence: HashMap::new(),
            selected: None,
            several: Vec::new(),
            anchor: None,
            group: Vec::new(),
            edit: None,
            clip: None,
            second: None,
            more: Vec::new(),
            original: false,
            shifted: false,
            open_areas: Vec::new(),
            before: args.before,
            source: None,
            full: None,
            full_stats: None,
            pending: None,
            offered: false,
            preview: None,
            colour: Default::default(),
            raw_stats: None,
            version: 0,
            dirty: false,
            dragging_slider: false,
            nudging: false,
            left_out_taken: HashMap::new(),
            released: false,
            view: None,
            errors: HashMap::new(),
            seconds: Default::default(),
            notes: HashMap::new(),
            waiting_full: false,
            drag_row: None,
            start_with: args.layers.clone(),
            waiting: None,
            start_view: args.view.clone(),
        }
    }

    /// What is known about the image the layers work on.
    pub fn source_info(&self) -> Option<ImageInfo> {
        self.source.as_ref().map(|s| s.info.clone())
    }

    /// Remember where a control is, for the scripted checks of the dev build; nothing without it.
    /// A name made up from parts is best given as `format_args!`, which costs nothing then.
    pub fn note_rect(&self, name: impl std::fmt::Display, r: Rect) {
        crate::dev::note_rect(name, r);
    }

    /// The one selected layer.
    pub fn selected_one(&self) -> Option<u64> {
        self.solo()
    }

    /// The selected layer when it is the only box selected: its settings bar, tools and views.
    pub(crate) fn solo(&self) -> Option<u64> {
        self.selected.filter(|_| self.group.is_empty())
    }

    /// The box the settings bar and the tools are for: the one whose Edit was pressed, else the
    /// one selected.
    pub(crate) fn in_hand(&self) -> Option<u64> {
        self.edit.or_else(|| self.solo())
    }

    /// Brings a box's tool beside the picture (or puts it away with None). Until another box or
    /// row is clicked.
    pub(crate) fn set_edit(&mut self, id: Option<u64>) {
        self.edit = id;
        self.dirty = true;
    }

    /// The boxes selected together on the canvas, the last one clicked among them; none when one
    /// or no box is selected.
    pub(crate) fn group(&self) -> &[u64] {
        &self.group
    }

    /// Selects these boxes together. The picture is of the selected layer, which must be the
    /// one clicked last; fewer than two make no group.
    pub(crate) fn set_group(&mut self, ids: Vec<u64>) {
        let any = self.selected.is_some() || self.original;
        self.group = if any && ids.len() > 1 { ids } else { Vec::new() };
    }

    /// Back to the one clicked last: the others are no longer selected.
    pub(crate) fn clear_group(&mut self) {
        self.group.clear();
    }

    /// Layer `id`'s row has its settings open in the list, which is its box opened out on the canvas.
    pub fn row_open(&self, id: u64) -> bool {
        self.source.as_ref().is_some_and(|s| self.is_open(s.id.0, id))
    }

    /// A box of the file is opened out: it holds its settings, in the list and on the canvas alike
    /// (`Node::size` is 2).
    pub(crate) fn is_open(&self, file: u64, id: u64) -> bool {
        self.recipes.get(&file).and_then(|r| r.graph().node(BoxId(id))).is_some_and(|n| n.size == OPEN)
    }

    /// Opens a box of the file out, or closes it to its picture. Not a change to the filters.
    pub(crate) fn set_open(&mut self, file: u64, id: u64, open: bool) {
        if self.is_open(file, id) == open || self.recipes.get(&file).is_none_or(|r| r.graph().node(BoxId(id)).is_none()) {
            return;
        }
        if let Some(r) = self.recipes.get_mut(&file) {
            r.arrange(|g| g.set_size(BoxId(id), if open { OPEN } else { 1 }));
        }
    }

    /// Opens the box of the image on screen out.
    fn open_here(&mut self, id: u64) {
        if let Some(file) = self.source.as_ref().map(|s| s.id.0) {
            self.set_open(file, id, true);
        }
    }

    /// Boxes were moved by the window to make room: the next change of places is no step.
    pub(crate) fn take_shifted(&mut self) -> bool {
        std::mem::take(&mut self.shifted)
    }

    /// Select one layer and open its row, and nothing else a selection does: for filters added at
    /// the start and the scripted checks.
    pub(crate) fn select_quietly(&mut self, id: u64) {
        self.selected = Some(id);
        self.group.clear();
        self.edit = None;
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

    /// Select these layers: one newly selected opens its row (other open rows stay open), several
    /// show no settings bar. [`ORIGINAL`] alone shows the file's own image; it is never selected
    /// together with layers.
    pub fn set_selection(&mut self, ids: Vec<u64>) {
        let was = self.original;
        self.select_ids(ids);
        // The start of a list that starts at a box is a result of its own to ask for.
        if was != self.original && self.source.as_ref().and_then(|s| self.asking(s)).is_some_and(|a| a.start_apart) {
            self.dirty = true;
        }
    }

    fn select_ids(&mut self, mut ids: Vec<u64>) {
        self.group.clear();
        self.edit = None;
        if ids.len() > 1 {
            ids.retain(|x| *x != ORIGINAL);
        }
        let changed = ids != self.selection();
        if changed {
            self.before = false;
            self.unpick();
        }
        self.original = ids == [ORIGINAL];
        if self.original {
            self.selected = None;
            self.several.clear();
            self.before = true;
            self.opens = Some(ViewMode::After);
            return;
        }
        if let [one] = ids.as_slice() {
            self.selected = Some(*one);
            self.several.clear();
            // A layer just selected opens its row, and on the view that suits it.
            if changed {
                // On the canvas, in the panel or its own window, a click picks a box without
                // opening it out.
                if !self.graph_on_screen() {
                    self.open_here(*one);
                }
                if let Some(mode) = self.active_rows().iter().find(|l| l.id == *one).map(|l| opens_on(l.filter.as_ref())) {
                    self.opens = Some(mode);
                }
            }
        } else {
            self.selected = None;
            self.several = ids;
        }
        if self.selected.is_none() && self.several.is_empty() {
            self.anchor = None;
            // Back to the final image, so that nobody is left in a split.
            self.opens = Some(ViewMode::After);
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
        if let Some(edit) = self.edit.filter(|e| self.solo() != Some(*e)) {
            let a = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == file).and_then(|s| self.asking(s));
            let has_pane = self.fft_beside() || self.box_at(file.0, edit).is_some_and(|o| filter_ui::of(o.filter.as_ref()).is_some_and(|x| x.edit.is_some()));
            if let Some(a) = a.filter(|_| has_pane) {
                let before = a.input_of(edit)?;
                let after = a.first_of(&self.selection()).cloned().unwrap_or_else(|| a.lead().clone());
                return Some(Probe { from_file: a.is_own(&before), before, after, more: Vec::new() });
            }
        }
        // As layers, a "With" says the level its wire comes from.
        let layers = self.as_layers(file);
        let sel = self.selection();
        let on: Vec<bool> = layers.iter().map(|l| l.on).collect();
        let selected: Vec<bool> = layers.iter().map(|l| sel.contains(&l.id)).collect();
        // One selected layer may show a lower level as its Before (Patch-PCA: where its patches
        // come from).
        let level = match sel.as_slice() {
            [one] => layers.iter().find(|l| l.id == *one).and_then(|l| l.filter.before_level(&l.params)),
            _ => None,
        };
        // A layer worked on its input's FFT always needs its Before, even on After at the top.
        let mode = if self.fft_beside() && mode == ViewMode::After { ViewMode::Before } else { mode };
        let (before, after) = probe_for_level(&on, &selected, mode, level)?;
        let a = self.asking(self.source.as_ref().filter(|s| (s.id.0, s.id.1) == file)?)?;
        Some(Probe { before: a.point(before).clone(), after: a.point(after).clone(), from_file: a.is_own(a.point(before)), more: Vec::new() })
    }

    /// A right-click on the FFT deleted a Bragg aperture this frame.
    pub(crate) fn bragg_took_right(&self) -> bool {
        self.extras.bragg.took_right
    }

    /// The one selected layer is worked on the FFT of its input (Bragg).
    pub fn fft_beside(&self) -> bool {
        if let Some(file) = self.edit.and(self.source.as_ref()).map(|s| s.id.0) {
            return self.edit.and_then(|id| self.box_at(file, id)).is_some_and(|o| o.filter.fft_beside());
        }
        let Some(id) = self.solo().filter(|_| self.second.is_none()) else { return false };
        self.active_rows().iter().any(|l| l.id == id && l.on && l.filter.fft_beside())
    }

    /// The views of the one selected layer's own.
    pub fn layer_views(&self) -> &'static [LayerView] {
        let Some(id) = self.solo().filter(|_| self.second.is_none()) else { return &[] };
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
        let sel = self.selection();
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
        let mut rows: Vec<u64> = self.active_rows().iter().rev().map(|l| l.id).collect();
        rows.push(ORIGINAL);
        rows
    }

    /// What the picture shows is a result of the engine's, not the file's own image: the list's
    /// end when that is not the file's own image, or the list's start when that is selected and
    /// is a box's output.
    /// The picture is a colour one, drawn from its own bytes.
    pub fn colour_picture(&self) -> bool {
        self.colour.is_shown() && self.showing_result()
    }

    fn showing_result(&self) -> bool {
        let Some(a) = self.source.as_ref().and_then(|s| self.asking(s)) else { return false };
        a.lead_start || (!self.before && !a.is_own(a.end()))
    }

    /// How the image `w` shows is best coloured: as its filter says (`Filter::shading`). The end
    /// of the stack is the top filter that is on; After is the highest selected one.
    pub fn shading_for(&self, w: Which) -> fsb_engine::layers::Shading {
        let none = fsb_engine::layers::Shading::Image;
        let rows = self.active_rows();
        let layer = match w {
            Which::Final if self.showing_result() => rows.iter().rev().find(|l| l.on),
            Which::After => {
                let sel = self.selection();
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

    /// Results that must stay on the GPU.
    pub fn gpu_ids(&self) -> Vec<(u64, usize)> {
        self.full.iter().chain(self.pending.iter()).map(|l| (l.key, l.channel)).collect()
    }

    /// What is asked about the image the panel works on, if that is `raw`'s channel and it has a
    /// list.
    fn asking_for(&self, raw: &Loaded) -> Option<Arc<Asking>> {
        let src = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == (raw.key, raw.channel))?;
        self.asking(src)
    }

    /// How many switched-on rows the list of an image has: when it has none but starts at a
    /// box's output, that is something to work out, and counts as one.
    pub(crate) fn active_count(&self, k: (u64, usize), layers: &[Layer]) -> usize {
        let on = layers.iter().filter(|l| l.on).count();
        let apart = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == k).and_then(|s| self.asking(s)).is_some_and(|a| a.start_apart);
        if on == 0 && apart { 1 } else { on }
    }

    /// What the picture is to show of the image the panel works on: the outputs of its graph,
    /// with the list's result if that is on screen. None if its channel has no list.
    pub fn shows(&self) -> Option<Shows> {
        let a = self.asking(self.source.as_ref()?)?;
        let end = self.showing_result().then(|| a.lead().clone());
        Some(a.shows(end))
    }

    /// The size and pixel size of the list's result of `raw` when it is on screen, else of `raw`.
    fn final_info(&self, raw: &Loaded) -> ImageInfo {
        let a = self.asking_for(raw).filter(|_| self.showing_result());
        a.and_then(|a| a.info_of(a.lead())).unwrap_or_else(|| ImageInfo::of(raw))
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
        let id = self.in_hand()?;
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
            return Some(crate::picture::compare::whole_overlay(u, data, pw, ph, step, v.version | 1 << 63));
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
        let at = self.final_info(raw);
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
        crate::picture::compare::raw_pixels(raw, frame, nm_of(raw))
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
        self.engine.running()
    }

    pub fn needs_repaint(&self) -> bool {
        self.pending.is_some() || self.engine.progress().is_some()
    }

    /// A slow layer on this frame is still to start or still working, or its final result has
    /// not reached the screen.
    fn slow_pending(&self) -> bool {
        let Some(src) = &self.source else { return false };
        let rows = self.active_rows();
        let slow: Vec<&recipes::Row> = rows.iter().filter(|l| l.on && l.filter.slow()).collect();
        if slow.is_empty() || self.video_key.is_some() {
            return false;
        }
        let waiting = slow.iter().any(|l| {
            self.slow_want.contains(&BoxId(l.id)) || (self.slow_frame.get(&BoxId(l.id)) == Some(&src.id.2) && !self.engine.run_status(BoxId(l.id)).is_some_and(|x| x.current && !x.running))
        });
        waiting || self.full.as_ref().is_none_or(|f| self.result_key(src).is_none_or(|key| f.key != key | RESULT_BIT))
    }

    /// Nothing is on its way: what is on screen is the final result.
    pub fn settled(&self, cmp: &Compare) -> bool {
        if self.video_key.is_some() {
            let now = self.source.as_ref().map(|x| x.id.2);
            // A comparison taken from the background run: its versions of this frame.
            if cmp.probe.is_some() && self.run_compares(cmp.mode) {
                return cmp.pair.as_ref().map(|p| p.frame) == now;
            }
            return !self.showing_result() || self.video_frame.as_ref().map(|v| v.frame) == now;
        }
        !self.showing_result() || (!self.slow_pending() && self.full.is_some() && self.pending.is_none() && self.preview.is_none() && !self.waiting_full && !self.dirty && cmp.settled())
    }

    /// The result of the layers is what is on screen.
    pub fn showing_processed(&self) -> bool {
        self.showing_result()
    }

    /// The stack of an image.
    /// Put back an image's filters, as the undo history had them.
    pub(crate) fn set_layers(&mut self, image: (u64, usize), layers: Vec<Layer>) {
        let ids: Vec<u64> = layers.iter().map(|l| l.id).collect();
        self.replace_list(image, layers);
        // A selection of a filter no longer there goes.
        if self.selection().iter().any(|id| *id != ORIGINAL && !ids.contains(id)) {
            self.deselect();
        }
        self.dirty = true;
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

#[cfg(test)]
mod tests {
    use super::{LayerPanel, RunStatus, opens_on, slow_note};
    use crate::picture::compare::ViewMode;

    mod sizes {
        use super::super::{LayerPanel, Which};
        use fsb_engine::layers::ImageInfo;
        use super::super::asking::{Arrived, Sent, Source, arrived};
        use crate::picture::compare::{Compare, Probe};
        use fsb_engine::graph::{Data, Image, Part, Results, Shown, Stats, Values};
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
            p.source = Some(Arc::new(Source { id: (key, 0, 0), version: 0, info: ImageInfo::of(&raw), plane: Plane::new(8, 6, data), path: Default::default(), frames: 1 }));
            (p, raw)
        }

        /// After `before` and after `after` switched-on rows of the image's list.
        fn probe(p: &LayerPanel, before: usize, after: usize) -> Probe {
            let a = p.asking(p.source.as_ref().unwrap()).unwrap();
            Probe { before: a.point(before).clone(), after: a.point(after).clone(), from_file: before == 0, more: Vec::new() }
        }

        fn add(p: &mut LayerPanel, key: u64, f: Arc<dyn Filter>, params: Option<Vec<Value>>) -> u64 {
            let info = p.source.as_ref().unwrap().info.clone();
            let mut l = Layer::new(f, &info);
            if let Some(v) = params {
                l.params = v;
            }
            p.add_row((key, 0), l)
        }

        /// The engine's full result of a stack as it hands it over, read as the panel reads it.
        fn result(p: &LayerPanel, plane: Plane) -> Arrived {
            let src = p.source.clone().unwrap();
            let rows = p.rows((src.id.0, 0));
            let a = p.asking(&src).unwrap();
            let info = a.info_of(a.end()).unwrap();
            let image = Image { data: plane.data, w: plane.w, h: plane.h, frames: 1, part: Part::whole(plane.w, plane.h, 1), info: Arc::new(info), values: Values::counts() };
            let stats = Stats { sorted: vec![0.0, 1.0], hist: vec![0; 256], hist_range: (0.0, 1.0), small: (Vec::new(), (0, 0)) };
            let shown = Shown { picture: 0, ask: 0, key: 77, full: true, data: Ok(Data::Image(image)), stats: Some(stats), cached: false, work_ms: 0.0 };
            let results = Results { content: 0, shown: vec![shown], boxes: Vec::new(), reading: Vec::new(), ms: 0.0, at: std::time::Instant::now() };
            arrived(&Sent { content: 0, plain: 0, src, rows, probe: None, data_of: None }, results).unwrap()
        }

        #[test]
        fn a_binned_result_is_shown_measured_and_labelled_in_its_own_pixels() {
            let (mut p, raw) = panel(1);
            let bin = add(&mut p, 1, Arc::new(Bin), None);
            let at = p.shows().unwrap().frame_info(Which::Final, None, &raw);
            assert_eq!((at.w, at.h, at.scale), (4, 3, Some(0.2)));
            // Until the result comes, the original's pixels go to the FFT and measuring, labelled as
            // the original: never its buffer with the result's size.
            let (_, px) = p.final_pixels(&raw, 0);
            assert_eq!((px.w, px.h, px.nm_per_px), (8, 6, Some(0.1)));
            // The result: its own size and pixel size, for the GPU copy, the view and the scale bar.
            p.take(result(&p, Plane::new(4, 3, vec![5.0; 12])), &raw, &mut Compare::default());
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
            assert!(!p.runs_as_video((1, 0), &p.as_layers((1, 0))));
        }

        #[test]
        fn split_halves_across_a_bin_show_the_same_place() {
            let (mut p, raw) = panel(2);
            add(&mut p, 2, Arc::new(Bin), None);
            let (shows, pr) = (p.shows().unwrap(), probe(&p, 0, 1));
            let info = |w| shows.frame_info(w, Some(&pr), &raw);
            let (b, a) = (info(Which::Before), info(Which::After));
            assert_eq!(((b.w, b.h), (a.w, a.h)), ((8, 6), (4, 3)));
            assert_eq!(info(Which::Residual).w, 4);
            // The After half follows the Before half: the same place, its pixels shown twice as large.
            let first = crate::picture::pane::PanZoom { zoom: 2.0, center: eframe::egui::vec2(4.0, 2.0), fit: false };
            let v = shows.split_view(first, &pr, &raw).unwrap();
            assert_eq!((v.zoom, v.center, v.fit), (4.0, eframe::egui::vec2(2.0, 1.0), false));
            assert_eq!(shows.map(&pr.before, &pr.after, [4.0, 2.0]), Some([2.0, 1.0]));
            assert_eq!(shows.map(&pr.after, &pr.before, [2.0, 1.0]), Some([4.0, 2.0]));
            // Halves of one size share the view as they always did.
            assert!(shows.split_view(first, &probe(&p, 1, 1), &raw).is_none());
        }

        #[test]
        fn a_third_and_fourth_side_by_side_follow_the_first_through_a_bin() {
            let (mut p, raw) = panel(6);
            add(&mut p, 6, Arc::new(Bin), None);
            let shows = p.shows().unwrap();
            // Before and the fourth are the file's own pixels; the second and third are binned.
            let mut pr = probe(&p, 0, 1);
            let (own, binned) = (pr.before.clone(), pr.after.clone());
            pr.more = vec![binned.clone(), own.clone()];
            assert_eq!(pr.count(), 4);
            let (third, fourth) = (shows.frame_info(Which::Third, Some(&pr), &raw), shows.frame_info(Which::Fourth, Some(&pr), &raw));
            assert_eq!(((third.w, third.h), (fourth.w, fourth.h)), ((4, 3), (8, 6)));
            let first = crate::picture::pane::PanZoom { zoom: 2.0, center: eframe::egui::vec2(4.0, 2.0), fit: false };
            let v = shows.follow_view(first, &pr, &raw, Which::Third).unwrap();
            assert_eq!((v.zoom, v.center), (4.0, eframe::egui::vec2(2.0, 1.0)));
            assert!(shows.follow_view(first, &pr, &raw, Which::Fourth).is_none(), "the same pixels share the view");
            // A point is carried to each of the others.
            assert_eq!(shows.map(pr.out_of(Which::Before).unwrap(), pr.out_of(Which::Third).unwrap(), [4.0, 2.0]), Some([2.0, 1.0]));
            assert_eq!(shows.map(pr.out_of(Which::Third).unwrap(), pr.out_of(Which::Fourth).unwrap(), [2.0, 1.0]), Some([4.0, 2.0]));
        }

        #[test]
        fn a_third_and_fourth_share_the_firsts_contrast_unless_it_is_another_quantity() {
            use crate::picture::compare::Came;
            let (mut p, raw) = panel(7);
            add(&mut p, 7, Arc::new(Bin), None);
            let came = |key: u64, value: f32| {
                let info = ImageInfo::of(&raw);
                let image = Image { data: vec![value; 48].into(), w: 8, h: 6, frames: 1, part: Part::whole(8, 6, 1), info: Arc::new(info.clone()), values: Values::counts() };
                let stats = Stats { sorted: vec![value], hist: vec![1], hist_range: (0.0, 1.0), small: (Vec::new(), (0, 0)) };
                Some(Came { shown: Shown { picture: 0, ask: 0, key, full: true, data: Ok(Data::Image(image)), stats: Some(stats), cached: false, work_ms: 0.0 }, info })
            };
            let mut cmp = Compare::default();
            let mut pr = probe(&p, 0, 1);
            pr.from_file = false;
            pr.more = vec![pr.after.clone(), pr.before.clone()];
            cmp.set_probe(Some(pr.clone()));
            cmp.take_with(pr, [came(1, 1.0), came(2, 2.0), None], vec![came(3, 3.0), came(4, 4.0)], false, &raw, 0, 1 << 63);
            let top = |p: &mut LayerPanel, w: Which, cmp: &Compare| p.stats_for(w, &raw, cmp).sorted[0];
            cmp.shared = true;
            assert_eq!([Which::Before, Which::After, Which::Third, Which::Fourth].map(|w| top(&mut p, w, &cmp)), [1.0, 1.0, 1.0, 1.0]);
            cmp.shared = false;
            assert_eq!([Which::Before, Which::After, Which::Third, Which::Fourth].map(|w| top(&mut p, w, &cmp)), [1.0, 2.0, 3.0, 4.0]);
        }

        #[test]
        fn a_selected_crop_shows_what_it_keeps_on_its_input() {
            let (mut p, raw) = panel(3);
            let crop = add(&mut p, 3, Arc::new(Crop), Some(vec![Value::Num(1.0), Value::Num(2.0), Value::Num(5.0), Value::Num(3.0)]));
            p.selected = Some(crop);
            let input = ImageInfo::of(&raw);
            assert_eq!(p.kept_outline(&input), Some(vec![[1.0, 2.0], [6.0, 2.0], [6.0, 5.0], [1.0, 5.0]]));
            // Not on a version of another size.
            let out = p.shows().unwrap().frame_info(Which::Final, None, &raw);
            assert_eq!((out.w, out.h), (5, 3));
            assert_eq!(p.kept_outline(&out), None);
        }

        #[test]
        fn selecting_a_row_opens_it_without_closing_others_and_a_deleted_row_is_forgotten() {
            let (mut p, _) = panel(4);
            let a = add(&mut p, 4, Arc::new(Bin), None);
            let b = add(&mut p, 4, Arc::new(Crop), None);
            p.set_selection(vec![a]);
            assert!(p.row_open(a) && !p.row_open(b));
            p.set_selection(vec![b]);
            assert!(p.row_open(a) && p.row_open(b));
            assert_eq!(p.selected_one(), Some(b));
            // Closed by its arrow, it stays closed while several are selected or none.
            p.set_open(4, a, false);
            p.set_selection(vec![a, b]);
            p.deselect();
            assert!(!p.row_open(a) && p.row_open(b));
            // Clicked again while selected, a closed row opens.
            p.set_selection(vec![a]);
            p.set_open(4, a, false);
            p.select_clicked(vec![a]);
            assert!(p.row_open(a));
            p.remove_row((4, 0), b);
            assert!(!p.row_open(b) && p.row_open(a));
        }

        #[test]
        fn boxes_selected_together_have_the_one_clicked_last_for_the_picture_and_no_tools_of_their_own() {
            let (mut p, _) = panel(5);
            let a = add(&mut p, 5, Arc::new(Bin), None);
            let b = add(&mut p, 5, Arc::new(Crop), None);
            p.set_selection(vec![b]);
            // One selected is no group.
            p.set_group(vec![b]);
            assert!(p.group().is_empty() && p.solo() == Some(b));
            p.set_group(vec![a, b]);
            assert_eq!((p.group().to_vec(), p.selection(), p.solo(), p.selected_one()), (vec![a, b], vec![b], None, None));
            // Another selection, or Esc, goes back to the one.
            p.clear_group();
            assert_eq!((p.selection(), p.solo()), (vec![b], Some(b)));
            p.set_group(vec![a, b]);
            p.set_selection(vec![a]);
            assert!(p.group().is_empty());
            // Nothing selected, no group.
            p.deselect();
            p.set_group(vec![a, b]);
            assert!(p.group().is_empty());
        }

        #[test]
        fn the_box_in_hand_is_the_one_edited_else_the_one_selected_and_a_selection_ends_the_edit() {
            let (mut p, _) = panel(6);
            let a = add(&mut p, 6, Arc::new(Bin), None);
            let b = add(&mut p, 6, Arc::new(Crop), None);
            p.set_selection(vec![b]);
            assert_eq!(p.in_hand(), Some(b));
            p.set_edit(Some(a));
            assert_eq!((p.in_hand(), p.selection()), (Some(a), vec![b]));
            // The same box clicked again, another, or nothing: the edit ends.
            p.set_selection(vec![b]);
            assert_eq!(p.in_hand(), Some(b));
            p.set_edit(Some(a));
            p.set_selection(vec![a]);
            assert_eq!(p.in_hand(), Some(a));
            p.set_edit(Some(b));
            p.deselect();
            assert_eq!(p.in_hand(), None);
            // Several selected together: the edit still brings a tool.
            p.set_selection(vec![b]);
            p.set_group(vec![a, b]);
            assert_eq!(p.in_hand(), None);
            p.set_edit(Some(a));
            assert_eq!(p.in_hand(), Some(a));
        }

        #[test]
        fn opening_and_closing_a_box_change_no_stamp_and_are_the_row_being_open() {
            let (mut p, _) = panel(7);
            let id = add(&mut p, 7, Arc::new(Bin), None);
            let stamp = p.recipe(7).unwrap().stamp();
            assert!(!p.is_open(7, id));
            p.set_open(7, id, true);
            assert!(p.is_open(7, id) && p.row_open(id));
            p.set_open(7, id, false);
            assert!(!p.is_open(7, id));
            assert_eq!(p.recipe(7).unwrap().stamp(), stamp);
        }
    }

    #[test]
    fn every_filter_opens_on_after_but_crop_and_rotate() {
        for f in &fsb_engine::layers::Registry::builtin().filters {
            let want = if ["crop", "rotate"].contains(&f.id()) { ViewMode::SplitImage } else { ViewMode::After };
            assert_eq!(opens_on(f.as_ref()), want, "{}", f.id());
        }
    }

    #[test]
    fn a_slow_layer_without_a_final_result_is_named() {
        let st = |running, iterations, current, complete| Some(RunStatus { running, queued: false, iterations, current, complete });
        let queued = Some(RunStatus { running: true, queued: true, iterations: 0, current: true, complete: false });
        assert_eq!(slow_note("PCA", queued, false).unwrap(), "PCA: waiting");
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

}
