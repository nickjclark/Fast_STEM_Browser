// Release builds on Windows open no command window; see attach_console.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
//! Fast STEM Browser: a fast image viewer with a file browser panel, live thumbnails, a GPU image view
//! and a stack of live filters.
//!
//!   fast_stem_browser [folder ...] [options]
//!
//! Options: `--help`, and `docs/viewer.md`, Running it. The test options are in the dev build
//! (the `dev` feature; CONTRIBUTING.md, "The dev build").
//!
//! With no folder given, nothing is opened. A folder path opens that folder; a file path opens
//! its folder with that file selected. --open (dev build) takes priority over either.

mod about;
mod args;
mod atlas;
mod axis;
mod batch;
mod browser;
mod cmap_picker;
mod column;
mod commands;
mod compare;
mod components;
mod csv_out;
#[cfg(feature = "dev")]
mod dev;
mod display;
mod fft_pane;
mod figure;
mod fourd_ui;
mod spectrum_ui;
mod history;
mod identity;
mod info;
mod jobs;
mod layers_ui;
mod layout;
mod main_view;
mod marks;
mod measure_ui;
mod meta_filter;
mod n2v_addon_ui;
mod n2v_each;
mod n2v_ui;
mod nav;
mod overlays;
mod pane;
mod pane_export;
mod polar_view;
mod prefs;
mod region;
mod routing;
mod save_ui;
mod side_view;
mod style;
mod tools;
mod video_out;
mod view;

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fsb_engine::listing::{Entry, Listing};
use fsb_engine::loader::{self, Loaded, Loader};
use fsb_engine::sched::{Scheduler, Stage};
use fsb_engine::thumb::{Cache, ThumbMeta};
use fsb_engine::{Colormap, fmt_len};
use eframe::egui::{self, Color32, Key, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions};
use eframe::egui_wgpu::{self, wgpu};
use nav::{ListReq, ListRes, Place};
use routing::{Action, Arrow, ArrowsOn, clicked_area, route, step_selection};
use args::{Args, parse_args, strip_unc};
#[cfg(feature = "dev")]
use dev::{Bench, Shot, stats_json};
use style::Pal;

const THUMB: usize = 256;
const MAX_TEXTURES: usize = 1200;

// ---------------------------------------------------------------- app state

struct Tile {
    /// Full-size texture (only for tiles that have been on screen), and the stage it shows.
    tex: Option<TextureHandle>,
    tex_stage: Stage,
    /// Best thumbnail so far, as grey pixels, and its stage.
    grey: Option<Arc<fsb_engine::thumb::Thumb>>,
    stage: Stage,
    meta: Option<ThumbMeta>,
    err: Option<String>,
}

impl Tile {
    /// Take a thumbnail result. Results arrive out of order (newest first): a rough one after the
    /// final one replaces neither the picture nor the file's facts, which a rough read lacks
    /// (voltage, detectors; such files passed every detector filter). True when `meta` was taken.
    fn take(&mut self, stage: Stage, grey: Arc<fsb_engine::thumb::Thumb>, meta: ThumbMeta) -> bool {
        let newer = self.grey.is_none() || stage >= self.stage;
        if newer {
            self.grey = Some(grey);
            self.stage = stage;
        }
        if newer || self.meta.is_none() {
            self.meta = Some(meta);
            return true;
        }
        false
    }
}

#[derive(Default, Clone, Copy)]
struct ThumbStats {
    cache_hits: usize,
    rough: usize,
    full: usize,
    failed: usize,
    ms_rough: f64,
    ms_full: f64,
    ms_cache: f64,
}

/// Read by the dev build's benchmark (`--bench`).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "dev"), allow(dead_code))]
struct Switch {
    ms: f64,
    preloaded: bool,
    read_ms: f64,
    upload_ms: f64,
    w: usize,
    h: usize,
}

struct App {
    pal: Pal,
    args: Args,
    ctx: egui::Context,
    sched: Scheduler,
    loader: Loader,
    uploaded: view::Uploaded,
    gpu: view::Gpu,
    list_tx: Sender<ListReq>,
    list_rx: Receiver<ListRes>,

    // browser
    folder: Option<PathBuf>,
    path_text: String,
    recursive: bool,
    files: Vec<Arc<Entry>>,
    order: Vec<usize>,
    /// Subfolders of the open folder, and those the filter lets through.
    all_dirs: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
    /// The subfolder picked out with a click (Enter opens it).
    sel_dir: Option<PathBuf>,
    back: Vec<Place>,
    forward: Vec<Place>,
    /// Where a move still being listed started from, and the place to restore when it arrives.
    from: Option<Place>,
    restore: Option<Place>,
    /// Number of the latest folder request; older answers are ignored.
    open_gen: u64,
    loading: bool,
    list_error: Option<String>,
    /// The folder shown can't be read just now: the listing stays, and it is tried again.
    list_warning: Option<String>,
    picking: Option<fsb_engine::task::Task<Option<PathBuf>>>,
    /// Rows on screen (folders and images), the scroll position, and one to go back to.
    view_rows: std::ops::Range<usize>,
    scroll_y: f32,
    restore_scroll: Option<f32>,
    /// The folder being opened is the one remembered from last time: if it has gone, say nothing.
    quiet_open: bool,
    prefs: prefs::Prefs,
    filter: String,
    /// The browser's metadata filter: the value a file must have.
    meta_want: Option<meta_filter::Want>,
    /// What each file's thumbnail read, kept when its picture is dropped, for the metadata filter.
    metas: HashMap<u64, ThumbMeta>,
    /// A file's metadata arrived while the metadata filter is on: list again.
    metas_new: bool,
    sort: browser::Sort,
    /// Files ticked in the browser, for Batch: for the session only, nothing is written.
    ticked: std::collections::HashSet<PathBuf>,
    /// The browser shows only the ticked files.
    only_ticked: bool,
    batch: batch::Batch,
    figure: figure::Figure,
    video_out: video_out::VideoOut,
    tiles: HashMap<u64, Tile>,
    grid: bool,
    /// Thumbnail size in points, worked out from the browser's width and `grid_cols`.
    tile_px: f32,
    /// Thumbnail columns in the grid, 1 to 4.
    grid_cols: usize,
    visible: std::ops::Range<usize>,
    want_sig: (usize, usize, u64),
    list_gen: u64,
    scroll_to: Option<f32>,
    /// A scroll position the browser is gliding to, in the same units as `scroll_to`.
    glide_to: Option<f32>,
    cols: usize,
    stats: ThumbStats,
    list_ms: f64,
    open_at: Option<Instant>,

    // selection and view
    sel: Option<usize>,
    /// The file on screen while the name or metadata filter hides it, and the place in `order`
    /// where it would be: it stays shown, and the arrow keys go on from that place.
    held: Option<(Arc<Entry>, usize)>,
    channel: usize,
    shown: Option<Arc<Loaded>>,
    pending: Option<(u64, usize, Instant, bool)>,
    /// Frames drawn with the image of `pending` shown: its timing is dropped after a few.
    pending_frames: u32,
    last_switch: Option<Switch>,
    #[cfg(feature = "dev")]
    switches: Vec<Switch>,
    /// Pan and zoom of the main image, and of the image when it is in the small pane.
    im: pane::PanZoom,
    im_small: pane::PanZoom,
    /// The FFT is in the main area and the image in the small pane.
    swapped: bool,
    /// Where the divider between the FFT and the image sits (Bragg), as a share of the width.
    beside_split: f32,
    /// The picture that also moves read-ahead along has been drawn this frame.
    primary_drawn: bool,
    fft: fft_pane::FftPane,
    /// A frame past what the graphics card holds, drawn on its own from where it lies in its series.
    past_frame: Option<((u64, usize, usize), fsb_engine::layers::PlaneData)>,
    /// Spots marked on the FFT, per image.
    marks: marks::Marks,
    measure: measure_ui::Measure,
    /// Pixel sizes set by hand, for this session.
    hand_scales: measure_ui::HandScales,
    /// Undo and Redo, per image.
    history: history::History,
    /// A table being saved as CSV.
    csv_jobs: Vec<csv_out::CsvJob>,
    /// A 4D-STEM file's patterns and detectors.
    fourd: fourd_ui::FourDUi,
    spec: spectrum_ui::SpecUi,
    #[cfg(feature = "dev")]
    fourd_bench: Option<fourd_ui::FourDBench>,
    n2v: n2v_ui::N2vUi,
    /// The square the FFT can be taken from.
    region: region::Region,
    /// Colour map, limits and gamma of images and of FFTs, and which is being edited.
    disp: display::Display,
    picker: cmap_picker::Picker,
    hover: Option<(usize, usize, f32)>,

    // panels
    show_side: bool,
    /// Image details and speed figures, under the layers.
    /// The right column's sections.
    col: column::Column,
    /// Which GPU drawing place each image pane has.
    slots: pane::PaneSlots,
    /// The Info section: what has been read from files, and the pins.
    info: info::InfoState,
    show_keys: bool,
    /// Help › About, its licences, and the graphics adapter it reports.
    show_about: bool,
    show_notices: bool,
    about_icon: Option<egui::TextureHandle>,
    gpu_info: String,
    focus_path: bool,
    editing_path: bool,

    // timing
    t_main: Instant,
    /// ms from start to the window and GPU being ready (before the app itself is set up).
    t_window_gpu_ms: f64,
    frames: u64,
    first_ui_ms: Option<f64>,
    first_frame_ms: Option<f64>,
    last_frame: Option<Instant>,
    frame_ms: VecDeque<f64>,
    ui_ms: VecDeque<f64>,

    #[cfg(feature = "dev")]
    bench: Option<Bench>,
    #[cfg(feature = "dev")]
    shot: Option<Shot>,
    /// The window's title as last set: the selected file's name, then the program's.
    title: String,
    inbox: Vec<fsb_engine::sched::ThumbResult>,
    atlas: atlas::Atlas,
    /// Scroll speed of the browser (points per second, smoothed) and the last offset seen.
    scroll_v: f32,
    /// Series: frame shown, playing, frames per second (0 = one per screen refresh), clock.
    frame: usize,
    playing: bool,
    fps: f32,
    play_clock: f64,
    frames_played: u64,
    /// ms spent this frame in: background results, menu+status, side bar, inspector+image, scheduling.
    parts: [f64; 5],
    last_scroll: Option<(f32, Instant)>,
    scroll_sel_later: bool,
    layers: layers_ui::LayerPanel,
    /// An Up or Down key being held on a video.
    hold: Option<FrameHold>,
    /// What the arrow keys act on: whatever was clicked last.
    arrows: ArrowsOn,
    /// Where each place the arrows can belong to is on screen this frame.
    arrow_areas: Vec<([f32; 4], ArrowsOn)>,
    save: save_ui::SavePanel,
    /// What each pane drew this frame, and where, for pictures of the panes.
    drawn: Vec<(compare::Part, egui::Rect, bool)>,
}

/// Where the newest file is in the browser's order: last, unless sorted newest first.
fn newest_pos(n: usize, newest_first: bool) -> Option<usize> {
    match (n, newest_first) {
        (0, _) => None,
        (_, true) => Some(0),
        (n, false) => Some(n - 1),
    }
}

/// How soon playback looks again when the next frame isn't ready. A frame still being copied to
/// the GPU is moments away. A frame being processed wakes the window when it is done, and one
/// from a stopped or failed run may never come, so that case only needs a slow check.
fn play_retry(on_gpu: bool) -> Duration {
    Duration::from_millis(if on_gpu { 250 } else { 8 })
}

/// Whether copies waiting for the GPU are a reason to draw again: they move a little each frame,
/// from the main image's drawing or, with none drawn, from `pane::pump`.
fn copies_need_drawing(busy: bool) -> bool {
    busy
}

/// The channel to show on selecting a file: the one on screen if this is the same file, as after
/// a refresh or a new sort, and otherwise the first.
fn channel_on_select(shown: Option<(u64, usize)>, key: Option<u64>) -> usize {
    match (shown, key) {
        (Some((k, channel)), Some(e)) if k == e => channel,
        _ => 0,
    }
}

/// What to do about the selection when the folder's contents change.
#[derive(Clone, Copy, Debug, PartialEq)]
enum AfterChange {
    /// The newest file was selected: stay on the newest.
    Follow(usize),
    /// The selected file changed on disk: read it again.
    ReadAgain,
    Nothing,
}

/// Set aside (Nick, 29 Nov): moving the selection onto each new file as it arrives. It moved it
/// whatever the user was doing on the image shown; work on live acquisitions is for a later
/// branch, or another program. The selection now stays where the user put it.
const FOLLOW_NEWEST: bool = false;

fn after_change(was_newest: bool, n: usize, newest_first: bool, key: Option<u64>, key_now: Option<u64>) -> AfterChange {
    match newest_pos(n, newest_first) {
        Some(pos) if was_newest && FOLLOW_NEWEST => AfterChange::Follow(pos),
        _ if key_now.is_some() && key_now != key => AfterChange::ReadAgain,
        _ => AfterChange::Nothing,
    }
}

/// Holding Up or Down: which way, when it started and when the last frame was stepped.
#[derive(Clone, Copy)]
struct FrameHold {
    dir: isize,
    start: Instant,
    last: Instant,
}

/// Frames per second while Up or Down is held, after a short delay.
const HOLD_FPS: f64 = 30.0;
const HOLD_DELAY: Duration = Duration::from_millis(250);

impl App {
    fn new(ctx: egui::Context, args: Args, cache: Cache, thumbs_dir: PathBuf, uploaded: view::Uploaded, gpu: view::Gpu, t_main: Instant) -> Self {
        let threads = args.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(2));
        let c1 = ctx.clone();
        let sched = Scheduler::new(threads, cache, Box::new(move || c1.request_repaint()));
        let prefs = prefs::Prefs::new(&ctx, sched.cache(), thumbs_dir, args.scripted(), args.cache.is_some());
        let c2 = ctx.clone();
        let loader = Loader::new(args.threads.map_or(3, |n| n.min(3)), 4 << 30, Box::new(move || c2.request_repaint()));
        // Images read ahead go straight on to the GPU from the loading thread.
        let g = gpu.clone();
        loader.set_hook(Box::new(move |l| g.offer(l)));
        let c3 = ctx.clone();
        let (list_tx, list_rx) = nav::spawn_lister(move || c3.request_repaint());

        let pal = if args.light { style::LIGHT } else { style::DARK };
        style::apply(&ctx, &pal);
        let atlas_tex = atlas::Atlas::new(&ctx);
        let layer_panel = layers_ui::LayerPanel::new(&ctx, &args);
        let ctx_for_fft = ctx.clone();
        let mut app = App {
            pal,
            ctx,
            sched,
            loader,
            uploaded,
            gpu,
            list_tx,
            list_rx,
            folder: None,
            path_text: String::new(),
            recursive: args.recursive,
            files: vec![],
            order: vec![],
            all_dirs: vec![],
            dirs: vec![],
            sel_dir: None,
            back: vec![],
            forward: vec![],
            from: None,
            restore: None,
            open_gen: 0,
            loading: false,
            list_error: None,
            list_warning: None,
            picking: None,
            view_rows: 0..0,
            scroll_y: 0.0,
            restore_scroll: None,
            quiet_open: false,
            prefs,
            filter: String::new(),
            meta_want: None,
            metas: HashMap::new(),
            metas_new: false,
            sort: browser::Sort::default(),
            ticked: Default::default(),
            only_ticked: false,
            batch: Default::default(),
            figure: Default::default(),
            video_out: Default::default(),
            tiles: HashMap::new(),
            grid: !args.list,
            tile_px: 124.0,
            grid_cols: args.columns.unwrap_or(2).clamp(1, browser::MAX_COLUMNS),
            visible: 0..0,
            want_sig: (usize::MAX, 0, 0),
            list_gen: 0,
            scroll_to: None,
            glide_to: None,
            cols: 1,
            stats: ThumbStats::default(),
            list_ms: 0.0,
            open_at: None,
            sel: None,
            held: None,
            channel: 0,
            shown: None,
            pending: None,
            pending_frames: 0,
            last_switch: None,
            #[cfg(feature = "dev")]
            switches: vec![],
            im: pane::PanZoom::default(),
            im_small: pane::PanZoom::default(),
            swapped: false,
            beside_split: 0.5,
            primary_drawn: false,
            fft: fft_pane::FftPane::new(&ctx_for_fft, args.threads),
            past_frame: None,
            marks: marks::Marks::new(),
            measure: Default::default(),
            hand_scales: Default::default(),
            history: Default::default(),
            csv_jobs: Vec::new(),
            fourd: Default::default(),
            spec: Default::default(),
            #[cfg(feature = "dev")]
            fourd_bench: args.dev.bench_4d.clone().map(fourd_ui::FourDBench::new),
            n2v: Default::default(),
            region: region::Region::default(),
            disp: display::Display::new(args.cmap.unwrap_or(Colormap::TORCH)),
            picker: Default::default(),
            hover: None,
            show_side: true,
            col: Default::default(),
            slots: Default::default(),
            info: Default::default(),
            show_keys: false,
            show_about: false,
            show_notices: false,
            about_icon: None,
            gpu_info: String::new(),
            focus_path: false,
            editing_path: false,
            t_main,
            t_window_gpu_ms: 0.0,
            frames: 0,
            first_ui_ms: None,
            first_frame_ms: None,
            last_frame: None,
            frame_ms: VecDeque::new(),
            ui_ms: VecDeque::new(),
            #[cfg(feature = "dev")]
            bench: args.dev.bench.as_ref().map(|p| Bench::new(p.clone())),
            #[cfg(feature = "dev")]
            shot: args.dev.shot.clone().map(Shot::new),
            title: String::new(),
            inbox: Vec::new(),
            atlas: atlas_tex,
            scroll_v: 0.0,
            frame: 0,
            playing: false,
            fps: 30.0,
            play_clock: 0.0,
            frames_played: 0,
            parts: [0.0; 5],
            last_scroll: None,
            scroll_sel_later: false,
            layers: layer_panel,
            hold: None,
            arrows: ArrowsOn::Images,
            arrow_areas: Vec::new(),
            save: Default::default(),
            drawn: Vec::new(),
            args,
        };
        #[cfg(feature = "dev")]
        {
            app.save = save_ui::SavePanel::scripted(&app.args.dev);
        }
        app.apply_saved();
        if let Some(p) = app.args.open.clone().or_else(|| app.args.paths.first().cloned()) {
            app.load(p, None);
        } else if let Some(p) = app.saved_place() {
            app.load(p, None);
            app.quiet_open = true;
        }
        app
    }

    fn set_files(&mut self, l: Listing, keep_sel: bool) {
        let sel_key = self.sel_entry().map(|e| e.path.clone());
        self.files = l.files;
        self.all_dirs = l.dirs;
        self.list_gen += 1;
        self.visible = 0..0;
        self.view_rows = 0..0;
        self.reorder();
        self.sel = None;
        self.held = None;
        if keep_sel {
            if let Some(p) = sel_key {
                self.sel = self.order.iter().position(|&i| self.files[i].path == p);
                if self.sel.is_none() {
                    self.hold_hidden(|e| e.path == p);
                }
            }
        }
        // Drop pictures of files no longer listed (their keys changed or they are gone).
        let keys: HashSet<u64> = self.files.iter().map(|e| e.key).collect();
        self.tiles.retain(|k, _| keys.contains(k));
        self.metas.retain(|k, _| keys.contains(k));
    }

    fn reorder(&mut self) {
        let f = self.filter.to_lowercase();
        let want = self.meta_want.as_ref();
        let mut o: Vec<usize> = (0..self.files.len())
            .filter(|&i| f.is_empty() || self.files[i].name.to_lowercase().contains(&f))
            .filter(|&i| want.is_none_or(|w| meta_filter::matches(w, self.metas.get(&self.files[i].key))))
            .filter(|&i| !self.only_ticked || self.ticked.contains(&self.files[i].path))
            .collect();
        match self.sort {
            browser::Sort::Name => {}
            // Ties keep the folder's order.
            browser::Sort::Time => o.sort_by_key(|&i| (self.files[i].mtime, i)),
            browser::Sort::Newest => o.sort_by(|&a, &b| (self.files[b].mtime, a).cmp(&(self.files[a].mtime, b))),
        }
        self.order = o;
        self.dirs = self.all_dirs.iter().filter(|d| f.is_empty() || nav::dir_name(d).to_lowercase().contains(&f)).cloned().collect();
        self.list_gen += 1;
    }

    /// Tick or untick a file. Showing only ticked files, an unticked one stays on screen until the
    /// next move.
    pub(crate) fn toggle_tick(&mut self, path: PathBuf) {
        if !self.ticked.remove(&path) {
            self.ticked.insert(path);
        }
        if self.only_ticked {
            if self.ticked.is_empty() {
                self.only_ticked = false;
            }
            self.reorder_keeping_selection();
        }
    }

    /// Sort or filter the list again, staying on the selected file. One the filter hides stays on
    /// screen (`held`).
    fn reorder_keeping_selection(&mut self) {
        let key = self.sel_entry().map(|e| e.key);
        self.reorder();
        self.sel = key.and_then(|k| self.order.iter().position(|&i| self.files[i].key == k));
        self.held = None;
        if let (Some(k), None) = (key, self.sel) {
            self.hold_hidden(|e| e.key == k);
        }
    }

    /// Keep the file `is` picks (in the folder but not listed) as the one on screen, with the place
    /// in the list where it would be.
    fn hold_hidden(&mut self, is: impl Fn(&Entry) -> bool) {
        let Some(fi) = self.files.iter().position(|e| is(e)) else { return };
        let mtimes: Vec<u64> = self.files.iter().map(|e| e.mtime).collect();
        let at = place_in(&self.order, &mtimes, fi, self.sort);
        self.held = Some((self.files[fi].clone(), at));
    }

    /// Show `l` in place of the image shown. A large one left (a series of up to 2 GB, often no
    /// longer in the reader's memory, so this was its last copy) is freed on a thread of its own.
    fn replace_shown(&mut self, l: Arc<Loaded>) {
        let l = self.with_hand_scale(l);
        if let Some(old) = self.shown.replace(l).filter(|o| o.data.len() > 1 << 26) {
            drop_later(old);
        }
    }

    /// The pixel size set by hand on `own` (the image as read) changed: show the image with it. A
    /// 4D file's image is made again from the one on screen, its detector's: it was swapped for
    /// the file's summed image.
    pub(crate) fn rescaled(&mut self, own: Arc<Loaded>) {
        match remade_from(self.fourd_on(), self.shown.as_deref()) {
            Some(data) => self.fourd_show(data),
            None => self.replace_shown(own),
        }
    }

    /// The window's title: the selected file's name, then the program's.
    fn title_step(&mut self, ctx: &egui::Context) {
        let name = self.sel_entry().and_then(|e| e.path.file_name()).map(|n| n.to_string_lossy().into_owned());
        let title = match name {
            Some(n) => format!("{n} \u{2014} {}", identity::NAME),
            None => identity::NAME.to_string(),
        };
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
    }

    fn sel_entry(&self) -> Option<&Arc<Entry>> {
        self.sel.and_then(|s| self.order.get(s)).map(|&i| &self.files[i]).or(self.held.as_ref().map(|h| &h.0))
    }

    fn entry_at(&self, pos: usize) -> Option<&Arc<Entry>> {
        self.order.get(pos).map(|&i| &self.files[i])
    }

    /// Select the file at `pos` in the browser and start showing it.
    fn select(&mut self, pos: usize) {
        if self.order.is_empty() {
            return;
        }
        let pos = pos.min(self.order.len() - 1);
        let forward = self.sel.is_none_or(|s| pos >= s);
        let same_file = self.sel == Some(pos);
        self.gpu.refused.store(false, Ordering::Relaxed);
        self.sel = Some(pos);
        self.held = None;
        self.sel_dir = None;
        if !same_file {
            let key = self.entry_at(pos).map(|e| e.key);
            self.channel = channel_on_select(self.shown.as_ref().map(|s| (s.key, s.channel)), key);
        }
        self.scroll_to_sel();
        self.request_loads(forward);
        // Time the switch (online-only files are never read, so there is nothing to time).
        self.pending = None;
        self.pending_frames = 0;
        if let Some(e) = self.sel_entry().filter(|e| !e.online) {
            let pre = self.loader.get(e.key, self.channel).is_some();
            self.pending = Some((e.key, self.channel, Instant::now(), pre));
        }
    }

    fn request_loads(&mut self, forward: bool) {
        let listed: Vec<&Arc<Entry>> = self.order.iter().map(|&i| &self.files[i]).collect();
        let held = self.held.as_ref().map(|(e, at)| (e, *at));
        self.loader.want(reads_wanted(&listed, self.sel, held, self.channel, forward));
    }

    /// Bring the selection into view: gliding, when it moves on by itself or by a key.
    fn scroll_to_sel(&mut self) {
        self.scroll_to_sel_by(true);
    }

    fn scroll_to_sel_by(&mut self, glide: bool) {
        let Some(s) = self.sel else { return };
        let cols = if self.grid { self.cols.max(1) } else { 1 };
        // Subfolders fill the first rows.
        let extra = self.dirs.len().div_ceil(cols);
        let row = extra + s / cols;
        if self.view_rows.is_empty() {
            // Nothing drawn yet for this listing (columns unknown): scroll once it is laid out.
            self.scroll_sel_later = true;
            return;
        }
        let first = self.view_rows.start;
        let last = self.view_rows.end.saturating_sub(1);
        // Only scroll when the selection would leave the screen; keep a row of margin.
        if row <= first || row >= last {
            let rh = self.row_h();
            let rows_vis = (last.saturating_sub(first)).max(1);
            let top = if s < cols && extra < rows_vis { 0 } else if row <= first { row } else { (row + 2).saturating_sub(rows_vis) };
            let y = top as f32 * rh;
            if glide {
                self.glide_to = Some(y);
            } else {
                self.scroll_to = Some(y);
                self.glide_to = None;
            }
        }
    }

    /// Step a playing series on by the time since the last frame (or one frame per refresh).
    fn advance_play(&mut self, ctx: &egui::Context) {
        let Some(s) = self.shown.as_ref().filter(|s| s.nframes > 1) else { return };
        if !self.playing {
            return;
        }
        let nf = s.nframes;
        let steps = if self.fps == 0.0 {
            1
        } else {
            self.play_clock += self.frame_ms.back().copied().unwrap_or(16.0) / 1000.0 * self.fps as f64;
            let steps = self.play_clock.floor();
            self.play_clock -= steps;
            steps as usize
        };
        // With layers on, play only through finished frames and wait at the edge.
        for _ in 0..steps {
            let next = (self.frame + 1) % nf;
            let on_gpu = self.frame_on_gpu(next);
            if !self.layers.frame_ready(next) || !on_gpu {
                self.play_clock = 0.0;
                ctx.request_repaint_after(play_retry(on_gpu));
                return;
            }
            self.frame = next;
        }
        self.frames_played += 1;
        ctx.request_repaint();
    }

    /// False while this frame of the series on screen is still on its way to the GPU.
    fn frame_on_gpu(&self, f: usize) -> bool {
        self.shown.as_ref().is_none_or(|s| self.gpu.drawn_frame(view::gpu_id(s), f) == f)
    }

    /// Up and Down on a video: one frame per press; holding scrolls at a steady rate, waiting at
    /// the edge of what has been processed.
    fn frame_keys(&mut self, ctx: &egui::Context, nf: usize) {
        let first = |k: Key| ctx.input(|i| i.events.iter().any(|e| matches!(e, egui::Event::Key { key, pressed: true, repeat: false, .. } if *key == k)));
        let (fd, fu) = (first(Key::ArrowDown), first(Key::ArrowUp));
        let now = Instant::now();
        if fd || fu {
            let dir = if fd { 1 } else { -1 };
            self.playing = false;
            let next = self.frame as isize + dir;
            if next >= 0 && (next as usize) < nf {
                self.frame = next as usize;
            }
            self.hold = Some(FrameHold { dir, start: now, last: now });
            ctx.request_repaint();
            return;
        }
        let Some(mut h) = self.hold else { return };
        if !ctx.input(|i| i.key_down(if h.dir > 0 { Key::ArrowDown } else { Key::ArrowUp })) {
            self.hold = None;
            return;
        }
        ctx.request_repaint_after(Duration::from_millis(8));
        if now - h.start < HOLD_DELAY {
            h.last = now;
            self.hold = Some(h);
            return;
        }
        let due = ((now - h.last).as_secs_f64() * HOLD_FPS).floor() as usize;
        if due == 0 {
            return;
        }
        h.last += Duration::from_secs_f64(due as f64 / HOLD_FPS);
        for _ in 0..due {
            let next = self.frame as isize + h.dir;
            if next < 0 || next as usize >= nf {
                break;
            }
            if !self.layers.frame_ready(next as usize) || !self.frame_on_gpu(next as usize) {
                h.last = now;
                break;
            }
            self.frame = next as usize;
        }
        self.hold = Some(h);
    }

    /// Moving fast enough that full-size thumbnails would not be seen anyway.
    fn flinging(&self) -> bool {
        self.scroll_v.abs() > 2500.0
    }

    /// Track scroll speed from the scroll offset each frame.
    fn note_scroll(&mut self, y: f32) {
        let now = Instant::now();
        if let Some((y0, t0)) = self.last_scroll {
            let dt = (now - t0).as_secs_f32().max(1e-4);
            let v = (y - y0) / dt;
            // Smooth over about 50 ms; drop to zero quickly when it stops.
            let a = (dt / 0.05).min(1.0);
            self.scroll_v = if (y - y0).abs() < 0.5 { self.scroll_v * (1.0 - a) } else { self.scroll_v + a * (v - self.scroll_v) };
        }
        self.last_scroll = Some((y, now));
        if self.scroll_v.abs() > 50.0 {
            self.ctx.request_repaint(); // keep measuring until it has settled
        }
    }

    fn row_h(&self) -> f32 {
        if self.grid { self.tile_px + 26.0 } else { 34.0 }
    }

    // ------------------------------------------------------------ per-frame work

    fn poll_background(&mut self) {
        while let Ok(r) = self.list_rx.try_recv() {
            match r {
                ListRes::Opened { generation, dir, listing, ms, file } => {
                    if generation == self.open_gen {
                        self.on_opened(dir, listing, ms, file);
                    }
                }
                ListRes::Failed { generation, path, message } => {
                    if generation == self.open_gen {
                        self.on_failed(path, message);
                    }
                }
                ListRes::Unreachable { generation, message } => {
                    if generation == self.open_gen {
                        self.list_warning = Some(format!("{message}: folder unreachable, retrying"));
                    }
                }
                ListRes::Reachable { generation } => {
                    if generation == self.open_gen {
                        self.list_warning = None;
                    }
                }
                ListRes::Changed { generation, listing: l } => {
                    if generation == self.open_gen {
                        let was_newest = self.sel.is_some() && self.sel == newest_pos(self.order.len(), self.sort == browser::Sort::Newest);
                        let key = self.sel_entry().map(|e| e.key);
                        self.set_files(l, true);
                        let key_now = self.sel_entry().map(|e| e.key);
                        match after_change(was_newest, self.order.len(), self.sort == browser::Sort::Newest, key, key_now) {
                            AfterChange::Follow(pos) => self.select(pos),
                            AfterChange::ReadAgain => self.request_loads(true),
                            AfterChange::Nothing => {}
                        }
                    }
                }
            }
        }
        // Thumbnails arrive as grey pixels. Every one updates the file's small picture in the
        // atlas (cheap); full-size textures are made only for files on screen, a few per frame,
        // and not at all while the list is flung.
        while let Ok(r) = self.sched.rx.try_recv() {
            self.inbox.push(r);
        }
        let t0 = Instant::now();
        let mut minis = 0;
        while let Some(r) = self.inbox.pop() {
            match r.result {
                Ok((t, meta)) => {
                    if r.from_cache {
                        self.stats.cache_hits += 1;
                        self.stats.ms_cache += r.ms;
                    } else if r.stage == Stage::Rough {
                        self.stats.rough += 1;
                        self.stats.ms_rough += r.ms;
                    } else {
                        self.stats.full += 1;
                        self.stats.ms_full += r.ms;
                    }
                    if self.atlas.stage(r.key).is_none_or(|s| s < r.stage) {
                        self.atlas.put(r.key, &t, r.stage);
                        minis += 1;
                    }
                    let tile = self.tiles.entry(r.key).or_insert(Tile { tex: None, tex_stage: Stage::Rough, grey: None, stage: r.stage, meta: None, err: None });
                    if tile.take(r.stage, Arc::new(t), meta.clone()) {
                        // A file that arrives not matching drops out of the list.
                        self.metas_new |= self.meta_want.as_ref().is_some_and(|w| !meta_filter::matches(w, Some(&meta)));
                        self.metas.insert(r.key, meta);
                    }
                }
                Err(e) => {
                    self.stats.failed += 1;
                    self.tiles.insert(r.key, Tile { tex: None, tex_stage: Stage::Final, grey: None, stage: Stage::Final, meta: None, err: Some(e) });
                }
            }
            if minis >= 256 || t0.elapsed().as_secs_f64() > 0.002 {
                break;
            }
        }
        if std::mem::take(&mut self.metas_new) {
            self.reorder_keeping_selection();
        }
        // Full-size textures for on-screen tiles that need one.
        if !self.flinging() {
            let mut n = 0;
            for q in self.visible.clone() {
                let Some(key) = self.entry_at(q).map(|e| e.key) else { continue };
                let Some(tile) = self.tiles.get_mut(&key) else { continue };
                let Some(g) = tile.grey.clone() else { continue };
                if tile.tex.is_some() && tile.tex_stage >= tile.stage {
                    continue;
                }
                let img = egui::ColorImage::from_gray([g.w, g.h], &g.grey);
                match &mut tile.tex {
                    Some(h) => h.set(img, TextureOptions::LINEAR),
                    None => tile.tex = Some(self.ctx.load_texture(format!("t{key}"), img, TextureOptions::LINEAR)),
                }
                tile.tex_stage = tile.stage;
                n += 1;
                if n >= 12 || t0.elapsed().as_secs_f64() > 0.003 {
                    self.ctx.request_repaint();
                    break;
                }
            }
        }
        if !self.inbox.is_empty() {
            self.ctx.request_repaint();
        }
        // GPU copies: keep the ones the loader still holds (read-ahead) and the one shown.
        if self.gpu.cache.lock().unwrap().len() > 8 || self.gpu.has_ready() {
            let mut keep: HashSet<(u64, usize)> = self.loader.held().into_iter().collect();
            if let Some(s) = &self.shown {
                keep.insert(view::gpu_id(s));
            }
            keep.extend(self.layers.gpu_ids());
            keep.extend(self.fft.gpu_ids());
            self.gpu.retain(&keep);
        }
        // Main image: show it as soon as the loader has it.
        if let Some(e) = self.sel_entry().cloned() {
            let ch = self.channel;
            if self.shown.as_ref().is_none_or(|s| s.key != e.key || s.channel != ch) {
                if let Some(Err(_)) = self.loader.get(e.key, ch) {
                    self.pending = None; // unreadable: nothing will be drawn
                }
                if let Some(Ok(l)) = self.loader.get(e.key, ch) {
                    let same_size = self.shown.as_ref().is_some_and(|s| s.meta.w == l.meta.w && s.meta.h == l.meta.h);
                    if !same_size {
                        self.im.fit = true;
                    }
                    self.replace_shown(l);
                    self.frame = 0;
                    self.playing = false;
                }
            } else if let Some(Ok(l)) = self.loader.get(e.key, ch) {
                // The rest of a series has arrived.
                if self.shown.as_ref().is_some_and(|s| l.nframes > s.nframes) {
                    self.replace_shown(l);
                }
            }
        }
        // Image switch timing: from the key press to the frame that drew the new image.
        if let Some((k, ch, t0, pre)) = self.pending {
            let up = *self.uploaded.lock().unwrap();
            if let Some((uk, uch, tu, ums)) = up {
                if uk == k && uch == ch && tu >= t0 {
                    let s = self.shown.as_ref().unwrap();
                    let sw = Switch { ms: (tu - t0).as_secs_f64() * 1e3, preloaded: pre, read_ms: s.read_ms, upload_ms: ums, w: s.meta.w, h: s.meta.h };
                    self.last_switch = Some(sw);
                    #[cfg(feature = "dev")]
                    self.switches.push(sw);
                    self.pending = None;
                }
            }
            // Already on the GPU (e.g. flicking back to the same image).
            if self.pending.is_some() {
                if let Some(s) = &self.shown {
                    if s.key == k && s.channel == ch && up.is_some_and(|u| u.0 == k && u.1 == ch && u.2 < t0) {
                        let sw = Switch { ms: 0.0, preloaded: true, read_ms: s.read_ms, upload_ms: 0.0, w: s.meta.w, h: s.meta.h };
                        self.last_switch = Some(sw);
                        self.pending = None;
                    }
                }
            }
            // Once the image is shown its copy to the card is seen within a frame or two. When it
            // never is (no image pane drawn, as with the Noise2Void view open, or a filter's result
            // or a 4D detector image drawn instead of the file's own pixels), the timing goes, so
            // that the window doesn't redraw for ever waiting for it.
            if self.pending.is_some() && self.shown.as_ref().is_some_and(|s| s.key == k && s.channel == ch) {
                self.pending_frames += 1;
                if self.pending_frames > 10 {
                    self.pending = None;
                }
            }
        }
    }

    /// Tell the scheduler what is on screen, and drop far-away thumbnails if there are many.
    fn update_wanted(&mut self) {
        let fling = self.flinging();
        let sig = (self.visible.start, self.visible.end, self.list_gen ^ (fling as u64) << 63);
        if sig == self.want_sig {
            return;
        }
        self.want_sig = sig;
        let n = self.order.len();
        let vis: Vec<Arc<Entry>> = self.visible.clone().filter_map(|p| self.entry_at(p).cloned()).collect();
        let span = self.visible.len().max(20);
        // Look further ahead the faster the list moves: one second of travel, in the
        // direction of travel first.
        let per_s = (self.scroll_v.abs() / self.row_h().max(1.0)) as usize * self.cols.max(1);
        let reach = (2 * span).max(per_s).min(600);
        let ahead: Vec<usize> = (self.visible.end..(self.visible.end + reach).min(n)).collect();
        let behind: Vec<usize> = (self.visible.start.saturating_sub(reach)..self.visible.start).rev().collect();
        let (first, second) = if self.scroll_v < 0.0 { (behind, ahead) } else { (ahead, behind) };
        let near: Vec<Arc<Entry>> = first.iter().chain(second.iter().take(span)).filter_map(|&p| self.entry_at(p).cloned()).collect();
        // Rough pictures (for the small fling previews) of everything within 1500 files,
        // nearest first.
        let mut rest = Vec::new();
        // `visible` is only brought up to date while the browser is drawn, so after the list
        // shrinks with the browser folded it can lie past the end: nothing is taken for granted.
        for d in 1..=1500usize {
            let a = self.visible.end + d;
            if let Some(e) = (a < n).then(|| self.entry_at(a)).flatten() {
                rest.push(e.clone());
            }
            if let Some(e) = self.visible.start.checked_sub(d).and_then(|b| self.entry_at(b)) {
                rest.push(e.clone());
            }
            if a >= n && self.visible.start < d {
                break;
            }
        }
        if self.tiles.len() > MAX_TEXTURES {
            let keep: HashSet<u64> = vis.iter().chain(near.iter()).map(|e| e.key).collect();
            let drop: Vec<u64> = self.tiles.iter().filter(|(k, t)| t.err.is_none() && !keep.contains(k)).map(|(k, _)| *k).collect();
            for k in drop {
                // The small picture stays in the atlas.
                self.tiles.remove(&k);
            }
        }
        // On screen but its picture was dropped earlier: make it again (from the disk cache).
        for e in &vis {
            if !e.online && !self.tiles.contains_key(&e.key) {
                self.sched.forget(e.key);
            }
        }
        if fling {
            // Flung: full-quality pictures would not be seen; only make missing small ones.
            let atlas = &self.atlas;
            let vis: Vec<Arc<Entry>> = vis.into_iter().filter(|e| atlas.uv(e.key).is_none()).collect();
            let near: Vec<Arc<Entry>> = near.into_iter().filter(|e| atlas.uv(e.key).is_none()).collect();
            self.sched.want(vis, near, rest, false);
        } else {
            self.sched.want(vis, near, rest, true);
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        self.nav_keys(ctx);
        self.shortcut_keys(ctx);
        let esc = ctx.input(|i| i.key_pressed(Key::Escape));
        if ctx.text_edit_focused() {
            // The arrows belong to the text box.
            if esc {
                ctx.memory_mut(|m| m.stop_text_input());
            }
            self.hold = None;
            return;
        }
        if let Some(id) = ctx.memory(|m| m.focused()) {
            // A control just used keeps no hold on the arrows: one key does one thing.
            let wanted = ctx.input(|i| [Key::ArrowLeft, Key::ArrowRight, Key::ArrowUp, Key::ArrowDown, Key::Escape].iter().any(|k| i.key_down(*k)));
            if !wanted {
                self.hold = None;
                return;
            }
            ctx.memory_mut(|m| m.surrender_focus(id));
        }
        // Esc closes an open menu first, and otherwise backs out of the layers.
        if esc && !egui::Popup::is_any_open(ctx) {
            self.layers.deselect();
            self.arrows = ArrowsOn::Images;
        }
        let n = self.order.len();
        let cols = if self.grid { self.cols.max(1) } else { 1 };
        let on = self.arrows_now();
        // On a video, Up and Down step through its frames, while the arrows are on the images.
        let video = self.shown.clone().filter(|s| s.meta.frames > 1 && self.sel_entry().is_some_and(|e| e.key == s.key));
        match &video {
            Some(v) if on == ArrowsOn::Images => self.frame_keys(ctx, v.nframes),
            _ => self.hold = None,
        }
        // Left or Right held on a setting: previews while it repeats, the full result once let go.
        let nudges = |a| matches!(route(a, false, on, video.is_some()), Action::NudgeLess(_) | Action::NudgeMore(_));
        let held = ctx.input(|i| (i.key_down(Key::ArrowLeft) && nudges(Arrow::Left)) || (i.key_down(Key::ArrowRight) && nudges(Arrow::Right)));
        self.layers.nudge_held(held);
        let (home, end, pd, pu) = ctx.input(|i| (i.key_pressed(Key::Home), i.key_pressed(Key::End), i.key_pressed(Key::PageDown), i.key_pressed(Key::PageUp)));
        let pressed = ctx.input(|i| {
            [(Key::ArrowLeft, Arrow::Left), (Key::ArrowRight, Arrow::Right), (Key::ArrowUp, Arrow::Up), (Key::ArrowDown, Arrow::Down)].into_iter().find(|(k, _)| i.key_pressed(*k)).map(|(_, a)| a)
        });
        let action = pressed.map_or(Action::None, |a| route(a, false, on, video.is_some()));
        match action {
            Action::PrevView | Action::NextView => self.layers.cmp.mode = self.layers.cmp.mode.step_among(action == Action::NextView, &self.layers.view_modes()),
            Action::NudgeLess(pi) => self.nudge_setting(pi, false),
            Action::NudgeMore(pi) => self.nudge_setting(pi, true),
            Action::LayerAbove | Action::LayerBelow => {
                let order = self.layers.row_order();
                if let Some(id) = step_selection(&order, &self.layers.selection(), action == Action::LayerAbove) {
                    self.layers.set_selection(vec![id]);
                }
            }
            _ => {}
        }
        if n > 0 {
            // A file the filter hides sits between two listed ones: forward from the one before
            // its place, back from the one after.
            let (fwd, back) = match &self.held {
                Some((_, at)) => (*at as isize - 1, *at as isize),
                None => (self.sel.unwrap_or(0) as isize, self.sel.unwrap_or(0) as isize),
            };
            let page = self.visible.len().max(1) as isize;
            let target = match action {
                Action::NextImage => Some(fwd + 1),
                Action::PrevImage => Some(back - 1),
                Action::RowDown => Some(fwd + cols as isize),
                Action::RowUp => Some(back - cols as isize),
                _ if home => Some(0),
                _ if end => Some(n as isize - 1),
                _ if pd => Some(fwd + page),
                _ if pu => Some(back - page),
                _ => None,
            };
            if let Some(t) = target.and_then(|t| move_target(t, n, self.held.is_some())) {
                if Some(t) != self.sel || self.held.is_some() {
                    self.select(t);
                }
            }
        }
    }

    fn next_channel(&mut self) {
        let nch = self.shown.as_ref().map_or(1, |s| s.meta.channels.len());
        if nch > 1 {
            self.set_channel((self.channel + 1) % nch);
        }
    }

    fn set_channel(&mut self, ch: usize) {
        if ch == self.channel {
            return;
        }
        self.channel = ch;
        self.request_loads(true);
        if let Some(e) = self.sel_entry() {
            self.pending = Some((e.key, ch, Instant::now(), self.loader.get(e.key, ch).is_some()));
            self.pending_frames = 0;
        }
    }
}

/// The pixels a 4D file's image on screen is made again from when its pixel size changes (its
/// first frame), or None for any other image, which is shown afresh from the file.
fn remade_from(fourd_on: bool, shown: Option<&Loaded>) -> Option<Vec<f32>> {
    let s = shown.filter(|_| fourd_on)?;
    s.data.get(..s.meta.w * s.meta.h).map(|d| d.to_vec())
}

/// The listed file a key moves to from place `target`, of `n` listed: past either end, the last
/// one that way, or for a file the name filter hides (`held`) nowhere, as it is already the last
/// one that way (Left on one that sorts before every listed file went to the first listed one).
fn move_target(target: isize, n: usize, held: bool) -> Option<usize> {
    if held && !(0..n as isize).contains(&target) {
        return None;
    }
    Some(target.clamp(0, n as isize - 1) as usize)
}

/// What to read: the file on screen (all its frames, in `channel`), then the first frames of the
/// listed files most likely next. The one on screen is the selected one in `listed`, or one the
/// name filter hides (`held`, with its place among the listed ones), which was not read before:
/// it couldn't change channel or be read again.
fn reads_wanted(listed: &[&Arc<Entry>], sel: Option<usize>, held: Option<(&Arc<Entry>, usize)>, channel: usize, forward: bool) -> Vec<loader::Req> {
    let mut list = Vec::new();
    let around: Vec<isize> = match (sel, held) {
        (Some(s), _) => {
            let steps: [isize; 5] = if forward { [0, 1, 2, -1, 3] } else { [0, -1, -2, 1, -3] };
            steps.iter().map(|d| s as isize + d).collect()
        }
        (None, Some((e, at))) => {
            if !e.online {
                list.push((e.key, channel, e.path.clone(), true));
            }
            // Next is the listed file at its place, previous the one before.
            vec![at as isize, at as isize - 1, at as isize + 1]
        }
        (None, None) => return list,
    };
    for (k, p) in around.into_iter().enumerate() {
        let Some(e) = usize::try_from(p).ok().and_then(|p| listed.get(p)) else { continue };
        if e.online {
            continue;
        }
        let shown = sel.is_some() && k == 0;
        list.push((e.key, if shown { channel } else { 0 }, e.path.clone(), shown));
    }
    list
}

/// Where file `fi` of the folder (file times `mtimes`) would be in the listed `order`: how many
/// listed files come before it. `order` is the folder's order, or by time either way with ties in
/// the folder's order.
fn place_in(order: &[usize], mtimes: &[u64], fi: usize, sort: browser::Sort) -> usize {
    let before = |i: usize| match sort {
        browser::Sort::Name => i < fi,
        browser::Sort::Time => (mtimes[i], i) < (mtimes[fi], fi),
        browser::Sort::Newest => (mtimes[i], fi) > (mtimes[fi], i),
    };
    order.iter().filter(|&&i| before(i)).count()
}

// ---------------------------------------------------------------- drawing

/// One frame of the browser gliding towards `target`: most of the way in a tenth of a second, so
/// that it keeps up with a held key. Returns the new scroll position and whether it has arrived.
fn glide_step(now: f32, target: f32, dt: f32) -> (f32, bool) {
    const TAU: f32 = 0.04;
    let d = target - now;
    if d.abs() < 0.5 {
        return (target, true);
    }
    let k = 1.0 - (-dt.clamp(0.001, 0.1) / TAU).exp();
    (now + d * k, false)
}

fn human_size(b: u64) -> String {
    if b >= 1 << 30 {
        format!("{:.1} GB", b as f64 / (1u64 << 30) as f64)
    } else if b >= 1 << 20 {
        format!("{:.0} MB", b as f64 / (1u64 << 20) as f64)
    } else {
        format!("{:.0} kB", b as f64 / 1024.0)
    }
}

impl App {
    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        use commands::Command as C;
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                self.item(ui, C::OpenFolder);
                self.item(ui, C::OpenFile);
                if self.prefs.remember {
                    ui.menu_button("Open recent", |ui| {
                        if self.prefs.recent.is_empty() {
                            ui.add_enabled(false, egui::Button::new("No recent folders"));
                        }
                        for d in self.prefs.recent.clone() {
                            if ui.button(d.to_string_lossy()).clicked() {
                                self.go(d);
                                ui.close();
                            }
                        }
                    });
                }
                self.item(ui, C::Refresh);
                ui.separator();
                self.item(ui, C::Save);
                self.item(ui, C::ExportTiff);
                self.item(ui, C::ExportPng);
                self.item(ui, C::ExportFigure);
                self.item(ui, C::ExportVideo);
                self.item(ui, C::Batch);
                ui.separator();
                self.item(ui, C::Settings);
                ui.separator();
                self.item(ui, C::Quit);
            });
            ui.menu_button("Edit", |ui| {
                self.item(ui, C::Undo);
                self.item(ui, C::Redo);
            });
            ui.menu_button("Image", |ui| {
                self.item(ui, C::Fit);
                self.item(ui, C::ActualPixels);
                self.item(ui, C::NextChannel);
                ui.separator();
                self.item(ui, C::Tick);
                self.item(ui, C::UntickAll);
            });
            if !self.filters_hidden() {
                let filters = ui.menu_button("Filters", |ui| {
                    self.filter_list(ui);
                    ui.separator();
                    self.item(ui, C::KeepLayers);
                });
                self.layers.note_rect("filters_menu", filters.response.rect);
            }
            ui.menu_button("Help", |ui| {
                self.item(ui, C::KeyboardShortcuts);
                self.item(ui, C::CopyDiagnostics);
                self.item(ui, C::About);
            });
        });
    }
}

impl App {
    /// What the arrow keys act on now.
    pub(crate) fn arrows_now(&self) -> ArrowsOn {
        self.arrows.now(self.layers.selected_one(), self.layers.has_selection())
    }

    /// Record where a place the arrows can belong to is drawn this frame.
    pub(crate) fn arrow_area(&mut self, r: egui::Rect, on: ArrowsOn) {
        self.arrow_areas.push(([r.left(), r.top(), r.right(), r.bottom()], on));
    }

    /// A press on a panel gives the arrows to the place under it. Presses in menus, popups and
    /// windows don't, so adding a layer from a menu leaves them where they were.
    fn arrow_click(&mut self, ctx: &egui::Context) {
        let Some(q) = ctx.input(|i| if i.pointer.primary_pressed() { i.pointer.interact_pos() } else { None }) else { return };
        if !ctx.layer_id_at(q).is_some_and(|l| l.order == egui::Order::Background) {
            return;
        }
        if let Some(on) = clicked_area(&self.arrow_areas, q.x, q.y) {
            self.arrows = on;
        }
    }

    /// Called by the layout once the menu, status line and browser are drawn, before anything that
    /// draws an image. The status line therefore shows what was under the pointer last frame.
    pub(crate) fn start_drawing_images(&mut self) {
        self.slots.begin_frame();
        self.hover = None;
        self.fft.hover = None;
        self.primary_drawn = false;
        self.drawn.clear();
        self.layers.begin_controls();
    }
}

impl eframe::App for App {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw: &mut egui::RawInput) {
        #[cfg(feature = "dev")]
        self.script_events(raw);
        self.picker.take_keys(raw);
    }

    fn on_exit(&mut self) {
        self.save.stop_for_exit();
        self.prefs_exit();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let t_ui = Instant::now();
        let ctx = ui.ctx().clone();
        if self.first_ui_ms.is_none() {
            self.first_ui_ms = Some(self.t_main.elapsed().as_secs_f64() * 1e3);
        } else if self.first_frame_ms.is_none() {
            // The second call starts after the first frame was handed to the GPU.
            self.first_frame_ms = Some(self.t_main.elapsed().as_secs_f64() * 1e3);
        }
        if let Some(l) = self.last_frame {
            self.frame_ms.push_back((t_ui - l).as_secs_f64() * 1e3);
            if self.frame_ms.len() > 120 {
                self.frame_ms.pop_front();
            }
        }
        self.last_frame = Some(t_ui);
        self.frames += 1;

        #[cfg(feature = "dev")]
        self.bench_step(&ctx);
        self.advance_play(&ctx);
        let mut parts = [0f64; 5];
        let mut lap = Instant::now();
        let mut tick = |i: usize| {
            parts[i] = lap.elapsed().as_secs_f64() * 1e3;
            lap = Instant::now();
        };
        self.poll_background();
        tick(0);
        self.keys(&ctx);
        self.nav_step(&ctx);
        self.fourd_step(&ctx);
        self.spectrum_step(&ctx);
        self.layers_step(&ctx);
        self.fft_step(&ctx);
        self.marks_step();
        self.history_step(&ctx);

        self.layout(ui, &mut tick);
        self.arrow_click(&ctx);
        self.keys_window(&ctx);
        self.about_window(&ctx);
        self.batch_window(&ctx);
        self.n2v_each_window(&ctx);
        self.figure_window(&ctx);
        self.video_out_window(&ctx);
        self.settings_window(&ctx);
        self.layer_tools_step(&ctx);
        self.prefs_step();
        tick(3);
        self.update_wanted();
        tick(4);
        #[cfg(feature = "dev")]
        self.shot_step(&ctx);
        self.title_step(&ctx);
        #[cfg(feature = "dev")]
        self.measure_demo_step();
        self.measure.took_right = false;
        self.save_step(&ctx);
        self.csv_step();
        #[cfg(feature = "dev")]
        {
            self.bench_layers_step(&ctx);
            self.bench_video_step(&ctx);
            self.bench_pca_step(&ctx);
            self.bench_4d_step(&ctx);
        }
        self.parts = parts;

        self.ui_ms.push_back(t_ui.elapsed().as_secs_f64() * 1e3);
        if self.ui_ms.len() > 120 {
            self.ui_ms.pop_front();
        }
        #[cfg(feature = "dev")]
        if let Some(b) = &mut self.bench {
            b.frame(t_ui.elapsed().as_secs_f64() * 1e3);
        }
        // Keep drawing while read-ahead images are still being copied to the GPU; with no main
        // image drawn, the copies are moved along here.
        let busy = self.gpu.busy.load(Ordering::Relaxed);
        if busy && !self.primary_drawn {
            pane::pump(&ctx);
        }
        // Waiting for an image to be read needs no redraws: the reader wakes the window.
        let shown_pending = self.pending.is_some_and(|(k, ch, ..)| self.shown.as_ref().is_some_and(|s| s.key == k && s.channel == ch));
        if self.layers.slow_running() {
            ctx.request_repaint_after(Duration::from_millis(200));
        }
        #[cfg(feature = "dev")]
        let benching = self.bench.is_some();
        #[cfg(not(feature = "dev"))]
        let benching = false;
        if benching || shown_pending || copies_need_drawing(busy) || self.layers.needs_repaint() {
            ctx.request_repaint();
        }
    }
}


/// Drop something large (an image or series, held 4D data, the card's copy of it) on a thread of
/// its own: freeing many gigabytes takes long enough to stall the window.
pub(crate) fn drop_later<T: Send + 'static>(x: T) {
    std::thread::spawn(move || drop(x));
}

/// What a background task (`fsb_engine::task::Task`) calls when it ends: a new frame, in which
/// the window takes its result.
pub(crate) fn repaint(ctx: &egui::Context) -> impl Fn() + Send + Sync + 'static {
    let c = ctx.clone();
    move || c.request_repaint()
}

// ---------------------------------------------------------------- main

/// A release build on Windows has no console of its own. When started from a terminal, use that
/// terminal for messages and errors. Output sent to a file or pipe is left as it is.
#[cfg(windows)]
fn attach_console() {
    use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE};
    unsafe {
        if GetStdHandle(STD_OUTPUT_HANDLE).is_null() && GetStdHandle(STD_ERROR_HANDLE).is_null() {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

/// Whether Vulkan offers a separate graphics card: then it alone is set up. Only the processor's
/// own graphics through Vulkan isn't enough, as DirectX 12 might offer a card that Vulkan doesn't.
#[cfg(windows)]
fn vulkan_card() -> bool {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    adapters.iter().any(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
}

/// Memory from mimalloc on Windows (see `fsb_engine::tune_memory`).
#[cfg(windows)]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> eframe::Result {
    fsb_engine::tune_memory();
    #[cfg(windows)]
    attach_console();
    let t_main = Instant::now();
    let args = parse_args();
    about::crash_message(!args.scripted());
    fsb_save::set_software(about::version_line());
    #[cfg(feature = "dev")]
    if args.dev.needs_file() && args.open.is_none() && args.paths.is_empty() {
        eprintln!("This option needs a folder or file to open.");
        std::process::exit(2);
    }
    // Thumbnails go to disk only with --cache or when turned on in Settings.
    let thumbs_dir = prefs::thumbs_dir();
    if args.clear_cache {
        match &args.cache {
            Some(d) => {
                Cache::clear(d);
            }
            None => {
                prefs::remove_thumb_files(&thumbs_dir);
            }
        }
    }
    let cache = match &args.cache {
        Some(d) => Cache::new(d.clone(), THUMB),
        None if !args.scripted() && prefs::thumbs_on(&thumbs_dir) => Cache::new(thumbs_dir.clone(), THUMB),
        None => Cache::in_memory(THUMB),
    };
    let (w, h) = args.size.unwrap_or((1600.0, 1000.0));
    let mut opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([w, h]).with_title(identity::NAME).with_app_id(identity::APP_ID).with_icon(identity::window_icon()),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    // Long series need more texture layers than the default of 256.
    if let egui_wgpu::WgpuSetup::CreateNew(c) = &mut opts.wgpu_options.wgpu_setup {
        let base = c.device_descriptor.clone();
        c.device_descriptor = Arc::new(move |adapter| {
            let mut d = base(adapter);
            d.required_limits.max_texture_array_layers = adapter.limits().max_texture_array_layers;
            d
        });
    }
    #[cfg(windows)]
    if !(args.software || args.integrated) && std::env::var_os("WGPU_BACKEND").is_none() && vulkan_card() {
        // Setting up DirectX 12 beside Vulkan took 0.2 s of every start (Ryzen 9 7950X, RTX 4080
        // SUPER: the window and card ready in 0.49-0.62 s, with Vulkan alone 0.31-0.35 s, this
        // check included). The card chosen is the same: with every interface set up, the first
        // graphics card is taken, and Vulkan's come before DirectX 12's.
        if let egui_wgpu::WgpuSetup::CreateNew(c) = &mut opts.wgpu_options.wgpu_setup {
            c.instance_descriptor.backends = wgpu::Backends::VULKAN;
        }
    }
    if args.software || args.integrated {
        // Without the discrete graphics card: the processor's own graphics, or Windows' software
        // renderer (WARP).
        let (kind, what) = if args.software { (wgpu::DeviceType::Cpu, "software") } else { (wgpu::DeviceType::IntegratedGpu, "integrated") };
        if let egui_wgpu::WgpuSetup::CreateNew(c) = &mut opts.wgpu_options.wgpu_setup {
            if cfg!(windows) && args.software {
                c.instance_descriptor.backends = wgpu::Backends::DX12;
            }
            c.native_adapter_selector = Some(Arc::new(move |adapters, _| {
                adapters.iter().find(|a| a.get_info().device_type == kind).cloned().ok_or_else(|| format!("no {what} graphics adapter found"))
            }));
        }
    }
    if args.offscreen {
        opts.viewport = opts.viewport.with_position([-4000.0, -3000.0]).with_active(false);
    }
    #[cfg(feature = "dev")]
    if args.dev.timed() {
        // Measure real frame times, not the monitor's refresh interval.
        opts.wgpu_options.surface.present_mode = wgpu::PresentMode::AutoNoVsync;
    }
    eframe::run_native(
        identity::NAME,
        opts,
        Box::new(move |cc| {
            let t_wg = t_main.elapsed().as_secs_f64() * 1e3;
            let rs = cc.wgpu_render_state.as_ref().expect("wgpu renderer");
            let up: view::Uploaded = Arc::new(Mutex::new(None));
            let gpu = view::init(rs, up.clone());
            style::fonts(&cc.egui_ctx);
            let mut app = App::new(cc.egui_ctx.clone(), args, cache, thumbs_dir, up, gpu, t_main);
            app.t_window_gpu_ms = t_wg;
            let info = rs.adapter.get_info();
            app.gpu_info = format!("{} ({:?}, driver {} {})", info.name, info.backend, info.driver, info.driver_info);
            if app.args.verbose || app.args.scripted() {
                eprintln!("GPU adapter: {:?}", rs.adapter.get_info());
            }
            Ok(Box::new(app))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::cache_base;

    #[test]
    fn a_4d_file_s_image_is_made_again_from_the_one_on_screen_when_its_scale_changes() {
        let meta = ThumbMeta { w: 2, h: 2, frames: 1, ..Default::default() };
        let shown = loader::loaded_from(1, 0, "a.mib".into(), meta, vec![1.0, 2.0, 3.0, 4.0], 1, 7);
        assert_eq!(remade_from(true, Some(&shown)), Some(vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(remade_from(false, Some(&shown)), None);
        assert_eq!(remade_from(true, None), None);
    }

    #[test]
    fn a_rough_thumbnail_arriving_after_the_final_one_keeps_the_final_one_s_facts() {
        let grey = |v: u8| Arc::new(fsb_engine::thumb::Thumb { w: 1, h: 1, grey: vec![v] });
        let meta = |kv: f64| ThumbMeta { frames: kv as usize, ..Default::default() };
        let mut tile = Tile { tex: None, tex_stage: Stage::Rough, grey: None, stage: Stage::Final, meta: None, err: None };
        assert!(tile.take(Stage::Final, grey(2), meta(300.0)));
        assert!(!tile.take(Stage::Rough, grey(1), meta(0.0)));
        assert_eq!((tile.grey.as_ref().unwrap().grey[0], tile.stage, tile.meta.as_ref().unwrap().frames), (2, Stage::Final, 300));
        // In order, each is taken.
        let mut tile = Tile { tex: None, tex_stage: Stage::Rough, grey: None, stage: Stage::Rough, meta: None, err: None };
        assert!(tile.take(Stage::Rough, grey(1), meta(0.0)));
        assert!(tile.take(Stage::Final, grey(2), meta(300.0)));
        assert_eq!(tile.meta.as_ref().unwrap().frames, 300);
    }

    #[test]
    fn a_hidden_file_at_either_end_stays_put_on_a_move_off_that_end() {
        // Four listed; one hidden sorts before them all (place 0): Left (to -1) stays.
        assert_eq!(move_target(-1, 4, true), None);
        assert_eq!(move_target(0, 4, true), Some(0));
        // After them all (place 4): Right (to 4) stays.
        assert_eq!(move_target(4, 4, true), None);
        // A listed file at an end stays on it.
        assert_eq!(move_target(-1, 4, false), Some(0));
        assert_eq!(move_target(9, 4, false), Some(3));
    }

    #[test]
    fn a_file_the_name_filter_hides_is_read_first_while_it_is_on_screen() {
        let entry = |key: u64| Arc::new(Entry { path: format!("f{key}.tif").into(), name: format!("f{key}.tif"), sub: String::new(), size: 1, mtime: 1, online: false, key });
        let listed: Vec<Arc<Entry>> = (1..=4).map(entry).collect();
        let listed: Vec<&Arc<Entry>> = listed.iter().collect();
        let picked = |l: Vec<loader::Req>| l.into_iter().map(|r| (r.0, r.1, r.3)).collect::<Vec<_>>();
        // Selected: it in its channel with every frame, then the next ones' first frames.
        assert_eq!(picked(reads_wanted(&listed, Some(1), None, 2, true)), [(2, 2, true), (3, 0, false), (4, 0, false), (1, 0, false)]);
        // Hidden by the filter between listed files 2 and 3 and on screen: it first, in channel 2.
        let hidden = entry(9);
        assert_eq!(picked(reads_wanted(&listed, None, Some((&hidden, 2)), 2, true)), [(9, 2, true), (3, 0, false), (2, 0, false), (4, 0, false)]);
        assert!(reads_wanted(&listed, None, None, 0, true).is_empty());
    }

    #[test]
    fn a_hidden_file_keeps_its_place_between_the_listed_ones() {
        // Files 0..6; the filter lists 0, 2, 5.
        let mtimes = [10, 50, 30, 30, 20, 40];
        let order = [0, 2, 5];
        // Folder order: file 3 hidden comes after 0 and 2, so Right goes to 5 (place 2).
        assert_eq!(place_in(&order, &mtimes, 3, browser::Sort::Name), 2);
        assert_eq!(place_in(&order, &mtimes, 1, browser::Sort::Name), 1);
        // Newest first the list is 5 (40), 2 (30), 0 (10). File 3 (30) ties with 2 and comes after
        // it, file 1 (50) is first, file 4 (20) comes before 0.
        let newest = [5, 2, 0];
        assert_eq!(place_in(&newest, &mtimes, 3, browser::Sort::Newest), 2);
        assert_eq!(place_in(&newest, &mtimes, 1, browser::Sort::Newest), 0);
        assert_eq!(place_in(&newest, &mtimes, 4, browser::Sort::Newest), 2);
        // By time, oldest first, the list is 0 (10), 2 (30), 5 (40). File 3 (30) ties with 2 and
        // comes after it, file 4 (20) between 0 and 2, file 1 (50) last.
        let by_time = [0, 2, 5];
        assert_eq!(place_in(&by_time, &mtimes, 3, browser::Sort::Time), 2);
        assert_eq!(place_in(&by_time, &mtimes, 4, browser::Sort::Time), 1);
        assert_eq!(place_in(&by_time, &mtimes, 1, browser::Sort::Time), 3);
    }

    #[test]
    fn the_browser_glides_to_the_selection_in_about_a_tenth_of_a_second() {
        // At 60 frames a second, from 1000 px away.
        let (mut y, mut frames) = (0.0f32, 0);
        loop {
            let (next, arrived) = glide_step(y, 1000.0, 1.0 / 60.0);
            y = next;
            frames += 1;
            if arrived {
                break;
            }
            assert!(frames < 60, "still gliding after a second");
        }
        assert_eq!(y, 1000.0);
        // Most of the way after 6 frames (a tenth of a second).
        let mut y = 0.0;
        for _ in 0..6 {
            y = glide_step(y, 1000.0, 1.0 / 60.0).0;
        }
        assert!(y > 900.0, "{y}");
        // It never overshoots.
        assert!(glide_step(990.0, 1000.0, 0.1).0 <= 1000.0);
    }

    #[test]
    fn the_cache_folder_follows_the_operating_system() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |n: &str| pairs.iter().find(|p| p.0 == n).map(|p| PathBuf::from(p.1));
        let all: &[(&str, &str)] = &[("LOCALAPPDATA", "/lad"), ("HOME", "/home/a"), ("XDG_CACHE_HOME", "/xdg")];
        assert_eq!(cache_base("windows", env(all)), Some(PathBuf::from("/lad")));
        assert_eq!(cache_base("macos", env(all)), Some(PathBuf::from("/home/a").join("Library/Caches")));
        assert_eq!(cache_base("linux", env(all)), Some(PathBuf::from("/xdg")));
        assert_eq!(cache_base("linux", env(&[("HOME", "/home/a"), ("XDG_CACHE_HOME", "relative")])), Some(PathBuf::from("/home/a").join(".cache")));
        assert_eq!(cache_base("linux", env(&[])), None);
    }

    #[test]
    fn following_the_newest_file_respects_the_sort_order() {
        assert_eq!(newest_pos(0, false), None);
        assert_eq!(newest_pos(0, true), None);
        assert_eq!(newest_pos(5, false), Some(4));
        assert_eq!(newest_pos(5, true), Some(0));
        // Set aside: a new file no longer takes the selection from the newest one.
        assert_eq!(after_change(true, 6, false, Some(1), Some(1)), AfterChange::Nothing);
        assert_eq!(after_change(true, 6, true, Some(1), Some(1)), AfterChange::Nothing);
            // A selected file that changed is read again.
        {
            assert_eq!(after_change(false, 6, false, Some(1), Some(2)), AfterChange::ReadAgain);
            assert_eq!(after_change(false, 6, false, Some(1), Some(1)), AfterChange::Nothing);
            // The selected file has gone, or nothing was selected.
            assert_eq!(after_change(false, 6, false, Some(1), None), AfterChange::Nothing);
            assert_eq!(after_change(false, 6, false, None, None), AfterChange::Nothing);
    
        }
    }

    #[test]
    fn the_same_file_keeps_its_channel_when_selected_again() {
        assert_eq!(channel_on_select(Some((7, 2)), Some(7)), 2);
        // Another file, or nothing on screen yet.
        assert_eq!(channel_on_select(Some((7, 2)), Some(8)), 0);
        assert_eq!(channel_on_select(None, Some(7)), 0);
        assert_eq!(channel_on_select(Some((7, 2)), None), 0);
    }

}
