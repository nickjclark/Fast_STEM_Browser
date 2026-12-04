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
mod axis;
mod browse;
mod canvas_window;
mod colours;
mod column;
mod commands;
mod components;
// The test and timing runs (the `dev` feature); in the program people download, the same hooks
// doing nothing.
#[cfg(feature = "dev")]
mod dev;
#[cfg(not(feature = "dev"))]
#[path = "dev/off.rs"]
mod dev;
mod filter_tools;
mod filters_file;
mod fourd;
mod graph;
mod history;
mod identity;
mod jobs;
mod layout;
mod n2v;
mod out;
mod picture;
mod plot;
mod prefs;
mod routing;
mod spectrum;
mod style;
mod tools;

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use fsb_engine::listing::Entry;
use fsb_engine::loader::{Loaded, Loader};
use fsb_engine::sched::Scheduler;
use fsb_engine::thumb::Cache;
use fsb_engine::{Colormap, fmt_len};
use eframe::egui::{self, Color32, Key, Pos2, Rect, RichText, Sense, Stroke, StrokeKind};
use eframe::egui_wgpu::{self, wgpu};
use routing::{Action, Arrow, ArrowsOn, clicked_area, route, step_selection};
use args::{Args, parse_args, strip_unc};
use style::Pal;

const THUMB: usize = 256;

// ---------------------------------------------------------------- app state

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
    loader: Loader,
    /// The picture: how it is viewed, the frame on screen, and what it shows.
    pic: picture::panel::Picture,

    /// The file browser: the folder open, its files, their small pictures and the selection.
    browser: browse::Browser,
    prefs: prefs::Prefs,
    /// Saving and exporting: Save, Batch, figures, videos and tables.
    out: out::Out,

    // selection and view
    channel: usize,
    shown: Option<Arc<Loaded>>,
    pending: Option<(u64, usize, Instant, bool)>,
    /// Frames drawn with the image of `pending` shown: its timing is dropped after a few.
    pending_frames: u32,
    last_switch: Option<Switch>,
    fft: picture::fft_pane::FftPane,
    /// Spots marked on the FFT, per image.
    marks: tools::marks::Spots,
    measure: tools::measure_ui::Measure,
    /// Pixel sizes set by hand, for this session.
    hand_scales: tools::measure_ui::HandScales,
    /// Undo and Redo, one history for each file.
    history: history::History,
    /// What the last Undo or Redo did, for the status line, and when.
    undone: Option<(String, Instant)>,
    /// Save filters… and Load filters….
    filters_io: filters_file::FiltersIo,
    /// A 4D-STEM file's patterns and detectors.
    fourd: fourd::FourDUi,
    spec: spectrum::SpecUi,
    /// The plot in the picture area: the part of the axis shown, and Log.
    plot: plot::PlotView,
    n2v: n2v::n2v_ui::N2vUi,
    /// The square the FFT can be taken from.
    region: tools::region::Region,

    // panels
    show_side: bool,
    /// A layout command's wish for the panels' widths, met by the next frame's layout.
    layout_sizes: Option<layout::Layout>,
    /// The right column's sections.
    col: column::Column,
    /// The Info section: what has been read from files, and the pins.
    info: browse::info::InfoState,
    /// The Keyboard shortcuts and Help › About windows.
    help: HelpWindows,
    /// Frame timing for the status line and the dev build's runs.
    timing: Timing,

    /// The dev build's test and timing runs (`dev/`); nothing in the program people download.
    dev: dev::Dev,
    /// The window's title as last set: the selected file's name, then the program's.
    title: String,
    /// Frames of a series stepped on while playing.
    frames_played: u64,
    layers: graph::LayerPanel,
    arrow: ArrowFocus,
}

/// The Keyboard shortcuts and About windows.
#[derive(Default)]
struct HelpWindows {
    show_keys: bool,
    /// Help › About, its licences, and the graphics adapter it reports.
    show_about: bool,
    show_notices: bool,
    about_icon: Option<egui::TextureHandle>,
    gpu_info: String,
}

/// How long frames take and when the window first appeared.
struct Timing {
    t_main: Instant,
    /// ms from start to the window and GPU being ready (before the app itself is set up).
    t_window_gpu_ms: f64,
    frames: u64,
    first_ui_ms: Option<f64>,
    first_frame_ms: Option<f64>,
    last_frame: Option<Instant>,
    frame_ms: VecDeque<f64>,
    ui_ms: VecDeque<f64>,
    /// ms spent this frame in: background results, menu+status, side bar, inspector+image, scheduling.
    parts: [f64; 5],
}

/// What the arrow keys act on, and where each such place is.
struct ArrowFocus {
    /// What the arrow keys act on: whatever was clicked last.
    on: ArrowsOn,
    /// Where each place the arrows can belong to is on screen this frame.
    areas: Vec<([f32; 4], ArrowsOn)>,
    /// An arrow key was held on a setting in the canvas window in its last frame.
    window_keys_held: bool,
}

/// The channel to show on selecting a file: the one on screen if this is the same file, as after
/// a refresh or a new sort, and otherwise the first.
fn channel_on_select(shown: Option<(u64, usize)>, key: Option<u64>) -> usize {
    match (shown, key) {
        (Some((k, channel)), Some(e)) if k == e => channel,
        _ => 0,
    }
}

impl App {
    fn new(ctx: egui::Context, args: Args, cache: Cache, thumbs_dir: PathBuf, uploaded: picture::view::Uploaded, gpu: picture::view::Gpu, t_main: Instant) -> Self {
        let threads = fsb_engine::lanes::threads(fsb_engine::lanes::Lane::Idle);
        let c1 = ctx.clone();
        let sched = Scheduler::new(threads, cache, Box::new(move || c1.request_repaint()));
        let prefs = prefs::Prefs::new(&ctx, sched.cache(), thumbs_dir, args.scripted(), args.cache.is_some());
        let c2 = ctx.clone();
        let loader = Loader::new(fsb_engine::lanes::cores().min(3), 4 << 30, Box::new(move || c2.request_repaint()));
        // Images read ahead go straight on to the GPU from the loading thread.
        let g = gpu.clone();
        loader.set_hook(Box::new(move |l| g.offer(l)));

        let pal = if args.light { style::LIGHT } else { style::DARK };
        style::apply(&ctx, &pal);
        let browser = browse::Browser::new(&ctx, &args, sched);
        let layer_panel = graph::LayerPanel::new(&ctx, &args);
        let ctx_for_fft = ctx.clone();
        let mut app = App {
            pal,
            ctx,
            loader,
            browser,
            prefs,
            out: Default::default(),
            channel: 0,
            shown: None,
            pending: None,
            pending_frames: 0,
            last_switch: None,
            fft: picture::fft_pane::FftPane::new(&ctx_for_fft, Some(fsb_engine::lanes::cores())),
            marks: tools::marks::Spots::new(),
            measure: Default::default(),
            hand_scales: Default::default(),
            history: Default::default(),
            undone: None,
            filters_io: Default::default(),
            fourd: Default::default(),
            spec: Default::default(),
            plot: Default::default(),
            n2v: Default::default(),
            region: tools::region::Region::default(),
            pic: picture::panel::Picture::new(uploaded, gpu, picture::display::Display::new(args.cmap.unwrap_or(Colormap::TORCH))),
            show_side: true,
            layout_sizes: None,
            col: Default::default(),
            info: Default::default(),
            help: Default::default(),
            timing: Timing { t_main, t_window_gpu_ms: 0.0, frames: 0, first_ui_ms: None, first_frame_ms: None, last_frame: None, frame_ms: VecDeque::new(), ui_ms: VecDeque::new(), parts: [0.0; 5] },
            dev: dev::Dev::new(&args.dev),
            title: String::new(),
            frames_played: 0,
            layers: layer_panel,
            arrow: ArrowFocus { on: ArrowsOn::Images, areas: Vec::new(), window_keys_held: false },
            args,
        };
        app.apply_saved();
        if app.args.graph {
            app.apply_layout(layout::Layout::Graph);
        }
        app.dev_start_layout();
        if let Some(p) = app.args.open.clone().or_else(|| app.args.paths.first().cloned()) {
            let ev = app.browser.load(p, None);
            app.browser_events(ev);
        } else if let Some(p) = app.saved_place() {
            let ev = app.browser.load_quietly(p);
            app.browser_events(ev);
        }
        app
    }

    /// Show `l` in place of the image shown. A large one left (a series of up to 2 GB, often no
    /// longer in the reader's memory, so this was its last copy) is freed on a thread of its own.
    fn replace_shown(&mut self, l: Arc<Loaded>) {
        let l = self.with_hand_scale(l);
        if let Some(old) = self.shown.replace(l).filter(|o| o.data.len() > 1 << 26) {
            drop_later(old);
        }
    }

    /// The pixel size set by hand on `own` (the image as read) changed: show the image with it.
    pub(crate) fn rescaled(&mut self, own: Arc<Loaded>) {
        self.replace_shown(own);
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
        self.browser.sel_entry()
    }

    /// What the browser asked of the rest of the window, done in the order it happened. Every
    /// call into the browser that returns events hands them here at once.
    fn browser_events(&mut self, events: browse::Events) {
        use browse::Event;
        for e in events.0 {
            match e {
                Event::OpenedFolder(dir) => self.note_opened(&dir),
                Event::FileClicked => self.layers.deselect(),
                Event::Selected { forward, same_file } => self.show_selected(forward, same_file),
                Event::ReadAgain => self.request_loads(true),
                Event::TileDragged { at } => {
                    if let Some(at) = self.canvas_point(at) {
                        self.layers.tile_over(&self.ctx, at);
                    }
                }
                Event::TileDropped { path, at, .. } => {
                    if let Some(at) = self.canvas_point(at) {
                        self.layers.tile_dropped(&self.ctx, path, at);
                    }
                }
                Event::AddToGraph { path } => self.layers.add_file(&self.ctx, path, None),
                Event::Cleared => {
                    self.shown = None;
                    self.pending = None;
                    self.pic.playing = false;
                    self.loader.want(Vec::new());
                }
            }
        }
    }

    /// Select the file at `pos` in the browser and start showing it.
    fn select(&mut self, pos: usize) {
        let ev = self.browser.select(pos);
        self.browser_events(ev);
    }

    /// The selection moved to a file: start showing it, in the channel on screen if it is the
    /// same file.
    fn show_selected(&mut self, forward: bool, same_file: bool) {
        self.pic.gpu.refused.store(false, Ordering::Relaxed);
        if !same_file {
            let key = self.sel_entry().map(|e| e.key);
            self.channel = channel_on_select(self.shown.as_ref().map(|s| (s.key, s.channel)), key);
        }
        self.request_loads(forward);
        // Time the switch (online-only files are never read, so there is nothing to time).
        self.pending = None;
        self.pending_frames = 0;
        if let Some(e) = self.sel_entry().filter(|e| !e.online) {
            let pre = self.loader.get(e.key, self.channel).is_some();
            self.pending = Some((e.key, self.channel, Instant::now(), pre));
        }
    }

    /// Go to a folder or file, as a new step in the history.
    pub(crate) fn go(&mut self, path: PathBuf) {
        let ev = self.browser.go(path);
        self.browser_events(ev);
    }

    /// List the same folder again.
    pub(crate) fn reload(&mut self) {
        let ev = self.browser.reload();
        self.browser_events(ev);
    }

    pub(crate) fn go_back(&mut self) {
        let ev = self.browser.go_back();
        self.browser_events(ev);
    }

    pub(crate) fn go_forward(&mut self) {
        let ev = self.browser.go_forward();
        self.browser_events(ev);
    }

    pub(crate) fn go_up(&mut self) {
        let ev = self.browser.go_up();
        self.browser_events(ev);
    }

    /// The browser's panel.
    pub(crate) fn side_bar(&mut self, ui: &mut egui::Ui) {
        let graphs = self.layers.graph_files();
        let ev = self.browser.side_bar(ui, self.pal, &mut self.dev, &graphs);
        self.browser_events(ev);
    }

    /// The main area when no image is selected.
    pub(crate) fn empty_view(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let ev = self.browser.empty_view(ui, rect, self.pal, &self.prefs.recent);
        self.browser_events(ev);
    }

    fn request_loads(&mut self, forward: bool) {
        self.loader.want(self.browser.reads_wanted(self.channel, forward));
    }

    /// Step a playing series on by the time since the last frame (or one frame per refresh).
    fn advance_play(&mut self, ctx: &egui::Context) {
        let Some(s) = self.shown.clone() else { return };
        let ms = self.timing.frame_ms.back().copied().unwrap_or(16.0);
        let layers = &self.layers;
        if self.pic.advance_play(ctx, &s, ms, &|f| layers.frame_ready(f)) {
            self.frames_played += 1;
        }
    }

    // ------------------------------------------------------------ per-frame work

    /// What has arrived from the background since the last frame. The order matters: thumbnails
    /// share one time allowance with their textures, and the image is shown before its switch
    /// is timed.
    fn poll_background(&mut self) {
        // Folder listings, each one's events done before the next is taken.
        while let Some(ev) = self.browser.take_listing(&mut self.args, &mut self.dev) {
            self.browser_events(ev);
        }
        let t0 = self.browser.take_thumbnails();
        self.browser.tile_textures(&self.ctx, t0);
        self.trim_gpu_copies();
        self.take_shown_image();
        self.time_switch();
    }

    /// GPU copies: keep the ones the loader still holds (read-ahead) and the one shown.
    fn trim_gpu_copies(&mut self) {
        if self.pic.gpu.cache.lock().unwrap().len() > 8 || self.pic.gpu.has_ready() {
            let mut keep: HashSet<(u64, usize)> = self.loader.held().into_iter().collect();
            if let Some(s) = &self.shown {
                keep.insert(picture::view::gpu_id(s));
            }
            keep.extend(self.layers.gpu_ids());
            keep.extend(self.pic.cmp.gpu_ids());
            keep.extend(self.fft.gpu_ids());
            self.pic.gpu.retain(&keep);
        }
    }

    /// Main image: show it as soon as the loader has it.
    fn take_shown_image(&mut self) {
        if let Some(e) = self.sel_entry().cloned() {
            let ch = self.channel;
            if self.shown.as_ref().is_none_or(|s| s.key != e.key || s.channel != ch) {
                if let Some(Err(_)) = self.loader.get(e.key, ch) {
                    self.pending = None; // unreadable: nothing will be drawn
                }
                if let Some(Ok(l)) = self.loader.get(e.key, ch) {
                    let same_size = self.shown.as_ref().is_some_and(|s| s.meta.w == l.meta.w && s.meta.h == l.meta.h);
                    if !same_size {
                        self.pic.im.fit = true;
                    }
                    self.replace_shown(l);
                    self.pic.frame = 0;
                    self.pic.playing = false;
                }
            } else if let Some(Ok(l)) = self.loader.get(e.key, ch) {
                // The rest of a series has arrived.
                if self.shown.as_ref().is_some_and(|s| l.nframes > s.nframes) {
                    self.replace_shown(l);
                }
            }
        }
    }

    /// Image switch timing: from the key press to the frame that drew the new image.
    fn time_switch(&mut self) {
        if let Some((k, ch, t0, pre)) = self.pending {
            let up = *self.pic.uploaded.lock().unwrap();
            if let Some((uk, uch, tu, ums)) = up {
                if uk == k && uch == ch && tu >= t0 {
                    let s = self.shown.as_ref().unwrap();
                    let sw = Switch { ms: (tu - t0).as_secs_f64() * 1e3, preloaded: pre, read_ms: s.read_ms, upload_ms: ums, w: s.meta.w, h: s.meta.h };
                    self.last_switch = Some(sw);
                    self.dev.switched(sw);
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

    /// The keys pressed in the window whose frame is running (`in_window`: the canvas window's).
    fn keys(&mut self, ctx: &egui::Context, in_window: bool) {
        let ev = self.browser.nav_keys(ctx);
        self.browser_events(ev);
        self.shortcut_keys(ctx);
        let esc = ctx.input(|i| i.key_pressed(Key::Escape));
        if ctx.text_edit_focused() {
            // The arrows belong to the text box.
            if esc {
                ctx.memory_mut(|m| m.stop_text_input());
            }
            self.pic.hold = None;
            return;
        }
        if let Some(id) = ctx.memory(|m| m.focused()) {
            // A control just used keeps no hold on the arrows: one key does one thing.
            let wanted = ctx.input(|i| [Key::ArrowLeft, Key::ArrowRight, Key::ArrowUp, Key::ArrowDown, Key::Escape].iter().any(|k| i.key_down(*k)));
            if !wanted {
                self.pic.hold = None;
                return;
            }
            ctx.memory_mut(|m| m.surrender_focus(id));
        }
        // Esc closes an open menu first, then drops a wire in hand, and otherwise backs out of the layers.
        if esc && !egui::Popup::is_any_open(ctx) && !self.layers.wire_in_hand() {
            if self.layers.group().is_empty() {
                self.layers.deselect();
                self.arrow.on = ArrowsOn::Images;
            } else {
                // Several selected together: back to the one clicked last.
                self.layers.clear_group();
            }
        }
        let n = self.browser.order.len();
        let cols = if self.browser.grid { self.browser.cols.max(1) } else { 1 };
        let on = self.arrows_now();
        // On a video, Up and Down step through its frames, while the arrows are on the images.
        let video = self.shown.clone().filter(|s| s.meta.frames > 1 && self.sel_entry().is_some_and(|e| e.key == s.key));
        match &video {
            Some(v) if on == ArrowsOn::Images => {
                let layers = &self.layers;
                self.pic.frame_keys(ctx, self.shown.as_deref(), v.nframes, &|f| layers.frame_ready(f))
            }
            _ => self.pic.hold = None,
        }
        // Left or Right held on a setting: previews while it repeats, the full result once let go.
        let nudges = |a| matches!(route(a, false, on, video.is_some()), Action::NudgeLess(_) | Action::NudgeMore(_));
        let held = ctx.input(|i| (i.key_down(Key::ArrowLeft) && nudges(Arrow::Left)) || (i.key_down(Key::ArrowRight) && nudges(Arrow::Right)));
        // Held in the canvas window: the main window's frame, which has no key, doesn't let go.
        self.layers.nudge_held(held || (!in_window && self.arrow.window_keys_held));
        if in_window {
            self.arrow.window_keys_held = held;
        }
        let (home, end, pd, pu) = ctx.input(|i| (i.key_pressed(Key::Home), i.key_pressed(Key::End), i.key_pressed(Key::PageDown), i.key_pressed(Key::PageUp)));
        let pressed = ctx.input(|i| {
            [(Key::ArrowLeft, Arrow::Left), (Key::ArrowRight, Arrow::Right), (Key::ArrowUp, Arrow::Up), (Key::ArrowDown, Arrow::Down)].into_iter().find(|(k, _)| i.key_pressed(*k)).map(|(_, a)| a)
        });
        let action = pressed.map_or(Action::None, |a| route(a, false, on, video.is_some()));
        match action {
            Action::PrevView | Action::NextView => self.show_view(self.pic.cmp.mode.step_among(action == Action::NextView, &self.layers.view_modes())),
            Action::NudgeLess(pi) | Action::NudgeMore(pi) => {
                // A slider's own layer, which may be open without being selected.
                let id = match on {
                    ArrowsOn::Slider(id, _) => Some(id),
                    _ => None,
                };
                self.nudge_setting(id, pi, matches!(action, Action::NudgeMore(_)));
            }
            Action::LayerAbove | Action::LayerBelow => {
                let order = self.layers.row_order();
                if let Some(id) = step_selection(&order, &self.layers.selection(), action == Action::LayerAbove) {
                    self.layers.set_selection(vec![id]);
                    // Left and Right then go to the newly selected layer, not to a slider left
                    // open in another row.
                    if matches!(self.arrow.on, ArrowsOn::Slider(..)) {
                        self.arrow.on = ArrowsOn::Layers;
                    }
                }
            }
            _ => {}
        }
        if n > 0 {
            // A file the filter hides sits between two listed ones: forward from the one before
            // its place, back from the one after.
            let (fwd, back) = match &self.browser.held {
                Some((_, at)) => (*at as isize - 1, *at as isize),
                None => (self.browser.sel.unwrap_or(0) as isize, self.browser.sel.unwrap_or(0) as isize),
            };
            let page = self.browser.visible.len().max(1) as isize;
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
            if let Some(t) = target.and_then(|t| move_target(t, n, self.browser.held.is_some())) {
                if Some(t) != self.browser.sel || self.browser.held.is_some() {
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
        // A channel picked shows that channel's own end, whatever else was looked at.
        if let Some(e) = self.sel_entry() {
            self.layers.picked_channel(e.key);
        }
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

/// The listed file a key moves to from place `target`, of `n` listed: past either end, the last
/// one that way, or for a file the name filter hides (`held`) nowhere, as it is already the last
/// one that way (Left on one that sorts before every listed file went to the first listed one).
fn move_target(target: isize, n: usize, held: bool) -> Option<usize> {
    if held && !(0..n as isize).contains(&target) {
        return None;
    }
    Some(target.clamp(0, n as isize - 1) as usize)
}

// ---------------------------------------------------------------- drawing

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
                self.item(ui, C::TickAllShown);
                self.item(ui, C::UntickAll);
            });
            ui.menu_button("View", |ui| {
                self.item(ui, C::LayoutBrowse);
                self.item(ui, C::LayoutGraph);
                if cfg!(target_os = "windows") {
                    self.item(ui, C::LayoutGraphWindow);
                }
            });
            let filters = ui.menu_button("Filters", |ui| {
                self.filter_list(ui);
                ui.separator();
                self.item(ui, C::KeepLayers);
                ui.separator();
                self.item(ui, C::SaveFilters);
                self.item(ui, C::LoadFilters);
                if self.prefs.remember {
                    ui.menu_button("Recent filters", |ui| {
                        let files: Vec<_> = self.prefs.recent_filters.iter().filter(|p| p.is_file()).cloned().collect();
                        if files.is_empty() {
                            ui.add_enabled(false, egui::Button::new("No recent filters"));
                        }
                        for f in files {
                            let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                            if ui.add_enabled(self.can_load_filters(), egui::Button::new(name)).on_hover_text(f.to_string_lossy()).clicked() {
                                self.filters_io.asked = Some(f);
                                ui.close();
                            }
                        }
                    });
                }
            });
            self.layers.note_rect("filters_menu", filters.response.rect);
            ui.menu_button("Help", |ui| {
                self.item(ui, C::KeyboardShortcuts);
                self.item(ui, C::CopyDiagnostics);
                self.item(ui, C::About);
            });
            // Undo and Redo, at the right end of the bar.
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                self.history_button(ui, C::Redo);
                self.history_button(ui, C::Undo);
            });
        });
    }

    /// An Undo or Redo button: a curved arrow, drawn (no font has one everywhere), greyed out
    /// when there is nothing to undo or redo.
    fn history_button(&mut self, ui: &mut egui::Ui, c: commands::Command) {
        let p = self.pal;
        let enabled = self.can(c);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(32.0, 22.0), if enabled { egui::Sense::click() } else { egui::Sense::hover() });
        if enabled && resp.hovered() {
            ui.painter().rect_filled(rect, 3.0, p.hover);
        }
        let colour = if !enabled { p.text3 } else if resp.hovered() { p.text } else { p.text2 };
        let points = curved_arrow(rect.center(), 7.5, c == commands::Command::Undo);
        let stroke = egui::Stroke::new(2.0, colour);
        ui.painter().add(egui::Shape::line(points.0, stroke));
        ui.painter().add(egui::Shape::line(points.1.to_vec(), stroke));
        let label = if c == commands::Command::Undo { "Undo" } else { "Redo" };
        if resp.on_hover_text(label).clicked() {
            self.run(c, ui.ctx());
        }
    }
}

/// A curved arrow round `centre`: an arc over the top, its head at the left end for Undo
/// (`back`), at the right for Redo. The arc's points, and the head's three points.
fn curved_arrow(centre: egui::Pos2, r: f32, back: bool) -> (Vec<egui::Pos2>, [egui::Pos2; 3]) {
    let side = if back { -1.0 } else { 1.0 };
    // From the far side's lower edge, over the top, ending a little below the middle on this side.
    let at = |deg: f32| {
        let t = deg.to_radians();
        egui::Pos2::new(centre.x - side * r * t.cos(), centre.y + 1.5 - r * t.sin())
    };
    let arc: Vec<egui::Pos2> = (0..=16).map(|i| at(-30.0 + 225.0 * i as f32 / 16.0)).collect();
    let tip = arc[arc.len() - 1];
    let dir = (tip - arc[arc.len() - 2]).normalized();
    let back_dir = -dir;
    let turn = |v: egui::Vec2, deg: f32| {
        let (s, c) = deg.to_radians().sin_cos();
        egui::Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
    };
    let head = [tip + turn(back_dir, 40.0) * 5.0, tip, tip + turn(back_dir, -40.0) * 5.0];
    (arc, head)
}

impl App {
    /// What the arrow keys act on now.
    pub(crate) fn arrows_now(&self) -> ArrowsOn {
        let on = self.arrow.on.now(self.layers.selected_one(), self.layers.has_selection(), |id| self.layers.row_open(id));
        // With no canvas on screen the arrows can't be on it.
        match on {
            ArrowsOn::Canvas if !self.layers.graph_on_screen() => ArrowsOn::Images,
            on => on,
        }
    }

    /// Record where a place the arrows can belong to is drawn this frame.
    pub(crate) fn arrow_area(&mut self, r: egui::Rect, on: ArrowsOn) {
        self.arrow.areas.push(([r.left(), r.top(), r.right(), r.bottom()], on));
    }

    /// A press on a panel gives the arrows to the place under it. Presses in menus, popups and
    /// windows don't, so adding a layer from a menu leaves them where they were.
    fn arrow_click(&mut self, ctx: &egui::Context) {
        let Some(q) = ctx.input(|i| if i.pointer.primary_pressed() { i.pointer.interact_pos() } else { None }) else { return };
        if !ctx.layer_id_at(q).is_some_and(|l| l.order == egui::Order::Background) {
            return;
        }
        if let Some(on) = clicked_area(&self.arrow.areas, q.x, q.y) {
            self.arrow.on = on;
        }
    }

    /// Called by the layout once the menu, status line and browser are drawn, before anything that
    /// draws an image. The status line therefore shows what was under the pointer last frame.
    pub(crate) fn start_drawing_images(&mut self) {
        self.pic.slots.begin_frame();
        self.pic.hover = None;
        self.pic.hover_rgb = None;
        self.fft.hover = None;
        self.pic.primary_drawn = false;
        self.pic.drawn.clear();
        self.layers.begin_controls();
    }
}

impl eframe::App for App {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw: &mut egui::RawInput) {
        // The scripted runs and the colour picker's keys belong to the main window only.
        if raw.viewport_id == egui::ViewportId::ROOT {
            self.dev_input(raw);
            self.pic.picker.take_keys(raw);
        }
    }

    fn on_exit(&mut self) {
        self.out.save.stop_for_exit();
        self.prefs_exit();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let t_ui = Instant::now();
        let ctx = ui.ctx().clone();
        if self.timing.first_ui_ms.is_none() {
            self.timing.first_ui_ms = Some(self.timing.t_main.elapsed().as_secs_f64() * 1e3);
        } else if self.timing.first_frame_ms.is_none() {
            // The second call starts after the first frame was handed to the GPU.
            self.timing.first_frame_ms = Some(self.timing.t_main.elapsed().as_secs_f64() * 1e3);
        }
        if let Some(l) = self.timing.last_frame {
            self.timing.frame_ms.push_back((t_ui - l).as_secs_f64() * 1e3);
            if self.timing.frame_ms.len() > 120 {
                self.timing.frame_ms.pop_front();
            }
        }
        self.timing.last_frame = Some(t_ui);
        self.timing.frames += 1;

        self.dev_frame_start(&ctx);
        self.advance_play(&ctx);
        let mut parts = [0f64; 5];
        let mut lap = Instant::now();
        let mut tick = |i: usize| {
            parts[i] = lap.elapsed().as_secs_f64() * 1e3;
            lap = Instant::now();
        };
        self.poll_background();
        tick(0);
        self.keys(&ctx, false);
        let ev = self.browser.nav_step(&ctx);
        self.browser_events(ev);
        self.fourd_step(&ctx);
        self.spectrum_step(&ctx);
        self.layers_step(&ctx);
        self.fft_step(&ctx);
        self.marks_step();
        self.history_step(&ctx);
        self.filters_file_step();

        self.layout(ui, &mut tick);
        self.arrow_click(&ctx);
        self.keys_window(&ctx);
        self.about_window(&ctx);
        self.batch_window(&ctx);
        self.n2v_each_window(&ctx);
        self.figure_window(&ctx);
        self.video_out_window(&ctx);
        self.settings_window(&ctx);
        self.canvas_window(&ctx);
        self.layer_tools_step(&ctx);
        self.prefs_step();
        tick(3);
        self.browser.update_wanted();
        tick(4);
        self.title_step(&ctx);
        self.marks_menu(&ctx);
        self.measure.took_right = false;
        self.save_step(&ctx);
        self.csv_step();
        self.dev_frame_end(&ctx);
        self.timing.parts = parts;

        self.timing.ui_ms.push_back(t_ui.elapsed().as_secs_f64() * 1e3);
        if self.timing.ui_ms.len() > 120 {
            self.timing.ui_ms.pop_front();
        }
        // Keep drawing while read-ahead images are still being copied to the GPU; with no main
        // image drawn, the copies are moved along here.
        let busy = self.pic.gpu.busy.load(Ordering::Relaxed);
        if busy && !self.pic.primary_drawn {
            picture::pane::pump(&ctx);
        }
        // Waiting for an image to be read needs no redraws: the reader wakes the window.
        let shown_pending = self.pending.is_some_and(|(k, ch, ..)| self.shown.as_ref().is_some_and(|s| s.key == k && s.channel == ch));
        if self.layers.slow_running() {
            ctx.request_repaint_after(Duration::from_millis(200));
        }
        if shown_pending || busy || self.layers.needs_repaint() {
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
    fsb_engine::lanes::init(args.threads);
    if args.verbose {
        if let Some(said) = fsb_engine::lanes::using() {
            eprintln!("{said}");
        }
    }
    about::crash_message(!args.scripted());
    fsb_save::set_software(about::version_line());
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
    dev::window_options(&args.dev, &mut opts);
    eframe::run_native(
        identity::NAME,
        opts,
        Box::new(move |cc| {
            let t_wg = t_main.elapsed().as_secs_f64() * 1e3;
            let rs = cc.wgpu_render_state.as_ref().expect("wgpu renderer");
            let up: picture::view::Uploaded = Arc::new(Mutex::new(None));
            let gpu = picture::view::init(rs, up.clone());
            style::fonts(&cc.egui_ctx);
            let mut app = App::new(cc.egui_ctx.clone(), args, cache, thumbs_dir, up, gpu, t_main);
            app.timing.t_window_gpu_ms = t_wg;
            let info = rs.adapter.get_info();
            app.help.gpu_info = format!("{} ({:?}, driver {} {})", info.name, info.backend, info.driver, info.driver_info);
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
    fn the_same_file_keeps_its_channel_when_selected_again() {
        assert_eq!(channel_on_select(Some((7, 2)), Some(7)), 2);
        // Another file, or nothing on screen yet.
        assert_eq!(channel_on_select(Some((7, 2)), Some(8)), 0);
        assert_eq!(channel_on_select(None, Some(7)), 0);
        assert_eq!(channel_on_select(Some((7, 2)), None), 0);
    }

}
