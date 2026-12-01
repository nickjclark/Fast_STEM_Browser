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
mod filters;
mod fourd;
mod history;
mod identity;
mod jobs;
mod layout;
mod n2v;
mod out;
mod picture;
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
use browse::nav::ListRes;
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
    uploaded: picture::view::Uploaded,
    gpu: picture::view::Gpu,

    /// The file browser: the folder open, its files, their small pictures and the selection.
    browser: browse::Browser,
    prefs: prefs::Prefs,
    batch: out::batch::Batch,
    figure: out::figure::Figure,
    video_out: out::video_out::VideoOut,

    // selection and view
    channel: usize,
    shown: Option<Arc<Loaded>>,
    pending: Option<(u64, usize, Instant, bool)>,
    /// Frames drawn with the image of `pending` shown: its timing is dropped after a few.
    pending_frames: u32,
    last_switch: Option<Switch>,
    /// Pan and zoom of the main image, and of the image when it is in the small pane.
    im: picture::pane::PanZoom,
    im_small: picture::pane::PanZoom,
    /// The FFT is in the main area and the image in the small pane.
    swapped: bool,
    /// Where the divider between the FFT and the image sits (Bragg), as a share of the width.
    beside_split: f32,
    /// The picture that also moves read-ahead along has been drawn this frame.
    primary_drawn: bool,
    fft: picture::fft_pane::FftPane,
    /// A frame past what the graphics card holds, drawn on its own from where it lies in its series.
    past_frame: Option<((u64, usize, usize), fsb_engine::layers::PlaneData)>,
    /// Spots marked on the FFT, per image.
    marks: tools::marks::Marks,
    measure: tools::measure_ui::Measure,
    /// Pixel sizes set by hand, for this session.
    hand_scales: tools::measure_ui::HandScales,
    /// Undo and Redo, per image.
    history: history::History,
    /// A table being saved as CSV.
    csv_jobs: Vec<out::csv_out::CsvJob>,
    /// A 4D-STEM file's patterns and detectors.
    fourd: fourd::FourDUi,
    spec: spectrum::SpecUi,
    n2v: n2v::n2v_ui::N2vUi,
    /// The square the FFT can be taken from.
    region: tools::region::Region,
    /// Colour map, limits and gamma of images and of FFTs, and which is being edited.
    disp: picture::display::Display,
    picker: picture::cmap_picker::Picker,
    hover: Option<(usize, usize, f32)>,

    // panels
    show_side: bool,
    /// Image details and speed figures, under the layers.
    /// The right column's sections.
    col: column::Column,
    /// Which GPU drawing place each image pane has.
    slots: picture::pane::PaneSlots,
    /// The Info section: what has been read from files, and the pins.
    info: browse::info::InfoState,
    show_keys: bool,
    /// Help › About, its licences, and the graphics adapter it reports.
    show_about: bool,
    show_notices: bool,
    about_icon: Option<egui::TextureHandle>,
    gpu_info: String,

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

    /// The dev build's test and timing runs (`dev/`); nothing in the program people download.
    dev: dev::Dev,
    /// The window's title as last set: the selected file's name, then the program's.
    title: String,
    /// Series: frame shown, playing, frames per second (0 = one per screen refresh), clock.
    frame: usize,
    playing: bool,
    fps: f32,
    play_clock: f64,
    frames_played: u64,
    /// ms spent this frame in: background results, menu+status, side bar, inspector+image, scheduling.
    parts: [f64; 5],
    layers: filters::LayerPanel,
    /// An Up or Down key being held on a video.
    hold: Option<FrameHold>,
    /// What the arrow keys act on: whatever was clicked last.
    arrows: ArrowsOn,
    /// Where each place the arrows can belong to is on screen this frame.
    arrow_areas: Vec<([f32; 4], ArrowsOn)>,
    save: out::save_ui::SavePanel,
    /// What each pane drew this frame, and where, for pictures of the panes.
    drawn: Vec<(picture::compare::Part, egui::Rect, bool)>,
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
    fn new(ctx: egui::Context, args: Args, cache: Cache, thumbs_dir: PathBuf, uploaded: picture::view::Uploaded, gpu: picture::view::Gpu, t_main: Instant) -> Self {
        let threads = args.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(2));
        let c1 = ctx.clone();
        let sched = Scheduler::new(threads, cache, Box::new(move || c1.request_repaint()));
        let prefs = prefs::Prefs::new(&ctx, sched.cache(), thumbs_dir, args.scripted(), args.cache.is_some());
        let c2 = ctx.clone();
        let loader = Loader::new(args.threads.map_or(3, |n| n.min(3)), 4 << 30, Box::new(move || c2.request_repaint()));
        // Images read ahead go straight on to the GPU from the loading thread.
        let g = gpu.clone();
        loader.set_hook(Box::new(move |l| g.offer(l)));

        let pal = if args.light { style::LIGHT } else { style::DARK };
        style::apply(&ctx, &pal);
        let browser = browse::Browser::new(&ctx, &args, sched);
        let layer_panel = filters::LayerPanel::new(&ctx, &args);
        let ctx_for_fft = ctx.clone();
        let mut app = App {
            pal,
            ctx,
            loader,
            uploaded,
            gpu,
            browser,
            prefs,
            batch: Default::default(),
            figure: Default::default(),
            video_out: Default::default(),
            channel: 0,
            shown: None,
            pending: None,
            pending_frames: 0,
            last_switch: None,
            im: picture::pane::PanZoom::default(),
            im_small: picture::pane::PanZoom::default(),
            swapped: false,
            beside_split: 0.5,
            primary_drawn: false,
            fft: picture::fft_pane::FftPane::new(&ctx_for_fft, args.threads),
            past_frame: None,
            marks: tools::marks::Marks::new(),
            measure: Default::default(),
            hand_scales: Default::default(),
            history: Default::default(),
            csv_jobs: Vec::new(),
            fourd: Default::default(),
            spec: Default::default(),
            n2v: Default::default(),
            region: tools::region::Region::default(),
            disp: picture::display::Display::new(args.cmap.unwrap_or(Colormap::TORCH)),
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
            t_main,
            t_window_gpu_ms: 0.0,
            frames: 0,
            first_ui_ms: None,
            first_frame_ms: None,
            last_frame: None,
            frame_ms: VecDeque::new(),
            ui_ms: VecDeque::new(),
            dev: dev::Dev::new(&args.dev),
            title: String::new(),
            frame: 0,
            playing: false,
            fps: 30.0,
            play_clock: 0.0,
            frames_played: 0,
            parts: [0.0; 5],
            layers: layer_panel,
            hold: None,
            arrows: ArrowsOn::Images,
            arrow_areas: Vec::new(),
            save: Default::default(),
            drawn: Vec::new(),
            args,
        };
        app.apply_saved();
        if let Some(p) = app.args.open.clone().or_else(|| app.args.paths.first().cloned()) {
            app.load(p, None);
        } else if let Some(p) = app.saved_place() {
            app.load(p, None);
            app.browser.quiet_open = true;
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
        self.browser.sel_entry()
    }

    fn entry_at(&self, pos: usize) -> Option<&Arc<Entry>> {
        self.browser.entry_at(pos)
    }

    /// Select the file at `pos` in the browser and start showing it.
    fn select(&mut self, pos: usize) {
        if self.browser.order.is_empty() {
            return;
        }
        let pos = pos.min(self.browser.order.len() - 1);
        let forward = self.browser.sel.is_none_or(|s| pos >= s);
        let same_file = self.browser.sel == Some(pos);
        self.gpu.refused.store(false, Ordering::Relaxed);
        self.browser.sel = Some(pos);
        self.browser.held = None;
        self.browser.sel_dir = None;
        if !same_file {
            let key = self.entry_at(pos).map(|e| e.key);
            self.channel = channel_on_select(self.shown.as_ref().map(|s| (s.key, s.channel)), key);
        }
        self.browser.scroll_to_sel();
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
        self.loader.want(self.browser.reads_wanted(self.channel, forward));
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
        self.shown.as_ref().is_none_or(|s| self.gpu.drawn_frame(picture::view::gpu_id(s), f) == f)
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

    // ------------------------------------------------------------ per-frame work

    /// What has arrived from the background since the last frame. The order matters: thumbnails
    /// share one time allowance with their textures, and the image is shown before its switch
    /// is timed.
    fn poll_background(&mut self) {
        self.take_listings();
        let t0 = self.browser.take_thumbnails();
        self.browser.tile_textures(&self.ctx, t0);
        self.trim_gpu_copies();
        self.take_shown_image();
        self.time_switch();
    }

    /// Folder listings that have arrived: the folder asked for, a change in it, or whether it can
    /// be reached. Answers to an older request are dropped.
    fn take_listings(&mut self) {
        while let Ok(r) = self.browser.list_rx.try_recv() {
            match r {
                ListRes::Opened { generation, dir, listing, ms, file } => {
                    if generation == self.browser.open_gen {
                        self.on_opened(dir, listing, ms, file);
                    }
                }
                ListRes::Failed { generation, path, message } => {
                    if generation == self.browser.open_gen {
                        self.on_failed(path, message);
                    }
                }
                ListRes::Unreachable { generation, message } => {
                    if generation == self.browser.open_gen {
                        self.browser.list_warning = Some(format!("{message}: folder unreachable, retrying"));
                    }
                }
                ListRes::Reachable { generation } => {
                    if generation == self.browser.open_gen {
                        self.browser.list_warning = None;
                    }
                }
                ListRes::Changed { generation, listing: l } => {
                    if generation == self.browser.open_gen {
                        let was_newest = self.browser.sel.is_some() && self.browser.sel == newest_pos(self.browser.order.len(), self.browser.sort == browse::browser::Sort::Newest);
                        let key = self.sel_entry().map(|e| e.key);
                        self.browser.set_files(l, true);
                        let key_now = self.sel_entry().map(|e| e.key);
                        match after_change(was_newest, self.browser.order.len(), self.browser.sort == browse::browser::Sort::Newest, key, key_now) {
                            AfterChange::Follow(pos) => self.select(pos),
                            AfterChange::ReadAgain => self.request_loads(true),
                            AfterChange::Nothing => {}
                        }
                    }
                }
            }
        }
    }

    /// GPU copies: keep the ones the loader still holds (read-ahead) and the one shown.
    fn trim_gpu_copies(&mut self) {
        if self.gpu.cache.lock().unwrap().len() > 8 || self.gpu.has_ready() {
            let mut keep: HashSet<(u64, usize)> = self.loader.held().into_iter().collect();
            if let Some(s) = &self.shown {
                keep.insert(picture::view::gpu_id(s));
            }
            keep.extend(self.layers.gpu_ids());
            keep.extend(self.fft.gpu_ids());
            self.gpu.retain(&keep);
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
    }

    /// Image switch timing: from the key press to the frame that drew the new image.
    fn time_switch(&mut self) {
        if let Some((k, ch, t0, pre)) = self.pending {
            let up = *self.uploaded.lock().unwrap();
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
        let n = self.browser.order.len();
        let cols = if self.browser.grid { self.browser.cols.max(1) } else { 1 };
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
        self.dev_input(raw);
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
        self.browser.update_wanted();
        tick(4);
        self.title_step(&ctx);
        self.measure.took_right = false;
        self.save_step(&ctx);
        self.csv_step();
        self.dev_frame_end(&ctx);
        self.parts = parts;

        self.ui_ms.push_back(t_ui.elapsed().as_secs_f64() * 1e3);
        if self.ui_ms.len() > 120 {
            self.ui_ms.pop_front();
        }
        // Keep drawing while read-ahead images are still being copied to the GPU; with no main
        // image drawn, the copies are moved along here.
        let busy = self.gpu.busy.load(Ordering::Relaxed);
        if busy && !self.primary_drawn {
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
    use fsb_engine::loader;
    use fsb_engine::thumb::ThumbMeta;

    #[test]
    fn a_4d_file_s_image_is_made_again_from_the_one_on_screen_when_its_scale_changes() {
        let meta = ThumbMeta { w: 2, h: 2, frames: 1, ..Default::default() };
        let shown = loader::loaded_from(1, 0, "a.mib".into(), meta, vec![1.0, 2.0, 3.0, 4.0], 1, 7);
        assert_eq!(remade_from(true, Some(&shown)), Some(vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(remade_from(false, Some(&shown)), None);
        assert_eq!(remade_from(true, None), None);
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
