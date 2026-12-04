//! File > Save, Export and Copy: a small options window, the system's save dialog, then the work
//! on a background thread with progress and Cancel. The saving itself is in
//! `fsb_engine::export`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use fsb_engine::export::{self, Capture, Format, Outcome, Request, Status, TiffType, What};
use fsb_engine::filters::ImageInfo;
use fsb_engine::task::{Poll, Task};
use eframe::egui::{self, RichText};
use fsb_save::IfExists;

use crate::out::pane_export::{self, Panel, Wanted};
use crate::App;

// `--save-to` (dev build).
#[cfg(feature = "dev")]
pub(crate) mod scripts;

/// What the options window is about to do.
struct Dialog {
    /// What Save was chosen for. The dialogs and the save itself use only this.
    capture: Capture,
    kind: Kind,
    what: What,
    all_channels: bool,
    tiff: TiffType,
    scale_bar: bool,
    /// A Bragg filter's outputs, one file each (`export::Capture::each_output`).
    each_output: bool,
}

/// The formats an image is saved in, here and by Batch.
#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Hspy,
    Tiff,
    Png,
}

impl Kind {
    pub(crate) const ALL: [Kind; 3] = [Kind::Hspy, Kind::Tiff, Kind::Png];

    /// As Batch's list shows it.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Kind::Hspy => "HyperSpy (.hspy)",
            Kind::Tiff => "TIFF",
            Kind::Png => "PNG",
        }
    }
    fn title(self) -> &'static str {
        match self {
            Kind::Hspy => "Save",
            Kind::Tiff => "Export TIFF",
            Kind::Png => "Export PNG",
        }
    }
    pub(crate) fn ext(self) -> &'static str {
        match self {
            Kind::Hspy => "hspy",
            Kind::Tiff => "tif",
            Kind::Png => "png",
        }
    }
    fn filter(self) -> &'static str {
        match self {
            Kind::Hspy => "HyperSpy",
            Kind::Tiff => "TIFF image",
            Kind::Png => "PNG image",
        }
    }
    /// The save's format, a TIFF in type `tiff`.
    pub(crate) fn format(self, tiff: TiffType) -> Format {
        match self {
            Kind::Hspy => Format::Hspy,
            Kind::Tiff => Format::Tiff { ty: tiff },
            Kind::Png => Format::Png,
        }
    }
}

/// Save work under way.
struct Saving {
    label: String,
    /// Files it writes, one after another.
    files: usize,
    /// What to say when it has put a picture on the clipboard.
    copied: &'static str,
    status: Status,
    /// The work; Cancel stops it.
    work: Task<Result<Outcome, String>>,
    /// Files written so far: they stay when a later one fails or is cancelled.
    saved: Arc<AtomicUsize>,
}

/// What a save of `files` files that stopped with `e` says, with how many were written first
/// (only "Cancelled" was said, though those files were left).
fn stopped_text(label: &str, e: &str, saved: usize, files: usize) -> String {
    let first = if e == "Cancelled" { "Cancelled".to_string() } else { format!("{label} failed: {e}") };
    if saved > 0 && files > 1 { format!("{first} ({saved} of {files} saved)") } else { first }
}

/// What the system's save dialog is open for.
enum Picking {
    Save(Dialog),
    /// A picture of the FFT pane.
    Panels(Vec<Panel>),
    /// The colour picture on screen, as a PNG or an RGB TIFF.
    Colour(Arc<fsb_engine::graph::Rgba>, Kind),
}

#[derive(Default)]
pub struct SavePanel {
    dialog: Option<Dialog>,
    picking: Option<(Task<Option<PathBuf>>, Picking)>,
    task: Option<Saving>,
    /// Chosen in a right-click menu, to carry out once the frame has been drawn.
    wanted: Option<Wanted>,
    pub(crate) message: Option<(String, bool, Instant)>,
    quit_after: bool,
    /// The window was closed during a save: asking what to do.
    asking_close: bool,
    /// Told to stop the save and close: closes as soon as the save has ended.
    close_after: bool,
    /// Save was chosen while the picture beside a scan was not yet the finished result: the
    /// dialog opens when it is.
    waiting: Option<Kind>,
}

/// What to do when the window is closed.
#[derive(Clone, Copy, Debug, PartialEq)]
enum OnClose {
    Close,
    Ask,
    StopThenClose,
}

/// A second close while a save is already stopping is let through, so that a save that is slow
/// to stop can't keep the window open. A scripted run has nobody to ask.
fn on_close(saving: bool, stopping: bool, scripted: bool) -> OnClose {
    match (saving, stopping, scripted) {
        (false, ..) | (true, true, _) => OnClose::Close,
        (true, false, true) => OnClose::StopThenClose,
        (true, false, false) => OnClose::Ask,
    }
}

impl SavePanel {
    pub fn busy(&self) -> bool {
        self.task.is_some() || self.picking.is_some()
    }

    /// Carry this out at the end of the frame, when every pane has been drawn.
    pub fn ask(&mut self, w: Wanted) {
        self.wanted = Some(w);
    }

    /// Show a short message where a save reports how it went.
    pub fn say(&mut self, text: String) {
        self.message = Some((text, false, Instant::now()));
    }

    /// The app is ending: stop a running save and give it a moment to remove its temporary file.
    pub fn stop_for_exit(&mut self) {
        if let Some(t) = &mut self.task {
            t.work.stop();
            let _ = t.work.wait(Duration::from_secs(5));
        }
    }
}

/// On Linux a copied image stays available only while the clipboard object that set it exists.
const KEEP_CLIPBOARD: bool = cfg!(target_os = "linux");

type ClipboardJob = (usize, usize, Vec<u8>, Sender<Result<(), String>>);

/// Sets the clipboard on one long-lived thread, which can keep the object when it has to.
fn clipboard_thread(jobs: Receiver<ClipboardJob>) {
    let mut kept: Option<arboard::Clipboard> = None;
    while let Ok((width, height, rgba, reply)) = jobs.recv() {
        let data = arboard::ImageData { width, height, bytes: std::borrow::Cow::Owned(rgba) };
        let set = match kept.take().map_or_else(arboard::Clipboard::new, Ok) {
            Ok(mut c) => {
                let r = c.set_image(data);
                if KEEP_CLIPBOARD {
                    kept = Some(c);
                }
                r
            }
            Err(e) => Err(e),
        };
        let _ = reply.send(set.map_err(|e| format!("Could not use the clipboard: {e}")));
    }
}

pub(crate) fn set_clipboard(width: usize, height: usize, rgba: Vec<u8>) -> Result<(), String> {
    static WORKER: OnceLock<Option<Sender<ClipboardJob>>> = OnceLock::new();
    let unavailable = || "Could not use the clipboard".to_string();
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = channel();
        std::thread::Builder::new().name("clipboard".into()).spawn(move || clipboard_thread(rx)).ok().map(|_| tx)
    });
    let (reply, answer) = channel();
    worker.as_ref().ok_or_else(unavailable)?.send((width, height, rgba, reply)).map_err(|_| unavailable())?;
    answer.recv().map_err(|_| unavailable())?
}

/// What to say when Save or Copy can't start yet.
fn not_ready_note(still_reading: bool) -> Option<&'static str> {
    still_reading.then_some("Still reading")
}

/// The dialog has already asked about replacing the file it returned. If the extension has to be
/// added, the name is a new one that nobody was asked about.
fn confirmed_path(mut path: PathBuf, kind: Kind) -> (PathBuf, IfExists) {
    let ext_ok = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(kind.ext()) || (kind == Kind::Tiff && e.eq_ignore_ascii_case("tiff")));
    if ext_ok {
        return (path, IfExists::Replace);
    }
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}", kind.ext()));
    path.set_file_name(name);
    (path, IfExists::Refuse)
}

/// Whether `a` and `b` name the same file: as written, or once the folders are worked out (on
/// Windows, letters of either case name the same file).
pub(crate) fn same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    let full = |p: &std::path::Path| std::fs::canonicalize(p).ok().or_else(|| std::path::absolute(p).ok());
    let (fa, fb) = (full(a), full(b));
    let eq = |x: &std::path::Path, y: &std::path::Path| if cfg!(windows) { x.to_string_lossy().to_lowercase() == y.to_string_lossy().to_lowercase() } else { x == y };
    eq(a, b) || fa.zip(fb).is_some_and(|(x, y)| eq(&x, &y))
}

/// The name offered for a save beside `source`: never the source's own, which a click on the
/// system's "Replace?" would overwrite with the viewer's copy.
fn offered_name(source: &std::path::Path, stem: &str, tail: &str, ext: &str) -> String {
    let name = format!("{stem}{tail}.{ext}");
    let own = source.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(&name));
    if own { format!("{stem}{tail}_copy.{ext}") } else { name }
}

fn human(b: u64) -> String {
    if b >= 1 << 30 {
        format!("{:.2} GB", b as f64 / (1u64 << 30) as f64)
    } else {
        format!("{:.1} MB", b as f64 / (1u64 << 20) as f64)
    }
}

impl App {
    /// Open the options window.
    pub(crate) fn open_save(&mut self, kind: Kind) {
        if self.save.busy() {
            return;
        }
        if self.layers.colour_picture() {
            return self.open_save_colour(kind);
        }
        if self.scan_result_pending() {
            self.save.waiting = Some(kind);
            self.save.message = Some(("Still reading".to_string(), false, Instant::now()));
            return;
        }
        let Some(capture) = self.capture() else {
            self.say_if_still_reading();
            return;
        };
        let what = if capture.filters_on() > 0 { What::Processed } else { What::Original };
        self.save.dialog = Some(Dialog { capture, kind, what, all_channels: false, tiff: TiffType::Own, scale_bar: true, each_output: false });
    }

    /// Save the colour picture on screen: a PNG or an RGB TIFF of its bytes.
    fn open_save_colour(&mut self, kind: Kind) {
        let say = |s: &mut Self, text: &str| s.save.message = Some((text.to_string(), false, Instant::now()));
        if kind == Kind::Hspy {
            return say(self, "A colour picture saves as PNG or TIFF");
        }
        let Some(pic) = self.layers.colour.finished().cloned() else { return say(self, "Not finished") };
        let source = self.shown_for_save().map(|s| s.path.clone()).unwrap_or_default();
        let stem = source.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
        let rx = self.ask_path(&source, offered_name(&source, &stem, pic.ending, kind.ext()), kind);
        self.save.picking = Some((rx, Picking::Colour(pic, kind)));
    }

    /// Write a colour picture's bytes on a background thread.
    pub(super) fn start_colour(&mut self, pic: Arc<fsb_engine::graph::Rgba>, kind: Kind, path: PathBuf, if_exists: IfExists) {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let status: Status = Arc::new(Mutex::new((0.0, "Writing".to_string())));
        let spawned = Task::spawn_named("save", crate::repaint(&self.ctx), move |_| {
            fsb_engine::background_priority(1);
            export::guarded(|| {
                let (scale, unit) = (pic.info.scale.unwrap_or(0.0), pic.info.unit.clone());
                let done = match kind {
                    Kind::Tiff => fsb_save::tiff::write_rgb(&path, pic.w, pic.h, &pic.px, scale, &unit, if_exists),
                    _ => fsb_save::render::write_png(&path, &fsb_save::render::RgbaImage { width: pic.w, height: pic.h, rgba: pic.px.clone() }, scale, &unit, if_exists),
                }
                .map_err(|e| e.to_string())?;
                let bytes = std::fs::metadata(&done).map_or(0, |m| m.len());
                Ok(Outcome { path: Some(done), bytes, ..Default::default() })
            })
        });
        match spawned {
            Ok(work) => self.save.task = Some(Saving { label: format!("Saving {name}"), files: 1, copied: "", status, work, saved: Arc::new(AtomicUsize::new(0)) }),
            Err(e) => self.save.message = Some((format!("Could not start saving: {e}"), true, Instant::now())),
        }
    }

    /// The picture is of a 4D scan or a spectrum image and is not yet the finished result.
    fn scan_result_pending(&self) -> bool {
        (self.fourd_on() || self.spectrum_on()) && self.layers.scan_now().is_some_and(|n| !n.full)
    }

    pub(crate) fn shown_for_save(&self) -> Option<Arc<fsb_engine::loader::Loaded>> {
        self.shown.clone().filter(|s| s.complete && s.channel == self.channel && self.sel_entry().is_some_and(|e| e.key == s.key))
    }

    /// Save and Copy wait for the whole series: say so rather than doing nothing.
    fn say_if_still_reading(&mut self) {
        let selected = self.sel_entry().map(|e| e.key);
        let reading = self.shown.as_ref().is_some_and(|s| Some(s.key) == selected && s.channel == self.channel && !s.complete);
        if let Some(text) = not_ready_note(reading) {
            self.save.message = Some((text.to_string(), false, Instant::now()));
        }
    }

    /// How an image that isn't on screen is coloured when saved: the image's own map, gamma and
    /// scale, plain or log. Its limits come from the data saved.
    pub(crate) fn unseen_look(&self) -> fsb_engine::Look {
        let l = self.pic.disp.image;
        fsb_engine::Look { map: l.cmap, lo: 0.0, hi: 0.0, gamma: l.gamma, mode: if l.log { fsb_engine::Mode::Log } else { fsb_engine::Mode::Plain } }
    }

    /// Copy what is selected now: the image, frame, channel, layers and how it looks.
    pub(crate) fn capture(&mut self) -> Option<Capture> {
        let s = self.shown_for_save()?;
        let frame = self.pic.frame.min(s.nframes.saturating_sub(1));
        let info = ImageInfo::of(&s);
        let base = self.layers.base_image(&s);
        let d = self.layers.display_stats(&base);
        // As the main view colours it: on a log scale if that is on, about zero in its own map
        // for a signed result.
        let look = self.colours(self.image_limits(&d, crate::picture::compare::Which::Final));
        let cores = fsb_engine::lanes::cores();
        // What the picture shows, and the other outputs that can be saved from it.
        let residual = self.pic.cmp.probe.is_some() && self.pic.cmp.mode == crate::picture::compare::ViewMode::Residual;
        let for_saving = self.layers.save_choices((s.key, s.channel), &info.channels, residual);
        let (graph, keys, line_end) = (for_saving.graph, for_saving.keys, for_saving.line_end);
        let out = for_saving.choices.get(for_saving.shown).map_or_else(|| line_end.clone(), |c| c.1.clone());
        let total_frames = s.meta.frames.max(s.nframes);
        let file = fsb_engine::graph::FileId { key: s.key, path: s.path.clone(), version: s.version };
        let files = export::held_files_with(&file, &keys, &info, total_frames, s.data.clone(), &self.layers.scan_outputs());
        let outs: Vec<fsb_engine::graph::OutRef> = for_saving.choices.iter().map(|c| c.1.clone()).collect();
        let held = self.layers.held_outputs(&graph, &outs);
        Some(Capture {
            file: s.path.clone(),
            file_key: s.key,
            channel: s.channel,
            frame,
            nframes: s.nframes,
            info,
            data: s.data.clone(),
            graph,
            out,
            line_end,
            choices: for_saving.choices,
            files,
            following: Some(file),
            finished: self.layers.finished_frames(s.nframes),
            held,
            total_frames,
            shows_processed: self.layers.showing_processed(),
            look,
            unseen: self.unseen_look(),
            removed: fsb_engine::Look { map: self.pic.disp.image.residual.cmap, lo: 0.0, hi: 0.0, gamma: self.pic.disp.image.residual.gamma, mode: fsb_engine::Mode::Diverging },
            percentiles: (self.pic.disp.image.lo_pct as f64, self.pic.disp.image.hi_pct as f64),
            threads: (cores / 2).max(1),
            // A 4D file's image is made from its patterns: saved from memory, under its name.
            made: if self.fourd_on() { self.fourd_image_name() } else if self.spectrum_on() { self.spectrum_image_name() } else { None },
            pixel_size: self.loader.get(s.key, s.channel).and_then(|r| r.ok()).and_then(|own| self.hand_scales.of(&own)),
            own_type: s.meta.dtype.clone(),
        })
    }

    /// Run the saves one after another on a background thread, stopping at the first that fails.
    fn start_task(&mut self, rs: Vec<Request>, label: String) {
        let status: Status = Arc::new(Mutex::new((0.0, String::new())));
        let st = status.clone();
        let files = rs.len();
        let saved = Arc::new(AtomicUsize::new(0));
        let s2 = saved.clone();
        let spawned = Task::spawn_named("save", crate::repaint(&self.ctx), move |cx| {
            let c2 = cx.flag();
            fsb_engine::background_priority(1);
            export::guarded(|| fsb_engine::lanes::install(fsb_engine::lanes::Lane::Picture, || {
                let mut all = Outcome::default();
                for r in &rs {
                    let mut o = export::run(r, c2.clone(), st.clone())?;
                    if let Some(im) = o.image.take() {
                        set_clipboard(im.width, im.height, im.rgba)?;
                    }
                    all.bytes += o.bytes;
                    all.notes.append(&mut o.notes);
                    all.path = all.path.or(o.path);
                    s2.fetch_add(1, Ordering::Relaxed);
                }
                Ok(all)
            }))
        });
        match spawned {
            Ok(work) => self.save.task = Some(Saving { label, files, copied: "Image copied to the clipboard", status, work, saved }),
            Err(e) => self.save.message = Some((format!("Could not start saving: {e}"), true, Instant::now())),
        }
    }

    /// Draw pictures of the panes on a background thread, then put them on the clipboard, or in
    /// a file if `to` is given.
    pub(crate) fn start_panels(&mut self, panels: Vec<Panel>, to: Option<(PathBuf, IfExists)>, label: String, copied: &'static str) {
        let status: Status = Arc::new(Mutex::new((0.0, "Drawing".to_string())));
        let st = status.clone();
        let spawned = Task::spawn_named("save", crate::repaint(&self.ctx), move |cx| {
            let c2 = cx.flag();
            fsb_engine::background_priority(1);
            export::guarded(|| fsb_engine::lanes::install(fsb_engine::lanes::Lane::Picture, || {
                let im = if let [one] = panels.as_slice() { pane_export::draw_one(one) } else { pane_export::draw_all(&panels) };
                if c2.load(Ordering::Relaxed) {
                    return Err("Cancelled".to_string());
                }
                *st.lock().unwrap_or_else(|e| e.into_inner()) = (0.7, "Writing".to_string());
                match &to {
                    Some((path, if_exists)) => {
                        let (done, bytes) = pane_export::write_png(path, *if_exists, &im)?;
                        Ok(Outcome { path: Some(done), bytes, ..Default::default() })
                    }
                    None => {
                        set_clipboard(im.width, im.height, im.rgba)?;
                        Ok(Outcome::default())
                    }
                }
            }))
        });
        match spawned {
            Ok(work) => self.save.task = Some(Saving { label, files: 1, copied, status, work, saved: Arc::new(AtomicUsize::new(0)) }),
            Err(e) => self.save.message = Some((format!("Could not start saving: {e}"), true, Instant::now())),
        }
    }

    /// The system's save dialog, which waits on another thread so the window keeps running.
    fn ask_path(&self, source: &std::path::Path, name: String, kind: Kind) -> Task<Option<PathBuf>> {
        let mut dialog = rfd::AsyncFileDialog::new().set_file_name(name).add_filter(kind.filter(), &[kind.ext()]);
        if let Some(dir) = source.parent() {
            dialog = dialog.set_directory(dir);
        }
        crate::jobs::ask(&self.ctx, dialog.save_file())
    }

    fn pick_path(&mut self, d: Dialog) {
        let source = d.capture.file.clone();
        let stem = source.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
        let tail = if d.what == What::Processed { "_processed" } else { "" };
        let rx = self.ask_path(&source, offered_name(&source, &stem, tail, d.kind.ext()), d.kind);
        self.save.picking = Some((rx, Picking::Save(d)));
    }

    /// Ask where to put a picture of the FFT pane.
    pub(crate) fn pick_panel_path(&mut self, panels: Vec<Panel>, source: PathBuf) {
        let stem = source.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
        let rx = self.ask_path(&source, format!("{stem}_fft.png"), Kind::Png);
        self.save.picking = Some((rx, Picking::Panels(panels)));
    }

    fn begin(&mut self, d: &Dialog, path: PathBuf) {
        let (path, if_exists) = confirmed_path(path, d.kind);
        // The file being viewed is never written over: it is the data the save is made from.
        if same_file(&path, &d.capture.file) {
            self.save.message = Some(("That is the file being viewed: save under another name".into(), true, Instant::now()));
            return;
        }
        let each = d.each_output && d.what == What::Processed;
        self.begin_at(&d.capture, d.kind, d.what, d.all_channels, d.tiff, d.scale_bar, each, path, if_exists);
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_at(&mut self, c: &Capture, kind: Kind, what: What, all: bool, tiff: TiffType, scale_bar: bool, each: bool, path: PathBuf, if_exists: IfExists) {
        let format = kind.format(tiff);
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        // Each box that saves writes its own file beside the one chosen.
        let beside = c.save_box_requests(&path, scale_bar);
        let mut rs = if each { c.each_output(format, path, if_exists, scale_bar) } else { vec![c.request(format, what, all, path, if_exists, scale_bar)] };
        rs.extend(beside);
        // None of them is the file being viewed.
        if rs.iter().any(|r| same_file(&r.path, &c.file)) {
            self.save.message = Some(("That is the file being viewed: save under another name".into(), true, Instant::now()));
            return;
        }
        let label = if rs.len() > 1 { format!("Saving {name} and {} more", rs.len() - 1) } else { format!("Saving {name}") };
        self.start_task(rs, label);
    }

    /// Once a frame: follow the dialog and the save, and draw their windows.
    pub(crate) fn save_step(&mut self, ctx: &egui::Context) {
        // The window's close button, during a save.
        if ctx.input(|i| i.viewport().close_requested()) {
            let scripted = self.save.quit_after;
            match on_close(self.save.task.is_some(), self.save.close_after, scripted) {
                OnClose::Close => {}
                OnClose::Ask => {
                    self.save.asking_close = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                }
                OnClose::StopThenClose => {
                    self.stop_and_close();
                    ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                }
            }
        }
        if let Some((t, _)) = &mut self.save.picking {
            match t.poll() {
                Poll::Done(picked) => {
                    let (_, what) = self.save.picking.take().unwrap();
                    match (what, picked) {
                        (Picking::Save(d), Some(p)) => self.begin(&d, p),
                        (Picking::Panels(panels), Some(p)) => {
                            let (path, if_exists) = confirmed_path(p, Kind::Png);
                            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                            self.start_panels(panels, Some((path, if_exists)), format!("Saving {name}"), "");
                        }
                        (Picking::Colour(pic, kind), Some(p)) => {
                            let (path, if_exists) = confirmed_path(p, kind);
                            let viewed = self.shown_for_save().map(|s| s.path.clone());
                            if viewed.is_some_and(|v| same_file(&path, &v)) {
                                self.save.message = Some(("That is the file being viewed: save under another name".into(), true, Instant::now()));
                            } else {
                                self.start_colour(pic, kind, path, if_exists);
                            }
                        }
                        _ => {}
                    }
                }
                Poll::Lost => self.save.picking = None,
                Poll::Running => {}
            }
        }
        if let Some(t) = &mut self.save.task {
            // A worker that vanished without answering counts as a failed save.
            let answer = match t.work.poll() {
                Poll::Done(res) => Some(res),
                Poll::Lost => Some(Err("it stopped unexpectedly".to_string())),
                Poll::Running => None,
            };
            if let Some(res) = answer {
                let label = t.label.clone();
                let (copied, files, saved) = (t.copied, t.files, t.saved.load(Ordering::Relaxed));
                self.save.task = None;
                self.save.asking_close = false;
                let text = match &res {
                    Ok(o) => match &o.path {
                        Some(_) if files > 1 => format!("Saved {files} files ({})", human(o.bytes)),
                        Some(p) => format!("Saved {} ({})", p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), human(o.bytes)),
                        None => copied.to_string(),
                    },
                    Err(e) => stopped_text(&label, e, saved, files),
                };
                let failed = res.as_ref().err().is_some_and(|e| e != "Cancelled");
                if self.save.quit_after {
                    println!("{text}");
                    if failed {
                        eprintln!("{text}");
                    }
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                if self.save.close_after {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                self.save.message = Some((text, failed, Instant::now()));
            } else {
                ctx.request_repaint_after(Duration::from_millis(60));
            }
        }
        if let Some(kind) = self.save.waiting {
            if !(self.fourd_on() || self.spectrum_on()) {
                self.save.waiting = None;
            } else if !self.scan_result_pending() {
                self.save.waiting = None;
                self.open_save(kind);
            } else {
                ctx.request_repaint_after(Duration::from_millis(60));
            }
        }
        if let Some(w) = self.save.wanted.take() {
            self.carry_out(w);
        }
        self.save_windows(ctx);
    }

    /// Stop the running save; the window closes once it has ended.
    fn stop_and_close(&mut self) {
        if let Some(t) = &self.save.task {
            t.work.stop();
            self.save.close_after = true;
        }
        self.save.asking_close = false;
    }

    /// Closing the window during a save: keep saving, or stop and close.
    fn close_question(&mut self, ctx: &egui::Context) {
        if !self.save.asking_close {
            return;
        }
        let (mut keep, mut stop) = (false, false);
        let label = self.save.task.as_ref().map(|t| t.label.clone()).unwrap_or_default();
        egui::Window::new("Close while saving?").collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0)).show(ctx, |ui| {
            ui.set_min_width(300.0);
            ui.label(format!("{label}…"));
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                keep = ui.button("Keep saving").clicked();
                stop = ui.button("Stop saving and close").clicked();
            });
        });
        if keep {
            self.save.asking_close = false;
        }
        if stop {
            self.stop_and_close();
        }
    }

    fn save_windows(&mut self, ctx: &egui::Context) {
        self.close_question(ctx);
        let p = self.pal;
        // The options.
        if let Some(mut d) = self.save.dialog.take() {
            let (mut go, mut close) = (false, false);
            let active = d.capture.filters_on() > 0;
            let (nf, nch) = (d.capture.total_frames, d.capture.info.channels.len().max(1));
            let file_name = d.capture.file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let channel_name = d.capture.info.channels.get(d.capture.channel).filter(|_| nch > 1).cloned();
            egui::Window::new(d.kind.title()).collapsible(false).resizable(false).anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0)).show(ctx, |ui| {
                ui.set_min_width(300.0);
                let image = match &channel_name {
                    Some(c) => format!("{file_name}, {c}"),
                    None => file_name.clone(),
                };
                let image = if d.kind == Kind::Png && nf > 1 { format!("{image}, frame {} of {nf}", d.capture.frame + 1) } else { image };
                if let Some(name) = d.capture.out_name() {
                    ui.label(RichText::new(name).strong());
                }
                ui.label(RichText::new(image).size(11.5).color(p.text2));
                // The other outputs that can be saved from what the picture shows.
                if d.capture.choices.len() > 1 {
                    let now = d.capture.chosen();
                    let names: Vec<String> = d.capture.choices.iter().map(|c| c.0.clone()).collect();
                    ui.horizontal(|ui| {
                        for (i, name) in names.iter().enumerate() {
                            if ui.selectable_label(now == Some(i), name).clicked() && now != Some(i) {
                                d.capture.choose(i);
                                d.what = if d.capture.filters_on() > 0 { What::Processed } else { What::Original };
                            }
                        }
                    });
                }
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(active, |ui| {
                        if ui.selectable_label(d.what == What::Processed, "With filters").clicked() {
                            d.what = What::Processed;
                        }
                    });
                    if ui.selectable_label(d.what == What::Original, "Original").clicked() {
                        d.what = What::Original;
                    }
                });
                if d.kind == Kind::Hspy && d.what == What::Original && nch > 1 {
                    ui.horizontal(|ui| {
                        if ui.selectable_label(!d.all_channels, "This channel").clicked() {
                            d.all_channels = false;
                        }
                        if ui.selectable_label(d.all_channels, format!("All {nch} channels")).clicked() {
                            d.all_channels = true;
                        }
                    });
                }
                if d.what == What::Original || d.kind != Kind::Hspy {
                    d.all_channels &= d.what == What::Original && d.kind == Kind::Hspy;
                }
                if d.what == What::Processed {
                    d.all_channels = false;
                    // A Bragg filter with lattices: its outputs, one file each.
                    if let Some((_, outs)) = export::outputs_of(&d.capture.layers()) {
                        ui.horizontal(|ui| {
                            if ui.selectable_label(!d.each_output, "This output").clicked() {
                                d.each_output = false;
                            }
                            if ui.selectable_label(d.each_output, format!("Each output ({} files)", outs.each.len())).clicked() {
                                d.each_output = true;
                            }
                        });
                    }
                }
                if d.kind == Kind::Tiff {
                    // Each type the image can be saved in, with what it loses and its size.
                    let choices = export::tiff_choices(&d.capture, d.what);
                    if !choices.iter().any(|c| c.ty == d.tiff) {
                        d.tiff = TiffType::Own;
                    }
                    for c in &choices {
                        if ui.selectable_label(d.tiff == c.ty, c.label()).clicked() {
                            d.tiff = c.ty;
                        }
                    }
                }
                if d.kind == Kind::Png {
                    ui.checkbox(&mut d.scale_bar, "Scale bar");
                }
                if nf > 1 && d.kind != Kind::Png {
                    let text = if d.what == What::Processed {
                        let left = nf - d.capture.finished.iter().flatten().count();
                        if left > 0 { format!("{nf} frames  ·  {left} to process") } else { format!("{nf} frames") }
                    } else {
                        format!("{nf} frames")
                    };
                    ui.label(RichText::new(text).size(11.5).color(p.text2));
                }
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui.button("Choose file…").clicked() {
                        go = true;
                    }
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                });
            });
            if go {
                self.pick_path(d);
            } else if !close {
                self.save.dialog = Some(d);
            }
        }
        // Progress.
        let mut cancel = false;
        if let Some(t) = &self.save.task {
            let (fraction, stage) = t.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
            egui::Window::new("save progress").title_bar(false).resizable(false).anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -34.0)).show(ctx, |ui| {
                ui.set_width(340.0);
                ui.label(RichText::new(&t.label).size(12.0));
                ui.horizontal(|ui| {
                    if ui.small_button("Cancel").clicked() {
                        cancel = true;
                    }
                    ui.add(egui::ProgressBar::new(fraction as f32).desired_height(12.0).desired_width(ui.available_width()).text(RichText::new(stage).size(10.5)));
                });
            });
            if cancel {
                t.work.stop();
            }
        }
        // How it ended, for a few seconds (errors until dismissed).
        let mut dismiss = false;
        if let Some((text, failed, at)) = &self.save.message {
            if *failed || at.elapsed() < Duration::from_secs(6) {
                let colour = if *failed { p.err } else { p.text };
                egui::Window::new("save message").title_bar(false).resizable(false).anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -34.0)).show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(text.as_str()).size(12.0).color(colour));
                        if *failed && ui.small_button("OK").clicked() {
                            dismiss = true;
                        }
                    });
                });
                if !*failed {
                    ctx.request_repaint_after(Duration::from_millis(500));
                }
            } else {
                dismiss = true;
            }
        }
        if dismiss {
            self.save.message = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_save_that_stopped_says_how_many_files_it_wrote_first() {
        assert_eq!(stopped_text("Save", "Cancelled", 3, 8), "Cancelled (3 of 8 saved)");
        assert_eq!(stopped_text("Save", "disk full", 2, 8), "Save failed: disk full (2 of 8 saved)");
        assert_eq!(stopped_text("Save", "Cancelled", 0, 8), "Cancelled");
        assert_eq!(stopped_text("Save", "disk full", 0, 1), "Save failed: disk full");
    }

    #[test]
    fn closing_during_a_save_asks_first() {
        assert_eq!(on_close(false, false, false), OnClose::Close);
        assert_eq!(on_close(true, false, false), OnClose::Ask);
        assert_eq!(on_close(true, false, true), OnClose::StopThenClose);
        // A save slow to stop can't hold the window open.
        assert_eq!(on_close(true, true, false), OnClose::Close);
    }

    #[test]
    fn the_file_viewed_is_never_offered_or_written_over() {
        let src = std::path::Path::new("data/scan.tif");
        assert_eq!(offered_name(src, "scan", "", "tif"), "scan_copy.tif");
        assert_eq!(offered_name(src, "scan", "_processed", "tif"), "scan_processed.tif");
        assert_eq!(offered_name(src, "scan", "", "hspy"), "scan.hspy");
        assert!(same_file(src, std::path::Path::new("data/./scan.tif")));
        assert_eq!(same_file(src, std::path::Path::new("data/SCAN.tif")), cfg!(windows));
        assert!(!same_file(src, std::path::Path::new("data/scan_copy.tif")));
    }
}
