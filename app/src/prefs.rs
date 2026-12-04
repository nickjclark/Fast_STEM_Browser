//! What the viewer keeps on disk. By default nothing: each of the two options in Settings creates
//! its files only when turned on, and deletes them when turned off.
//!
//! Both go in the usual place for this system unless another folder is chosen in Settings. The
//! choice is kept in a one-line file, `location.txt`, at the usual place, which exists only while
//! another folder is chosen and something is saved.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use fsb_engine::{Colormap, Family};
use fsb_engine::task::{Poll, Task};
use fsb_engine::thumb::Cache;
use eframe::egui::{self, RichText};
use serde_json::{Value, json};

use crate::{App, human_size, style};

/// In the thumbnail folder while "Save thumbnails to disk" is on. The folder alone doesn't count,
/// as earlier versions of the viewer created it without being asked.
const MARKER: &str = "save_thumbnails.on";
const MAX_RECENT: usize = 10;
/// Most filters files in the Recent filters menu.
const MAX_RECENT_FILTERS: usize = 8;
/// At the usual place: the folder chosen instead of it.
const POINTER: &str = "location.txt";

/// The usual folder for the settings file on this system.
fn usual_dir() -> Option<PathBuf> {
    let var = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty()).map(PathBuf::from);
    let os = std::env::consts::OS;
    Some(crate::identity::folder_in(&settings_base(os, var)?, os))
}

/// The folder chosen in Settings for the settings file and thumbnails, if one is and it exists.
pub(crate) fn chosen_dir() -> Option<PathBuf> {
    chosen_in(&usual_dir()?)
}

fn chosen_in(usual: &Path) -> Option<PathBuf> {
    let text = fs::read_to_string(usual.join(POINTER)).ok()?;
    let p = PathBuf::from(text.trim());
    (p.has_root() && p.is_dir()).then_some(p)
}

/// Where settings are kept.
pub(crate) fn settings_file() -> Option<PathBuf> {
    Some(chosen_dir().or_else(usual_dir)?.join("settings.json"))
}

/// Where saved thumbnails go.
pub(crate) fn thumbs_dir() -> PathBuf {
    chosen_dir().map_or_else(crate::args::default_cache_dir, |d| d.join("thumbs"))
}

/// Move a file, copying it if it is going to another drive.
fn move_file(from: &Path, to: &Path) -> std::io::Result<()> {
    if fs::rename(from, to).is_ok() {
        return Ok(());
    }
    fs::copy(from, to)?;
    fs::remove_file(from)
}

/// Move the settings file and saved thumbnails to `to` (the usual places if `None`), delete them
/// from where they were, and record the choice. `thumbs` is the thumbnail folder now in use, and
/// becomes the new one. `usual` and `usual_thumbs` are the usual places.
fn move_store(cache: &Cache, thumbs: &mut PathBuf, to: Option<PathBuf>, usual: &Path, usual_thumbs: PathBuf) -> Result<(), String> {
    let to = to.filter(|d| d.as_path() != usual);
    let err = |e: std::io::Error| e.to_string();
    let old_settings = chosen_in(usual).unwrap_or_else(|| usual.to_path_buf()).join("settings.json");
    let new_base = to.clone().unwrap_or_else(|| usual.to_path_buf());
    let new_thumbs = to.as_ref().map_or(usual_thumbs, |d| d.join("thumbs"));
    if old_settings.is_file() && old_settings != new_base.join("settings.json") {
        fs::create_dir_all(&new_base).map_err(err)?;
        move_file(&old_settings, &new_base.join("settings.json")).map_err(err)?;
    }
    if thumbs_on(thumbs) && *thumbs != new_thumbs {
        fs::create_dir_all(&new_thumbs).map_err(err)?;
        fs::write(new_thumbs.join(MARKER), "").map_err(err)?;
        cache.set_dir(Some(new_thumbs.clone()));
        if let Ok(rd) = fs::read_dir(&*thumbs) {
            for e in rd.flatten().filter(|e| fsb_engine::thumb::is_thumb_file(&e.path())) {
                let _ = move_file(&e.path(), &new_thumbs.join(e.file_name()));
            }
        }
        let _ = fs::remove_file(thumbs.join(MARKER));
        remove_thumb_files(thumbs);
        remove_if_empty(thumbs);
    }
    *thumbs = new_thumbs;
    match &to {
        Some(d) => {
            fs::create_dir_all(usual).map_err(err)?;
            fs::write(usual.join(POINTER), d.to_string_lossy().as_bytes()).map_err(err)?;
        }
        None => forget_choice(usual),
    }
    Ok(())
}

/// Delete the record of a chosen folder, and the usual folder if that leaves it empty.
fn forget_choice(usual: &Path) {
    let _ = fs::remove_file(usual.join(POINTER));
    let _ = fs::remove_dir(usual);
}

/// The usual folder for settings on this operating system. On Linux, `XDG_CONFIG_HOME` counts only
/// if it is an absolute path, as its specification says.
fn settings_base(os: &str, var: impl Fn(&str) -> Option<PathBuf>) -> Option<PathBuf> {
    match os {
        "windows" => var("LOCALAPPDATA"),
        "macos" => var("HOME").map(|h| h.join("Library/Application Support")),
        _ => var("XDG_CONFIG_HOME").filter(|p| p.has_root()).or_else(|| var("HOME").map(|h| h.join(".config"))),
    }
}

pub(crate) fn thumbs_on(dir: &Path) -> bool {
    dir.join(MARKER).is_file()
}

fn read_saved() -> Option<Value> {
    let v: Value = serde_json::from_slice(&fs::read(settings_file()?).ok()?).ok()?;
    v.is_object().then_some(v)
}

fn count_thumbs(dir: &Path) -> (usize, u64) {
    let Ok(rd) = fs::read_dir(dir) else { return (0, 0) };
    rd.flatten().filter(|e| fsb_engine::thumb::is_thumb_file(&e.path())).fold((0, 0), |(n, b), e| (n + 1, b + e.metadata().map_or(0, |m| m.len())))
}

/// Deletes the thumbnails in `dir`, and nothing else. Returns how many could not be deleted.
pub(crate) fn remove_thumb_files(dir: &Path) -> usize {
    fsb_engine::thumb::Cache::clear(dir)
}

/// Removes the folder and its parent if they are now empty.
fn remove_if_empty(dir: &Path) {
    if fs::remove_dir(dir).is_ok() {
        if let Some(parent) = dir.parent().filter(|q| q.file_name().is_some_and(|n| n == crate::identity::folder_name(std::env::consts::OS))) {
            let _ = fs::remove_dir(parent);
        }
    }
}

// ---------------------------------------------------------------- disk work, off the window's thread

enum Job {
    Write(String),
    DeleteSettings,
    ThumbsOn,
    ThumbsOff,
    EmptyThumbs,
    Count,
    /// Move everything to this folder, or back to the usual places.
    Move(Option<PathBuf>),
    /// Nothing is saved any more: delete the record of a chosen folder.
    Forget,
}

enum Done {
    Count(usize, u64),
    Note(String),
    ThumbsFailed(String),
    /// Moved: the chosen folder now in use.
    Moved(Option<PathBuf>),
}

fn write_settings(text: &str) -> std::io::Result<()> {
    let file = settings_file().ok_or(std::io::ErrorKind::NotFound)?;
    if let Some(d) = file.parent() {
        fs::create_dir_all(d)?;
    }
    let tmp = file.with_extension("json.tmp");
    fs::write(&tmp, text)?;
    fs::rename(tmp, file)
}

fn delete_settings() -> Option<String> {
    let file = settings_file()?;
    let _ = fs::remove_file(file.with_extension("json.tmp"));
    let failed = fs::remove_file(&file).err().filter(|e| e.kind() != std::io::ErrorKind::NotFound);
    if let Some(e) = failed {
        return Some(format!("Could not delete {}: {e}", file.display()));
    }
    if let Some(d) = file.parent() {
        let _ = fs::remove_dir(d);
    }
    Some("Deleted".into())
}

fn deleted_note(left: usize) -> String {
    if left == 0 { "Deleted".into() } else { format!("{left} not deleted") }
}

fn worker(jobs: Receiver<Job>, done: Sender<Done>, cache: Arc<Cache>, mut dir: PathBuf, wake: egui::Context) {
    let mut queue: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    loop {
        let job = match queue.pop_front() {
            Some(j) => j,
            None => match jobs.recv() {
                Ok(j) => j,
                Err(_) => return,
            },
        };
        // Settings saved one after another: only the newest needs writing (one a second while
        // flicking through images, which closing the window waited for).
        let job = match job {
            Job::Write(mut text) => {
                queue.extend(jobs.try_iter());
                while let Some(Job::Write(_)) = queue.front() {
                    if let Some(Job::Write(t)) = queue.pop_front() {
                        text = t;
                    }
                }
                Job::Write(text)
            }
            j => j,
        };
        // Only these change the saved thumbnails; counting them reads the whole folder.
        let recount = matches!(job, Job::ThumbsOn | Job::ThumbsOff | Job::EmptyThumbs | Job::Count | Job::Move(_));
        let out = match job {
            Job::Write(text) => write_settings(&text).err().map(|e| Done::Note(format!("Could not save settings: {e}"))),
            Job::DeleteSettings => delete_settings().map(Done::Note),
            Job::ThumbsOn => match fs::create_dir_all(&dir).and_then(|_| fs::write(dir.join(MARKER), "")) {
                Ok(()) => {
                    cache.set_dir(Some(dir.clone()));
                    None
                }
                Err(e) => Some(Done::ThumbsFailed(format!("Could not create {}: {e}", dir.display()))),
            },
            Job::ThumbsOff => {
                cache.set_dir(None);
                let _ = fs::remove_file(dir.join(MARKER));
                let left = remove_thumb_files(&dir);
                remove_if_empty(&dir);
                Some(Done::Note(deleted_note(left)))
            }
            Job::EmptyThumbs => {
                let left = remove_thumb_files(&dir);
                if !thumbs_on(&dir) {
                    remove_if_empty(&dir);
                }
                Some(Done::Note(deleted_note(left)))
            }
            Job::Count => None,
            Job::Move(to) => match usual_dir() {
                Some(usual) => match move_store(&cache, &mut dir, to, &usual, crate::args::default_cache_dir()) {
                    Ok(()) => Some(Done::Moved(chosen_in(&usual))),
                    Err(e) => Some(Done::Note(format!("Not moved: {e}"))),
                },
                None => None,
            },
            Job::Forget => {
                if let Some(usual) = usual_dir() {
                    forget_choice(&usual);
                }
                None
            }
        };
        if let Some(d) = out {
            let _ = done.send(d);
        }
        if recount {
            let (n, b) = count_thumbs(&dir);
            let _ = done.send(Done::Count(n, b));
        }
        wake.request_repaint();
    }
}

// ---------------------------------------------------------------- state

#[derive(Clone, Copy, PartialEq)]
enum Confirm {
    Remember,
    Thumbs,
}

pub(crate) struct Prefs {
    pub show: bool,
    pub remember: bool,
    pub save_thumbs: bool,
    /// A scripted test run: saved settings are neither read nor written.
    scripted: bool,
    /// --cache was given: thumbnails go to that folder, whatever Settings says.
    test_cache: bool,
    pub recent: Vec<PathBuf>,
    /// The filters files last saved or loaded, newest first.
    pub recent_filters: Vec<PathBuf>,
    last: Option<PathBuf>,
    /// The image selected last time.
    last_file: Option<PathBuf>,
    confirm: Option<Confirm>,
    note: Option<String>,
    count: Option<(usize, u64)>,
    /// The folder chosen instead of the usual places, if any.
    chosen: Option<PathBuf>,
    /// The folder dialog is open.
    picking: Option<Task<Option<PathBuf>>>,
    /// Each folder's look (colour map, contrast, gamma, log), most recent last.
    looks: Vec<(PathBuf, Value)>,
    written: String,
    next_check: Instant,
    jobs: Option<Sender<Job>>,
    done: Receiver<Done>,
    thread: Option<JoinHandle<()>>,
}

impl Prefs {
    pub(crate) fn new(ctx: &egui::Context, cache: Arc<Cache>, thumbs_dir: PathBuf, scripted: bool, test_cache: bool) -> Self {
        let (jobs, job_rx) = channel();
        let (done_tx, done) = channel();
        let (dir, wake) = (thumbs_dir.clone(), ctx.clone());
        let thread = std::thread::Builder::new().name("settings".into()).spawn(move || worker(job_rx, done_tx, cache, dir, wake)).ok();
        Prefs {
            show: false,
            remember: false,
            save_thumbs: !scripted && !test_cache && thumbs_on(&thumbs_dir),
            scripted,
            test_cache,
            recent: vec![],
            recent_filters: vec![],
            last: None,
            last_file: None,
            confirm: None,
            note: None,
            count: None,
            chosen: if scripted { None } else { chosen_dir() },
            picking: None,
            looks: vec![],
            written: String::new(),
            next_check: Instant::now(),
            jobs: Some(jobs),
            done,
            thread,
        }
    }

    fn send(&self, j: Job) {
        if let Some(t) = &self.jobs {
            let _ = t.send(j);
        }
    }
}

impl App {
    /// Put back what was saved. Anything given on the command line takes priority.
    pub(crate) fn apply_saved(&mut self) {
        if self.prefs.scripted {
            return;
        }
        let Some(v) = read_saved() else { return };
        self.prefs.remember = true;
        self.prefs.last = v["last_folder"].as_str().map(PathBuf::from);
        self.prefs.last_file = v["last_file"].as_str().map(PathBuf::from);
        if self.args.layers.is_empty() {
            self.layers.wait_for(&v["layers"]);
        }
        self.prefs.looks = v["folder_looks"].as_array().map_or(vec![], |a| {
            a.iter().filter_map(|e| Some((PathBuf::from(e[0].as_str()?), e[1].clone()))).collect()
        });
        self.prefs.recent = v["recent"].as_array().map_or(vec![], |a| a.iter().filter_map(|s| s.as_str()).map(PathBuf::from).take(MAX_RECENT).collect());
        self.prefs.recent_filters = v["recent_filters"].as_array().map_or(vec![], |a| a.iter().filter_map(|s| s.as_str()).map(PathBuf::from).filter(|p| p.is_file()).take(MAX_RECENT_FILTERS).collect());
        let view = &v["view"];
        let flag = |k: &str| view[k].as_bool();
        if !self.args.list {
            self.browser.grid = flag("grid").unwrap_or(self.browser.grid);
        }
        if self.args.columns.is_none() {
            self.browser.grid_cols = view["columns"].as_u64().map_or(self.browser.grid_cols, |n| (n as usize).clamp(1, crate::browse::browser::MAX_COLUMNS));
        }
        // "newest_first" from before the Sort choice (30 Nov).
        self.browser.sort = view["sort"].as_str().and_then(crate::browse::browser::Sort::from_key)
            .or_else(|| flag("newest_first").filter(|n| *n).map(|_| crate::browse::browser::Sort::Newest))
            .unwrap_or(self.browser.sort);
        if !self.args.recursive {
            self.browser.recursive = flag("subfolders").unwrap_or(self.browser.recursive);
        }
        self.show_side = flag("side_bar").unwrap_or(self.show_side);
        self.col.open = flag("right_column").unwrap_or(self.col.open);
        if !self.args.graph {
            self.layers.pick.graph_face = flag("graph_face").unwrap_or(self.layers.pick.graph_face);
        }
        let map = |k: &str, family: Family| view[k].as_str().and_then(Colormap::from_key).filter(|c| c.family() == family);
        if self.args.cmap.is_none() {
            if let Some(c) = map("colormap", Family::Sequential) {
                self.pic.disp.image.cmap = c;
            }
        }
        if let Some(c) = map("fft_colormap", Family::Sequential) {
            self.pic.disp.fft.cmap = c;
        }
        if let Some(c) = map("residual_colormap", Family::Diverging) {
            self.pic.disp.image.residual.cmap = c;
        }
        if let Some(c) = map("fft_residual_colormap", Family::Diverging) {
            self.pic.disp.fft.residual.cmap = c;
        }
        if !self.args.light && flag("dark") == Some(false) {
            self.pal = style::LIGHT;
            style::apply(&self.ctx, &self.pal);
        }
        self.prefs.written = self.settings_json();
    }

    /// The folder to reopen at start-up, if settings are being remembered.
    pub(crate) fn saved_folder(&self) -> Option<PathBuf> {
        self.prefs.last.clone().filter(|_| self.prefs.remember)
    }

    /// What to open at start-up: the image selected last time in that folder, which opens its
    /// folder with it selected, otherwise the folder. Not looked at here: on a network drive that
    /// can't be reached, that took Windows' 20 to 60 s before the window appeared. The lister
    /// opens the folder if the file has gone.
    pub(crate) fn saved_place(&self) -> Option<PathBuf> {
        let dir = self.saved_folder()?;
        let file = self.prefs.last_file.clone().filter(|f| f.parent() == Some(dir.as_path()));
        Some(file.unwrap_or(dir))
    }

    pub(crate) fn note_opened(&mut self, dir: &Path) {
        if self.prefs.remember {
            // The folder left keeps the look it had; the one opened gets its own back, if it has
            // one (otherwise the look carries on).
            if let Some(old) = self.prefs.last.clone().filter(|o| o != dir) {
                let v = self.look_json();
                keep_look(&mut self.prefs.looks, &old, v);
            }
            if let Some(v) = self.prefs.looks.iter().find(|(k, _)| k == dir).map(|(_, v)| v.clone()) {
                self.apply_look(&v);
            }
        }
        self.prefs.last = Some(dir.to_path_buf());
        if self.prefs.remember {
            add_recent(&mut self.prefs.recent, dir);
        }
    }

    /// The image's look, as kept for a folder.
    fn look_json(&self) -> Value {
        let l = &self.pic.disp.image;
        json!({"colormap": l.cmap.key(), "black": l.lo_pct, "white": l.hi_pct, "gamma": l.gamma, "log": l.log})
    }

    fn apply_look(&mut self, v: &Value) {
        let l = &mut self.pic.disp.image;
        if self.args.cmap.is_none() {
            if let Some(c) = v["colormap"].as_str().and_then(Colormap::from_key).filter(|c| c.family() == Family::Sequential) {
                l.cmap = c;
            }
        }
        let num = |k: &str| v[k].as_f64().filter(|x| x.is_finite()).map(|x| x as f32);
        if let (Some(lo), Some(hi)) = (num("black"), num("white")) {
            (l.lo_pct, l.hi_pct) = (lo.clamp(0.0, 100.0), hi.clamp(0.0, 100.0));
        }
        if let Some(g) = num("gamma") {
            l.gamma = g.clamp(0.2, 3.0);
        }
        l.log = v["log"].as_bool().unwrap_or(false);
    }

    fn settings_json(&self) -> String {
        let text = |p: &PathBuf| p.to_string_lossy().into_owned();
        let mut kept = self.prefs.looks.clone();
        if let Some(d) = &self.prefs.last {
            keep_look(&mut kept, d, self.look_json());
        }
        let looks: Vec<Value> = kept.iter().map(|(k, v)| json!([text(k), v])).collect();
        let v = json!({
            "version": 1,
            "last_folder": self.prefs.last.as_ref().map(text),
            "recent": self.prefs.recent.iter().map(text).collect::<Vec<_>>(),
            "recent_filters": self.prefs.recent_filters.iter().map(text).collect::<Vec<_>>(),
            "last_file": self.sel_entry().map(|e| e.path.clone()).or_else(|| self.prefs.last_file.clone()).as_ref().map(text),
            "layers": self.layers.saved_json(),
            "folder_looks": looks,
            "view": {
                "grid": self.browser.grid,
                "columns": self.browser.grid_cols,
                "sort": self.browser.sort.key(),
                "subfolders": self.browser.recursive,
                "side_bar": self.show_side,
                "right_column": self.col.open,
                "graph_face": self.layers.pick.graph_face,
                "colormap": self.pic.disp.image.cmap.key(),
                "fft_colormap": self.pic.disp.fft.cmap.key(),
                "residual_colormap": self.pic.disp.image.residual.cmap.key(),
                "fft_residual_colormap": self.pic.disp.fft.residual.cmap.key(),
                "dark": self.pal.dark,
            },
        });
        serde_json::to_string_pretty(&v).unwrap_or_default()
    }

    /// Each frame: results of disk work, and saving settings when they have changed.
    pub(crate) fn prefs_step(&mut self) {
        while let Ok(d) = self.prefs.done.try_recv() {
            match d {
                Done::Count(n, b) => self.prefs.count = Some((n, b)),
                Done::Note(s) => self.prefs.note = Some(s),
                Done::ThumbsFailed(s) => {
                    self.prefs.save_thumbs = false;
                    self.prefs.note = Some(s);
                }
                Done::Moved(to) => {
                    self.prefs.chosen = to;
                    self.prefs.note = Some("Moved".into());
                }
            }
        }
        if let Some(t) = &mut self.prefs.picking {
            match t.poll() {
                Poll::Running => {}
                Poll::Done(picked) => {
                    self.prefs.picking = None;
                    if let Some(d) = picked {
                        self.prefs.send(Job::Move(Some(d)));
                    }
                }
                Poll::Lost => self.prefs.picking = None,
            }
        }
        let now = Instant::now();
        if self.prefs.remember && now >= self.prefs.next_check {
            self.prefs.next_check = now + Duration::from_secs(1);
            self.save_settings();
        }
    }

    fn save_settings(&mut self) {
        let s = self.settings_json();
        if s != self.prefs.written {
            self.prefs.send(Job::Write(s.clone()));
            self.prefs.written = s;
        }
    }

    /// On closing: save the last changes and let any disk work finish.
    pub(crate) fn prefs_exit(&mut self) {
        if self.prefs.remember {
            self.save_settings();
        }
        self.prefs.jobs = None;
        if let Some(t) = self.prefs.thread.take() {
            let _ = t.join();
        }
    }

    pub(crate) fn open_settings(&mut self) {
        self.prefs.show = true;
        self.prefs.note = None;
        self.prefs.send(Job::Count);
    }

    pub(crate) fn set_remember(&mut self, on: bool) {
        self.prefs.remember = on;
        if on {
            if let Some(d) = self.prefs.last.clone() {
                add_recent(&mut self.prefs.recent, &d);
            }
            self.prefs.written.clear();
            self.save_settings();
        } else {
            self.prefs.recent.clear();
            self.prefs.recent_filters.clear();
            self.prefs.written.clear();
            self.prefs.send(Job::DeleteSettings);
            self.forget_if_nothing_saved();
        }
    }

    /// A filters file saved or loaded, newest first in Recent filters.
    pub(crate) fn keep_recent_filters(&mut self, file: &Path) {
        add_recent_filters(&mut self.prefs.recent_filters, file);
    }

    pub(crate) fn set_save_thumbs(&mut self, on: bool) {
        self.prefs.save_thumbs = on;
        self.prefs.send(if on { Job::ThumbsOn } else { Job::ThumbsOff });
        if !on {
            self.forget_if_nothing_saved();
        }
    }

    /// With both options off nothing is left on disk, including the record of a chosen folder.
    fn forget_if_nothing_saved(&mut self) {
        if !self.prefs.remember && !self.prefs.save_thumbs {
            self.prefs.send(Job::Forget);
            self.prefs.chosen = None;
        }
    }

    /// Choose a folder for the settings and thumbnails with the system's dialog.
    fn pick_store(&mut self) {
        if self.prefs.picking.is_some() {
            return;
        }
        self.prefs.picking = Some(crate::jobs::ask(&self.ctx, rfd::AsyncFileDialog::new().pick_folder()));
    }

    pub(crate) fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.prefs.show {
            return;
        }
        let p = self.pal;
        let small = |s: String| RichText::new(s).size(11.5).color(p.text3);
        let (scripted, test_cache) = (self.prefs.scripted, self.prefs.test_cache);
        let (mut remember, mut thumbs) = (self.prefs.remember, self.prefs.save_thumbs);
        let count = self.prefs.count;
        let confirm = self.prefs.confirm;
        let note = self.prefs.note.clone();
        let (mut ask, mut empty, mut delete, mut keep) = (None, false, false, false);
        let (mut remember_on, mut thumbs_on_now) = (false, false);
        let mut open = true;
        let mut dark = self.pal.dark;
        let (mut choose, mut usual) = (false, false);
        let place = self.prefs.chosen.clone().or_else(usual_dir).map(|d| d.display().to_string()).unwrap_or_default();
        let chosen = self.prefs.chosen.is_some();
        egui::Window::new("Settings").open(&mut open).collapsible(false).resizable(false).default_width(480.0).show(ctx, |ui| {
            ui.set_max_width(480.0);
            ui.horizontal(|ui| {
                ui.label("Theme");
                ui.selectable_value(&mut dark, true, "Dark");
                ui.selectable_value(&mut dark, false, "Light");
            });
            ui.add_space(6.0);
            if ui.add_enabled(!scripted, egui::Checkbox::new(&mut remember, "Remember my folders and settings")).changed() {
                if remember { remember_on = true } else { ask = Some(Confirm::Remember) }
            }
            ui.add_space(6.0);
            if ui.add_enabled(!scripted && !test_cache, egui::Checkbox::new(&mut thumbs, "Save thumbnails to disk")).changed() {
                if thumbs { thumbs_on_now = true } else { ask = Some(Confirm::Thumbs) }
            }
            if !test_cache {
                let (n, b) = count.unwrap_or((0, 0));
                ui.horizontal(|ui| {
                    empty = ui.add_enabled(n > 0, egui::Button::new("Empty saved thumbnails")).clicked();
                    ui.label(small(if n > 0 { format!("{n} saved, {}", human_size(b)) } else { "None saved".into() }));
                });
            }
            ui.add_space(6.0);
            ui.add_enabled_ui((remember || thumbs) && !scripted && !test_cache, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Folder");
                    choose = ui.button("Change").clicked();
                    usual = ui.add_enabled(chosen, egui::Button::new("Default")).clicked();
                });
                ui.label(small(place));
            });
            if let Some(c) = confirm {
                ui.add_space(8.0);
                ui.separator();
                let what = match c {
                    Confirm::Remember => "Delete saved settings?".to_string(),
                    Confirm::Thumbs => format!("Delete {} saved thumbnails?", count.unwrap_or((0, 0)).0),
                };
                ui.label(RichText::new(what).color(p.warn));
                ui.horizontal(|ui| {
                    delete = ui.button("Delete").clicked();
                    keep = ui.button("Keep").clicked();
                });
            }
            if let Some(n) = note {
                ui.add_space(6.0);
                ui.label(small(n));
            }
            ui.add_space(8.0);
            ui.separator();
            ui.label(RichText::new("Noise2Void add-on").strong());
            self.n2v_addon_section(ui);
        });
        if choose {
            self.prefs.note = None;
            self.pick_store();
        }
        if usual {
            self.prefs.note = None;
            self.prefs.send(Job::Move(None));
        }
        if dark != self.pal.dark {
            self.pal = if dark { style::DARK } else { style::LIGHT };
            style::apply(ctx, &self.pal);
        }
        if remember_on {
            self.prefs.note = None;
            self.set_remember(true);
        }
        if thumbs_on_now {
            self.prefs.note = None;
            self.set_save_thumbs(true);
        }
        if ask.is_some() {
            self.prefs.confirm = ask;
            self.prefs.note = None;
            self.prefs.send(Job::Count);
        }
        if empty {
            self.prefs.send(Job::EmptyThumbs);
        }
        if delete {
            match self.prefs.confirm.take() {
                Some(Confirm::Remember) => self.set_remember(false),
                Some(Confirm::Thumbs) => self.set_save_thumbs(false),
                None => {}
            }
        }
        if keep {
            self.prefs.confirm = None;
        }
        if !open {
            self.prefs.show = false;
            self.prefs.confirm = None;
        }
    }
}

/// Most folders whose look is kept.
const MAX_LOOKS: usize = 100;

/// `dir`'s look, kept as the most recent; the oldest dropped past `MAX_LOOKS`.
fn keep_look(looks: &mut Vec<(PathBuf, Value)>, dir: &Path, v: Value) {
    looks.retain(|(k, _)| k != dir);
    looks.push((dir.to_path_buf(), v));
    if looks.len() > MAX_LOOKS {
        looks.remove(0);
    }
}

fn add_recent(list: &mut Vec<PathBuf>, dir: &Path) {
    keep_newest(list, dir, MAX_RECENT);
}

/// `path` first in the list, once; the oldest dropped past `most`.
fn keep_newest(list: &mut Vec<PathBuf>, path: &Path, most: usize) {
    list.retain(|d| d != path);
    list.insert(0, path.to_path_buf());
    list.truncate(most);
}

/// `file` as the newest of the filters files last saved or loaded, and those whose file has gone dropped.
fn add_recent_filters(list: &mut Vec<PathBuf>, file: &Path) {
    keep_newest(list, file, MAX_RECENT_FILTERS);
    list.retain(|p| p.is_file());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ninth_filters_file_pushes_out_the_first_and_a_file_that_has_gone_leaves() {
        let dir = std::env::temp_dir().join(format!("fsb_recent_filters_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let files: Vec<PathBuf> = (0..9).map(|i| dir.join(format!("f{i}.json"))).collect();
        for f in &files {
            std::fs::write(f, "{}").unwrap();
        }
        let mut list = vec![];
        for f in &files {
            add_recent_filters(&mut list, f);
        }
        assert_eq!(list.len(), MAX_RECENT_FILTERS);
        assert_eq!(list[0], files[8]);
        assert!(!list.contains(&files[0]));
        // One loaded again is the newest, once.
        add_recent_filters(&mut list, &files[3]);
        assert_eq!(list[0], files[3]);
        assert_eq!(list.iter().filter(|p| **p == files[3]).count(), 1);
        // A file that has gone leaves at the next one saved.
        std::fs::remove_file(&files[5]).unwrap();
        add_recent_filters(&mut list, &files[1]);
        assert!(!list.contains(&files[5]));
        assert_eq!(list.len(), MAX_RECENT_FILTERS - 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn each_folder_keeps_one_look_and_the_oldest_go_first() {
        let mut looks = vec![];
        for i in 0..MAX_LOOKS + 5 {
            keep_look(&mut looks, Path::new(&format!("/f{i}")), json!(i));
        }
        assert_eq!(looks.len(), MAX_LOOKS);
        assert_eq!(looks[0].0, PathBuf::from("/f5"));
        keep_look(&mut looks, Path::new("/f5"), json!("again"));
        assert_eq!(looks.len(), MAX_LOOKS);
        assert_eq!(looks.last().unwrap(), &(PathBuf::from("/f5"), json!("again")));
    }

    #[test]
    fn the_settings_folder_follows_the_operating_system() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |n: &str| pairs.iter().find(|p| p.0 == n).map(|p| PathBuf::from(p.1));
        let all: &[(&str, &str)] = &[("LOCALAPPDATA", "/lad"), ("HOME", "/home/a"), ("XDG_CONFIG_HOME", "/xdg")];
        assert_eq!(settings_base("windows", env(all)), Some(PathBuf::from("/lad")));
        assert_eq!(settings_base("macos", env(all)), Some(PathBuf::from("/home/a").join("Library/Application Support")));
        assert_eq!(settings_base("linux", env(all)), Some(PathBuf::from("/xdg")));
        // A relative path would put settings wherever the program was started from.
        assert_eq!(settings_base("linux", env(&[("HOME", "/home/a"), ("XDG_CONFIG_HOME", "relative")])), Some(PathBuf::from("/home/a").join(".config")));
        assert_eq!(settings_base("linux", env(&[("XDG_CONFIG_HOME", "relative")])), None);
    }

    #[test]
    fn moving_takes_the_files_along_and_moving_back_forgets_the_choice() {
        let root = std::env::temp_dir().join(format!("stem_prefs_move_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let usual = root.join("usual").join(crate::identity::folder_name(std::env::consts::OS));
        let usual_thumbs = usual.join("thumbs");
        let chosen = root.join("chosen");
        fs::create_dir_all(&usual_thumbs).unwrap();
        fs::create_dir_all(&chosen).unwrap();
        fs::write(usual.join("settings.json"), "{}").unwrap();
        fs::write(usual_thumbs.join(MARKER), "").unwrap();
        let thumb = "0123456789abcdef.thumb";
        fs::write(usual_thumbs.join(thumb), "x").unwrap();
        let cache = Cache::in_memory(64);
        let mut dir = usual_thumbs.clone();

        move_store(&cache, &mut dir, Some(chosen.clone()), &usual, usual_thumbs.clone()).unwrap();
        assert_eq!(chosen_in(&usual), Some(chosen.clone()));
        assert_eq!(dir, chosen.join("thumbs"));
        assert!(chosen.join("settings.json").is_file() && chosen.join("thumbs").join(thumb).is_file());
        assert!(thumbs_on(&dir));
        assert!(!usual.join("settings.json").exists() && !usual_thumbs.exists(), "nothing left at the usual place");

        move_store(&cache, &mut dir, None, &usual, usual_thumbs.clone()).unwrap();
        assert_eq!(chosen_in(&usual), None);
        assert!(!usual.join(POINTER).exists());
        assert!(usual.join("settings.json").is_file() && usual_thumbs.join(thumb).is_file());
        assert!(!chosen.join("settings.json").exists() && !chosen.join("thumbs").exists());
        let _ = fs::remove_dir_all(&root);
    }
}
