//! Moving between folders: history, the clickable path, the system's open dialogs, dropped files
//! and the background work that lists folders.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

use fsb_engine::listing::{self, Listing, Watch};
use fsb_engine::task::Poll;
use eframe::egui::{self, Color32, Key, Modifiers, PointerButton, Rect, RichText, Sense, Stroke, StrokeKind};

use crate::style::Pal;
use crate::{App, strip_unc};

const MAX_HISTORY: usize = 200;

// ---------------------------------------------------------------- listing in the background

pub(crate) enum ListReq {
    Open { generation: u64, path: PathBuf, recursive: bool },
    Watch { generation: u64, watch: Watch, took: Duration },
}

pub(crate) enum ListRes {
    Opened { generation: u64, dir: PathBuf, listing: Listing, ms: f64, file: Option<PathBuf> },
    Failed { generation: u64, path: PathBuf, message: String },
    Changed { generation: u64, listing: Listing },
    /// The folder being watched can't be read just now (a network share or a drive gone for a
    /// moment): the listing stays, and it is checked again less often.
    Unreachable { generation: u64, message: String },
    /// It can be read again.
    Reachable { generation: u64 },
}

/// Plain words for why a folder can't be opened.
fn explain(e: &io::Error) -> String {
    match e.kind() {
        io::ErrorKind::NotFound => "Folder not found".into(),
        io::ErrorKind::PermissionDenied => "No permission".into(),
        _ => format!("Can't open: {e}"),
    }
}

/// How long to wait between checks for new files: longer for folders that are slow to list.
fn poll_gap(took: Duration) -> Duration {
    (took * 20).clamp(Duration::from_secs(1), Duration::from_secs(60))
}

/// Whether the path is a folder, and if it's a file, its folder. The file itself is never
/// opened, so an online-only file is not downloaded.
fn locate(path: &Path) -> io::Result<(PathBuf, Option<PathBuf>)> {
    let m = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        // An image file that has gone (the one selected last time): its folder.
        Err(e) => {
            let parent = path.parent().filter(|q| !q.as_os_str().is_empty() && fsb_engine::reader::is_image_file(path));
            let Some(parent) = parent else { return Err(e) };
            std::fs::read_dir(parent)?;
            return Ok((parent.to_path_buf(), None));
        }
    };
    let is_dir = m.is_dir() || (m.is_symlink() && std::fs::metadata(path)?.is_dir());
    if is_dir {
        std::fs::read_dir(path)?;
        return Ok((path.to_path_buf(), None));
    }
    let parent = path.parent().filter(|q| !q.as_os_str().is_empty()).ok_or(io::ErrorKind::NotFound)?;
    std::fs::read_dir(parent)?;
    Ok((parent.to_path_buf(), Some(path.to_path_buf())))
}

/// Starts the listing thread. Each folder is listed on its own short-lived thread, so a slow or
/// disconnected drive holds up neither the window nor the next folder asked for.
pub(crate) fn spawn_lister(wake: impl Fn() + Send + Sync + 'static) -> (Sender<ListReq>, Receiver<ListRes>) {
    let (req_tx, req_rx) = channel();
    let (res_tx, res_rx) = channel();
    let back = req_tx.clone();
    let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(wake);
    std::thread::Builder::new().name("lister".into()).spawn(move || lister(req_rx, res_tx, back, wake)).unwrap();
    (req_tx, res_rx)
}

fn lister(rx: Receiver<ListReq>, tx: Sender<ListRes>, back: Sender<ListReq>, wake: Arc<dyn Fn() + Send + Sync>) {
    let latest = Arc::new(AtomicU64::new(0));
    let mut watch: Option<(u64, Watch)> = None;
    let mut gap = Duration::from_secs(1);
    // The watched folder couldn't be read at the last check.
    let mut unreachable = false;
    loop {
        match rx.recv_timeout(gap) {
            Ok(ListReq::Open { generation, path, recursive }) => {
                latest.store(generation, Ordering::Relaxed);
                watch = None;
                let (latest, tx, back, wake) = (latest.clone(), tx.clone(), back.clone(), wake.clone());
                let _ = std::thread::Builder::new().name("list-folder".into()).spawn(move || {
                    let t = Instant::now();
                    match locate(&path) {
                        Err(e) => {
                            let _ = tx.send(ListRes::Failed { generation, path, message: explain(&e) });
                        }
                        Ok((dir, file)) => {
                            let Some(l) = listing::list_while(&dir, recursive, &|| latest.load(Ordering::Relaxed) == generation) else { return };
                            let took = t.elapsed();
                            let _ = back.send(ListReq::Watch { generation, watch: Watch::new(dir.clone(), recursive, &l), took });
                            let _ = tx.send(ListRes::Opened { generation, dir, listing: l, ms: took.as_secs_f64() * 1e3, file });
                        }
                    }
                    wake();
                });
            }
            Ok(ListReq::Watch { generation, watch: w, took }) => {
                if generation == latest.load(Ordering::Relaxed) {
                    watch = Some((generation, w));
                    gap = poll_gap(took);
                    unreachable = false;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                let Some((generation, w)) = &mut watch else { continue };
                let generation = *generation;
                // A folder that can't be read for a moment, or only in part, keeps its listing and
                // its watch: it is tried again, less often, and the window says so. Only opening it
                // can fail.
                let t = Instant::now();
                let changed = match std::fs::read_dir(&w.dir).map_err(|e| explain(&e)).and_then(|_| w.poll()) {
                    Ok(c) => c,
                    Err(message) => {
                        if !unreachable {
                            unreachable = true;
                            let _ = tx.send(ListRes::Unreachable { generation, message });
                            wake();
                        }
                        gap = (gap * 2).clamp(Duration::from_secs(2), Duration::from_secs(60));
                        continue;
                    }
                };
                if std::mem::take(&mut unreachable) {
                    let _ = tx.send(ListRes::Reachable { generation });
                    wake();
                }
                gap = poll_gap(t.elapsed());
                if let Some(l) = changed {
                    let _ = tx.send(ListRes::Changed { generation, listing: l });
                    wake();
                }
            }
            Err(RecvTimeoutError::Disconnected) => return,
        }
    }
}

// ---------------------------------------------------------------- paths

/// Whether listing `path` leaves the folder on screen, `now`: not when it is the same one again.
fn another_folder(now: Option<&Path>, path: &Path) -> bool {
    now != Some(path)
}

/// A full, readable path. Doesn't touch the disk, so it can't stall on a disconnected drive.
pub(crate) fn tidy(p: PathBuf) -> PathBuf {
    strip_unc(std::path::absolute(&p).unwrap_or(p))
}

/// Each folder on the way to `p`, outermost first, with the name to show for it.
fn crumbs(p: &Path) -> Vec<(String, PathBuf)> {
    let mut v: Vec<(String, PathBuf)> = p
        .ancestors()
        .filter(|a| !a.as_os_str().is_empty())
        .map(|a| (a.file_name().map_or_else(|| a.to_string_lossy().into_owned(), |n| n.to_string_lossy().into_owned()), a.to_path_buf()))
        .collect();
    v.reverse();
    v
}

/// What was typed or pasted as a path: quotes from "Copy as path" removed, and relative to the
/// folder that's open.
fn typed_path(text: &str, current: Option<&PathBuf>) -> Option<PathBuf> {
    let t = text.trim().trim_matches('"').trim();
    if t.is_empty() {
        return None;
    }
    let t = if cfg!(windows) && t.len() == 2 && t.ends_with(':') { format!("{t}\\") } else { t.to_string() };
    let p = PathBuf::from(t);
    Some(tidy(match current {
        Some(c) if !p.is_absolute() => c.join(p),
        _ => p,
    }))
}

// ---------------------------------------------------------------- drawing helpers

fn folder_icon(pt: &egui::Painter, r: Rect, c: Color32) {
    let (w, h) = (r.width(), r.height());
    let tab = Rect::from_min_size(r.min + egui::vec2(0.0, h * 0.08), egui::vec2(w * 0.42, h * 0.24));
    let body = Rect::from_min_max(r.min + egui::vec2(0.0, h * 0.2), r.max - egui::vec2(0.0, h * 0.06));
    pt.rect_filled(tab, 2.0, c);
    pt.rect_filled(body, 2.0, c);
}

/// A subfolder in the grid: same size as an image tile.
pub(crate) fn folder_tile(ui: &egui::Ui, rect: Rect, resp: &egui::Response, name: &str, sel: bool, p: &Pal, img_h: f32) {
    let pt = ui.painter();
    let img = Rect::from_min_size(rect.min, egui::vec2(rect.width(), img_h));
    pt.rect_filled(img, 4.0, p.bg3);
    let s = (img.width().min(img.height()) * 0.44).max(16.0);
    folder_icon(pt, Rect::from_center_size(img.center(), egui::vec2(s, s * 0.82)), p.text3);
    if sel {
        pt.rect_stroke(img, 4.0, Stroke::new(2.0, p.accent), StrokeKind::Outside);
    } else if resp.hovered() {
        pt.rect_stroke(img, 4.0, Stroke::new(1.0, p.line2), StrokeKind::Outside);
    }
    let font = egui::FontId::proportional(11.5);
    let col = if sel { p.text } else { p.text2 };
    let mut g = pt.layout_no_wrap(name.to_string(), font.clone(), col);
    if g.size().x > rect.width() {
        let n: Vec<char> = name.chars().collect();
        let keep = ((rect.width() / 6.5) as usize).max(6);
        if n.len() > keep {
            let short = format!("{}…{}", n[..keep / 2].iter().collect::<String>(), n[n.len() - keep / 2..].iter().collect::<String>());
            g = pt.layout_no_wrap(short, font, col);
        }
    }
    pt.galley(egui::pos2(rect.center().x - g.size().x / 2.0, img.bottom() + 2.0), g, Color32::WHITE);
}

/// A subfolder in the list.
pub(crate) fn folder_row(ui: &egui::Ui, rect: Rect, resp: &egui::Response, name: &str, sel: bool, p: &Pal) {
    let pt = ui.painter();
    if sel {
        pt.rect_filled(rect, 3.0, p.accent_bg);
    } else if resp.hovered() {
        pt.rect_filled(rect, 3.0, p.hover);
    }
    let ic = Rect::from_min_size(rect.min + egui::vec2(6.0, 7.0), egui::vec2(24.0, 20.0));
    folder_icon(pt, ic, p.text3);
    pt.text(egui::pos2(ic.right() + 10.0, rect.center().y), egui::Align2::LEFT_CENTER, name, egui::FontId::proportional(12.5), if sel { p.text } else { p.text2 });
}

pub(crate) fn dir_name(d: &Path) -> String {
    d.file_name().map_or_else(|| d.to_string_lossy().into_owned(), |n| n.to_string_lossy().into_owned())
}

// ---------------------------------------------------------------- moving around

/// A folder as it was left: which file was selected and how far it was scrolled.
#[derive(Clone)]
pub(crate) struct Place {
    pub dir: PathBuf,
    pub file: Option<PathBuf>,
    pub scroll: f32,
}

impl App {
    fn here(&self) -> Option<Place> {
        if self.browser.loading {
            if let Some(r) = &self.browser.restore {
                return Some(r.clone());
            }
        }
        let dir = self.browser.folder.clone()?;
        Some(Place { dir, file: self.sel_entry().map(|e| e.path.clone()), scroll: self.browser.scroll_y })
    }

    /// Start listing a folder (or a file's folder). History is not touched.
    pub(crate) fn load(&mut self, path: PathBuf, restore: Option<Place>) {
        // Another folder's files and image go at once: they stayed on screen, and could be
        // opened, until the new listing arrived.
        if another_folder(self.browser.folder.as_deref(), &path) {
            self.browser.set_files(Listing { files: vec![], dirs: vec![] }, false);
            self.clear_shown();
        }
        self.browser.open_gen += 1;
        self.browser.restore = restore;
        self.browser.quiet_open = false;
        self.browser.loading = true;
        self.browser.list_error = None;
        self.browser.list_warning = None;
        self.browser.sel_dir = None;
        self.browser.path_text = path.to_string_lossy().into_owned();
        self.browser.folder = Some(path.clone());
        self.browser.open_at = Some(Instant::now());
        let _ = self.browser.list_tx.send(ListReq::Open { generation: self.browser.open_gen, path, recursive: self.browser.recursive });
    }

    /// Go to a folder or file, as a new step in the history.
    pub(crate) fn go(&mut self, path: PathBuf) {
        let path = tidy(path);
        if !self.browser.loading && self.browser.list_error.is_none() && self.browser.folder.as_ref() == Some(&path) {
            return;
        }
        if self.browser.from.is_none() {
            self.browser.from = self.here();
        }
        self.load(path, None);
    }

    /// List the same folder again, keeping the selection and scroll position.
    pub(crate) fn reload(&mut self) {
        if let Some(pl) = self.here() {
            self.load(pl.dir.clone(), Some(pl));
        }
    }

    pub(crate) fn can_up(&self) -> bool {
        self.browser.folder.as_ref().and_then(|f| f.parent()).is_some_and(|q| !q.as_os_str().is_empty())
    }

    pub(crate) fn go_back(&mut self) {
        if let Some(f) = self.browser.from.take() {
            // A move still on its way is called off.
            self.load(f.dir.clone(), Some(f));
            return;
        }
        let Some(to) = self.browser.back.pop() else { return };
        if let Some(h) = self.here() {
            self.browser.forward.push(h);
        }
        self.load(to.dir.clone(), Some(to));
    }

    pub(crate) fn go_forward(&mut self) {
        let Some(to) = self.browser.forward.pop() else { return };
        if let Some(h) = self.browser.from.take().or_else(|| self.here()) {
            self.browser.back.push(h);
        }
        self.load(to.dir.clone(), Some(to));
    }

    /// Up one folder, with the folder just left picked out.
    pub(crate) fn go_up(&mut self) {
        if !self.can_up() {
            return;
        }
        let Some(cur) = self.browser.folder.clone() else { return };
        let Some(parent) = cur.parent().map(Path::to_path_buf) else { return };
        self.go(parent);
        self.browser.sel_dir = Some(cur);
    }

    fn settle_history(&mut self, now_at: &Path) {
        if let Some(from) = self.browser.from.take() {
            if from.dir != now_at {
                self.browser.back.push(from);
                if self.browser.back.len() > MAX_HISTORY {
                    self.browser.back.remove(0);
                }
                self.browser.forward.clear();
            }
        }
    }

    fn find_file(&self, want: &Path) -> Option<usize> {
        let name = want.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        self.browser.order
            .iter()
            .position(|&i| self.browser.files[i].path == want)
            .or_else(|| self.browser.order.iter().position(|&i| self.browser.files[i].sub.is_empty() && self.browser.files[i].name.eq_ignore_ascii_case(&name)))
    }

    pub(crate) fn on_opened(&mut self, dir: PathBuf, l: Listing, ms: f64, file: Option<PathBuf>) {
        self.browser.loading = false;
        self.browser.list_error = None;
        self.browser.list_ms = ms;
        self.browser.restore_scroll = None;
        self.browser.quiet_open = false;
        self.note_opened(&dir);
        self.settle_history(&dir);
        self.browser.path_text = dir.to_string_lossy().into_owned();
        self.browser.folder = Some(dir);
        self.browser.set_files(l, false);
        let place = self.browser.restore.take();
        let keep_dir = self.browser.sel_dir.take();
        let want = place.as_ref().and_then(|pl| pl.file.clone()).or_else(|| file.clone());
        let mut pos = want.as_deref().and_then(|w| self.find_file(w));
        if pos.is_none() && file.is_some() && !self.browser.filter.is_empty() {
            // The file asked for is hidden by the filter.
            self.browser.filter.clear();
            self.browser.reorder();
            pos = want.as_deref().and_then(|w| self.find_file(w));
        }
        let named = self.args.select_name.take().and_then(|n| self.browser.order.iter().position(|&i| self.browser.files[i].name == n));
        let first = pos.or(named).or(self.args.select.take()).unwrap_or(0);
        self.browser.scroll_to = Some(0.0);
        if self.browser.order.is_empty() {
            self.clear_shown();
        } else {
            self.select(first);
            if first == 0 {
                self.browser.scroll_sel_later = false;
            }
        }
        if let Some(pl) = place {
            self.browser.restore_scroll = Some(pl.scroll);
            self.browser.scroll_to = None;
            self.browser.scroll_sel_later = false;
        }
        self.browser.sel_dir = keep_dir;
        self.dev.listed(ms);
    }

    pub(crate) fn on_failed(&mut self, path: PathBuf, message: String) {
        self.browser.loading = false;
        self.browser.restore = None;
        if std::mem::take(&mut self.browser.quiet_open) {
            // The folder remembered from last time has gone: start empty.
            self.browser.from = None;
            self.browser.folder = None;
            self.browser.path_text.clear();
            return;
        }
        self.settle_history(&path);
        self.browser.path_text = path.to_string_lossy().into_owned();
        self.browser.folder = Some(path);
        self.browser.scroll_y = 0.0;
        self.browser.restore_scroll = None;
        self.browser.list_error = Some(message);
        self.browser.set_files(Listing { files: vec![], dirs: vec![] }, false);
        self.clear_shown();
    }

    fn clear_shown(&mut self) {
        self.browser.sel = None;
        self.browser.held = None;
        self.shown = None;
        self.pending = None;
        self.playing = false;
        self.loader.want(Vec::new());
    }

    pub(crate) fn open_sel_dir(&mut self) {
        if let Some(d) = self.browser.sel_dir.clone().filter(|d| self.browser.dirs.contains(d)) {
            self.go(d);
        }
    }

    /// The mouse's back and forward buttons, and Enter on a subfolder picked out. The keys for
    /// moving between folders are in `commands.rs`.
    pub(crate) fn nav_keys(&mut self, ctx: &egui::Context) {
        let nothing_focused = ctx.memory(|m| m.focused()).is_none();
        let (back, forward, enter) = ctx.input_mut(|i| {
            let enter = nothing_focused && self.browser.sel_dir.is_some() && i.consume_key(Modifiers::NONE, Key::Enter);
            (i.pointer.button_pressed(PointerButton::Extra1), i.pointer.button_pressed(PointerButton::Extra2), enter)
        });
        if back {
            self.go_back();
        }
        if forward {
            self.go_forward();
        }
        if enter {
            self.open_sel_dir();
        }
    }

    // ------------------------------------------------------------ dialogs and dropped files

    fn dialog(&self) -> rfd::AsyncFileDialog {
        let d = rfd::AsyncFileDialog::new();
        match self.browser.folder.as_ref().filter(|_| self.browser.list_error.is_none()) {
            Some(f) => d.set_directory(f),
            None => d,
        }
    }

    pub(crate) fn pick_folder(&mut self) {
        if self.browser.picking.is_none() {
            self.browser.picking = Some(crate::jobs::ask(&self.ctx, self.dialog().pick_folder()));
        }
    }

    pub(crate) fn pick_file(&mut self) {
        if self.browser.picking.is_none() {
            let d = self.dialog().add_filter("Microscope images", &fsb_engine::formats::extensions()).add_filter("All files", &["*"]);
            self.browser.picking = Some(crate::jobs::ask(&self.ctx, d.pick_file()));
        }
    }

    /// Results of the open dialogs, and anything dropped on the window.
    pub(crate) fn nav_step(&mut self, ctx: &egui::Context) {
        if let Some(t) = &mut self.browser.picking {
            match t.poll() {
                Poll::Running => {}
                Poll::Done(picked) => {
                    self.browser.picking = None;
                    if let Some(p) = picked {
                        self.go(p);
                    }
                }
                Poll::Lost => self.browser.picking = None,
            }
        }
        if let Some(p) = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf())) {
            self.go(p);
        }
        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let r = ctx.content_rect();
            let pt = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop_hint")));
            pt.rect_filled(r, 0.0, Color32::from_black_alpha(150));
            pt.text(r.center(), egui::Align2::CENTER_CENTER, "Drop to open", egui::FontId::proportional(24.0), Color32::WHITE);
        }
    }

    // ------------------------------------------------------------ the top of the left panel

    pub(crate) fn nav_buttons(&mut self, ui: &mut egui::Ui) {
        let button = |ui: &mut egui::Ui, text: &str, on: bool, tip: &str| {
            ui.add_enabled(on, egui::Button::new(RichText::new(text).size(14.0)).min_size(egui::vec2(28.0, 22.0))).on_hover_text(tip).on_disabled_hover_text(tip).clicked()
        };
        if button(ui, "←", !self.browser.back.is_empty() || self.browser.from.is_some(), &crate::style::keys("Back (Alt+Left or Backspace)")) {
            self.go_back();
        }
        if button(ui, "→", !self.browser.forward.is_empty(), &crate::style::keys("Forward (Alt+Right)")) {
            self.go_forward();
        }
        if button(ui, "↑", self.can_up(), &crate::style::keys("Up one folder (Alt+Up)")) {
            self.go_up();
        }
        if ui.add(egui::Button::new(RichText::new(if ui.available_width() < 150.0 { "Open" } else { "Open folder" }).size(12.5)).min_size(egui::vec2(0.0, 22.0))).clicked() {
            self.pick_folder();
        }
    }

    /// The path: click a part to go there; click the empty part (or Ctrl+L) to type or paste one.
    pub(crate) fn path_bar(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        if self.browser.focus_path && !self.browser.editing_path {
            self.browser.editing_path = true;
            self.browser.path_text = self.browser.folder.as_ref().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        }
        if self.browser.editing_path {
            let r = ui.add_sized([ui.available_width(), 24.0], egui::TextEdit::singleline(&mut self.browser.path_text).hint_text("Path").clip_text(true));
            if self.browser.focus_path {
                r.request_focus();
                self.browser.focus_path = false;
            }
            if r.lost_focus() {
                self.browser.editing_path = false;
                if ui.input(|i| i.key_pressed(Key::Enter)) {
                    if let Some(q) = typed_path(&self.browser.path_text, self.browser.folder.as_ref()) {
                        self.go(q);
                    }
                }
            }
            return;
        }
        let w = ui.available_width();
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 24.0), Sense::click());
        ui.painter().rect_filled(rect, 4.0, p.bg3);
        if resp.clicked() {
            self.browser.focus_path = true;
        }
        let Some(folder) = self.browser.folder.clone() else {
            ui.painter().text(rect.left_center() + egui::vec2(8.0, 0.0), egui::Align2::LEFT_CENTER, "No folder open", egui::FontId::proportional(12.0), p.text3);
            return;
        };
        let parts = crumbs(&folder);
        let font = egui::FontId::proportional(12.0);
        let painter = ui.painter_at(rect);
        let sep_w = 12.0;
        let pad = 4.0;
        let galleys: Vec<_> = parts.iter().map(|(n, _)| painter.layout_no_wrap(n.clone(), font.clone(), p.text2)).collect();
        // As many of the innermost folders as fit, leaving some empty space to click on.
        let room = w - 34.0;
        let mut used = 0.0;
        let mut first = parts.len();
        for i in (0..parts.len()).rev() {
            let cw = galleys[i].size().x + 2.0 * pad + sep_w;
            if first < parts.len() && used + cw > room {
                break;
            }
            used += cw;
            first = i;
        }
        let mut x = rect.left() + 2.0;
        let mut target = None;
        if first > 0 {
            let r = Rect::from_min_size(egui::pos2(x, rect.top()), egui::vec2(18.0, rect.height()));
            let hit = ui.interact(r, ui.scope_id().with("crumb_more"), Sense::click()).on_hover_text(parts[first - 1].1.to_string_lossy());
            if hit.hovered() {
                painter.rect_filled(r, 3.0, p.hover);
            }
            painter.text(r.center(), egui::Align2::CENTER_CENTER, "…", font.clone(), p.text2);
            if hit.clicked() {
                target = Some(parts[first - 1].1.clone());
            }
            x = r.right();
        }
        for i in first..parts.len() {
            if i > first || first > 0 {
                painter.text(egui::pos2(x + sep_w / 2.0, rect.center().y), egui::Align2::CENTER_CENTER, "›", font.clone(), p.text3);
                x += sep_w;
            }
            let g = galleys[i].clone();
            let r = Rect::from_min_size(egui::pos2(x, rect.top()), egui::vec2(g.size().x + 2.0 * pad, rect.height()));
            let hit = ui.interact(r, ui.scope_id().with(("crumb", i)), Sense::click()).on_hover_text(parts[i].1.to_string_lossy());
            if hit.hovered() {
                painter.rect_filled(r, 3.0, p.hover);
            }
            let last = i + 1 == parts.len();
            painter.text(r.center(), egui::Align2::CENTER_CENTER, &parts[i].0, font.clone(), if last { p.text } else { p.text2 });
            if hit.clicked() {
                target = Some(parts[i].1.clone());
            }
            x = r.right();
        }
        if let Some(t) = target {
            self.go(t);
        }
    }

    /// Message in the left panel when there's nothing to list. True if one was shown.
    pub(crate) fn list_message(&mut self, ui: &mut egui::Ui) -> bool {
        let p = self.pal;
        if let Some(w) = self.browser.list_warning.as_ref().filter(|_| self.browser.list_error.is_none()) {
            ui.add(egui::Label::new(RichText::new(w).size(11.5).color(p.warn)).wrap());
        }
        if self.browser.folder.is_none() {
            // The path above already says no folder is open.
            self.browser.visible = 0..0;
            self.browser.view_rows = 0..0;
            return true;
        }
        let text = if let Some(e) = &self.browser.list_error {
            Some((e.clone(), p.warn))
        } else if self.browser.loading {
            if self.browser.files.is_empty() && self.browser.dirs.is_empty() {
                ui.ctx().request_repaint_after(Duration::from_millis(100));
                Some(("Reading folder…".to_string(), p.text3))
            } else {
                None
            }
        } else if self.browser.order.is_empty() && self.browser.dirs.is_empty() {
            let s = if self.browser.filter.is_empty() { "No images" } else { "No matches" };
            Some((s.to_string(), p.text3))
        } else {
            None
        };
        let Some((t, c)) = text else { return false };
        self.browser.visible = 0..0;
        self.browser.view_rows = 0..0;
        self.browser.scroll_y = 0.0;
        ui.add_space(16.0);
        ui.vertical_centered(|ui| ui.label(RichText::new(t).color(c)));
        true
    }

    /// The main area when no image is selected: plain when no folder is open.
    pub(crate) fn empty_view(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        if self.browser.folder.is_none() {
            // Nothing open yet: what to do first, and the folders opened lately.
            let area = Rect::from_center_size(rect.center(), egui::vec2(rect.width().min(440.0), rect.height().min(360.0)));
            ui.scope_builder(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::top_down(egui::Align::Center)), |ui| {
                ui.label(RichText::new(crate::identity::NAME).size(22.0).color(p.text));
                ui.add_space(6.0);
                ui.label(RichText::new("Open a folder of images: EMD, DM3 and DM4, TIFF, HyperSpy, 4D-STEM").size(12.5).color(p.text2));
                ui.add_space(14.0);
                if ui.add(egui::Button::new(RichText::new("Open folder…").size(14.0).color(egui::Color32::WHITE)).fill(p.accent).min_size(egui::vec2(180.0, 32.0))).clicked() {
                    self.pick_folder();
                }
                ui.add_space(4.0);
                ui.label(RichText::new("or drop a folder or file on the window").size(11.5).color(p.text3));
                let recent: Vec<PathBuf> = self.prefs.recent.iter().take(6).cloned().collect();
                if !recent.is_empty() {
                    ui.add_space(18.0);
                    ui.label(RichText::new("Recent").size(11.5).color(p.text3));
                    ui.add_space(2.0);
                    for d in recent {
                        let name = d.file_name().map_or_else(|| d.to_string_lossy().into_owned(), |n| n.to_string_lossy().into_owned());
                        if ui.link(RichText::new(name).size(12.5)).on_hover_text(d.to_string_lossy()).clicked() {
                            self.go(d);
                        }
                    }
                }
            });
            return;
        }
        let msg = match &self.browser.list_error {
            Some(e) => e.clone(),
            None if self.browser.loading => "Reading folder…".to_string(),
            None if self.browser.order.is_empty() => "No images".to_string(),
            None => "Choose an image".to_string(),
        };
        let c = if self.browser.list_error.is_some() { p.warn } else { p.text3 };
        ui.painter().text(rect.center() - egui::vec2(0.0, 10.0), egui::Align2::CENTER_CENTER, msg, egui::FontId::proportional(14.0), c);
        if let (Some(_), Some(f)) = (&self.browser.list_error, &self.browser.folder) {
            let g = ui.painter().layout(f.to_string_lossy().into_owned(), egui::FontId::proportional(12.0), p.text3, (rect.width() - 40.0).max(80.0));
            ui.painter().galley(egui::pos2(rect.center().x - g.size().x / 2.0, rect.center().y + 6.0), g, p.text3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder that can't be read for a moment (here renamed away and back) keeps its listing:
    /// the window is told it can't be reached, then that it can again, never that it failed.
    #[test]
    fn a_folder_gone_for_a_moment_is_watched_on() {
        let base = std::env::temp_dir().join(format!("stem_watch_{}", std::process::id()));
        let (dir, away) = (base.join("shown"), base.join("away"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.tif"), b"x").unwrap();
        // A rename can meet a folder that is being read at that moment: try a few times.
        let rename = |a: &Path, b: &Path| {
            for _ in 0..50 {
                if std::fs::rename(a, b).is_ok() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            panic!("can't rename {}", a.display());
        };
        let (tx, rx) = spawn_lister(|| {});
        tx.send(ListReq::Open { generation: 1, path: dir.clone(), recursive: false }).unwrap();
        let next = || rx.recv_timeout(Duration::from_secs(20)).expect("an answer from the lister");
        assert!(matches!(next(), ListRes::Opened { generation: 1, .. }));
        rename(&dir, &away);
        assert!(matches!(next(), ListRes::Unreachable { generation: 1, .. }));
        rename(&away, &dir);
        assert!(matches!(next(), ListRes::Reachable { generation: 1 }));
        let _ = std::fs::remove_dir_all(&base);
    }
}
