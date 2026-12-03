//! The file browser. `Browser` is here, with what it does without drawing: the files listed, the
//! selection, scrolling and the thumbnails. Beside it: its folder bar, grid and list, going to
//! folders, the metadata filter, the small tiles drawn while it is flung, and the Info section.
//!
//! The browser reads nothing of the window's. What it needs is handed to it (the palette, the egui
//! context, the dev build's hooks), and what it wants done elsewhere it returns as `Events`.

pub(crate) mod atlas;
pub(crate) mod browser;
pub(crate) mod info;
pub(crate) mod meta_filter;
pub(crate) mod nav;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

use eframe::egui::{self, TextureHandle, TextureOptions};
use fsb_engine::listing::{Entry, Listing};
use fsb_engine::loader;
use fsb_engine::sched::{Scheduler, Stage, ThumbResult};
use fsb_engine::thumb::ThumbMeta;

use crate::args::Args;
use crate::dev::Dev;
use nav::{ListReq, ListRes, Place};

/// The most files that keep a full-size thumbnail.
const MAX_TEXTURES: usize = 1200;

/// A file's thumbnail.
pub(crate) struct Tile {
    /// Full-size texture (only for tiles that have been on screen), and the stage it shows.
    pub(crate) tex: Option<TextureHandle>,
    pub(crate) tex_stage: Stage,
    /// Best thumbnail so far, as grey pixels, and its stage.
    grey: Option<Arc<fsb_engine::thumb::Thumb>>,
    stage: Stage,
    meta: Option<ThumbMeta>,
    pub(crate) err: Option<String>,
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
pub(crate) struct ThumbStats {
    pub(crate) cache_hits: usize,
    pub(crate) rough: usize,
    pub(crate) full: usize,
    pub(crate) failed: usize,
    pub(crate) ms_rough: f64,
    pub(crate) ms_full: f64,
    pub(crate) ms_cache: f64,
}

/// What the browser asks of the rest of the window, which does each in `App::browser_events`.
pub(crate) enum Event {
    /// A folder's listing has arrived and is shown.
    OpenedFolder(PathBuf),
    /// A file in the grid or the list was clicked.
    FileClicked,
    /// The selection moved to a file: forward in the list or back, or the same file again.
    Selected { forward: bool, same_file: bool },
    /// The selected file changed on disk: read it again.
    ReadAgain,
    /// No file is selected any more: the image goes.
    Cleared,
    /// A file's tile is being dragged, with the pointer here (screen points).
    TileDragged { at: egui::Pos2 },
    /// A file's tile was let go here (screen points).
    TileDropped { path: PathBuf, at: egui::Pos2 },
    /// Add to graph, from the menu of a file's tile.
    AddToGraph { path: PathBuf },
}

/// The events of one call into the browser, in the order they happened.
#[must_use]
#[derive(Default)]
pub(crate) struct Events(pub(crate) Vec<Event>);

impl Events {
    fn push(&mut self, e: Event) {
        self.0.push(e);
    }

    fn add(&mut self, more: Events) {
        self.0.extend(more.0);
    }
}

/// The file browser: the folder open, its files as listed, their small pictures, which file is
/// selected and where the list is scrolled to.
pub(crate) struct Browser {
    /// Makes the thumbnails.
    pub(crate) sched: Scheduler,
    /// Folders to list, and their listings.
    list_tx: Sender<ListReq>,
    list_rx: Receiver<ListRes>,
    pub(crate) folder: Option<PathBuf>,
    path_text: String,
    pub(crate) recursive: bool,
    pub(crate) files: Vec<Arc<Entry>>,
    pub(crate) order: Vec<usize>,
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
    pub(crate) loading: bool,
    list_error: Option<String>,
    /// The folder shown can't be read just now: the listing stays, and it is tried again.
    list_warning: Option<String>,
    picking: Option<fsb_engine::task::Task<Option<PathBuf>>>,
    /// Rows on screen (folders and images), the scroll position, and one to go back to.
    pub(crate) view_rows: std::ops::Range<usize>,
    scroll_y: f32,
    restore_scroll: Option<f32>,
    /// The folder being opened is the one remembered from last time: if it has gone, say nothing.
    quiet_open: bool,
    filter: String,
    /// The metadata filter: the value a file must have.
    meta_want: Option<meta_filter::Want>,
    /// What each file's thumbnail read, kept when its picture is dropped, for the metadata filter.
    metas: HashMap<u64, ThumbMeta>,
    /// A file's metadata arrived while the metadata filter is on: list again.
    metas_new: bool,
    pub(crate) sort: browser::Sort,
    /// Files ticked, for Batch: for the session only, nothing is written.
    pub(crate) ticked: HashSet<PathBuf>,
    /// Only the ticked files are listed.
    pub(crate) only_ticked: bool,
    pub(crate) tiles: HashMap<u64, Tile>,
    pub(crate) grid: bool,
    /// Thumbnail size in points, worked out from the browser's width and `grid_cols`.
    pub(crate) tile_px: f32,
    /// Thumbnail columns in the grid, 1 to 4.
    pub(crate) grid_cols: usize,
    pub(crate) visible: std::ops::Range<usize>,
    pub(crate) want_sig: (usize, usize, u64),
    list_gen: u64,
    scroll_to: Option<f32>,
    /// A scroll position the list is gliding to, in the same units as `scroll_to`.
    glide_to: Option<f32>,
    pub(crate) cols: usize,
    pub(crate) stats: ThumbStats,
    list_ms: f64,
    pub(crate) open_at: Option<Instant>,
    pub(crate) sel: Option<usize>,
    /// The file on screen while the name or metadata filter hides it, and the place in `order`
    /// where it would be: it stays shown, and the arrow keys go on from that place.
    pub(crate) held: Option<(Arc<Entry>, usize)>,
    /// Thumbnails that have arrived and are still to be taken.
    inbox: Vec<ThumbResult>,
    pub(crate) atlas: atlas::Atlas,
    /// Scroll speed of the list (points per second, smoothed) and the last offset seen.
    scroll_v: f32,
    last_scroll: Option<(f32, Instant)>,
    scroll_sel_later: bool,
    /// The path is to be typed, and is being typed.
    pub(crate) focus_path: bool,
    editing_path: bool,
}

impl Browser {
    /// An empty browser, as the command line set it. `sched` makes its thumbnails.
    pub(crate) fn new(ctx: &egui::Context, args: &Args, sched: Scheduler) -> Self {
        let c = ctx.clone();
        let (list_tx, list_rx) = nav::spawn_lister(move || c.request_repaint());
        Browser {
            sched,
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
            filter: String::new(),
            meta_want: None,
            metas: HashMap::new(),
            metas_new: false,
            sort: browser::Sort::default(),
            ticked: Default::default(),
            only_ticked: false,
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
            inbox: Vec::new(),
            atlas: atlas::Atlas::new(ctx),
            scroll_v: 0.0,
            last_scroll: None,
            scroll_sel_later: false,
            focus_path: false,
            editing_path: false,
        }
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
    pub(crate) fn reorder_keeping_selection(&mut self) {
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

    /// Bring the selection into view: gliding, when it moves on by itself or by a key.
    pub(crate) fn scroll_to_sel(&mut self) {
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

    /// Moving fast enough that full-size thumbnails would not be seen anyway.
    fn flinging(&self) -> bool {
        self.scroll_v.abs() > 2500.0
    }

    /// Track scroll speed from the scroll offset each frame.
    fn note_scroll(&mut self, ctx: &egui::Context, y: f32) {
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
            ctx.request_repaint(); // keep measuring until it has settled
        }
    }

    fn row_h(&self) -> f32 {
        if self.grid { self.tile_px + 26.0 } else { 34.0 }
    }

    /// The next folder listing that has arrived, if there is one: the folder asked for, a change
    /// in it, or whether it can be reached. Answers to an older request are dropped. `args` holds
    /// the file to select in the first folder opened.
    pub(crate) fn take_listing(&mut self, args: &mut Args, dev: &mut Dev) -> Option<Events> {
        let r = self.list_rx.try_recv().ok()?;
        let mut ev = Events::default();
        match r {
            ListRes::Opened { generation, dir, listing, ms, file } => {
                if generation == self.open_gen {
                    ev.add(self.on_opened(dir, listing, ms, file, args, dev));
                }
            }
            ListRes::Failed { generation, path, message } => {
                if generation == self.open_gen {
                    ev.add(self.on_failed(path, message));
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
                        AfterChange::Follow(pos) => ev.add(self.select(pos)),
                        AfterChange::ReadAgain => ev.push(Event::ReadAgain),
                        AfterChange::Nothing => {}
                    }
                }
            }
        }
        Some(ev)
    }

    /// Thumbnails arrive as grey pixels. Every one updates the file's small picture in the
    /// atlas (cheap); full-size textures are made only for files on screen, a few per frame,
    /// and not at all while the list is flung. Returns when this frame's allowance began, which
    /// `tile_textures` goes on counting from.
    pub(crate) fn take_thumbnails(&mut self) -> Instant {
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
        t0
    }

    /// Full-size textures for on-screen tiles that need one, within what is left of the
    /// allowance that began at `t0`. Thumbnails still waiting ask for another frame.
    pub(crate) fn tile_textures(&mut self, ctx: &egui::Context, t0: Instant) {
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
                    None => tile.tex = Some(ctx.load_texture(format!("t{key}"), img, TextureOptions::LINEAR)),
                }
                tile.tex_stage = tile.stage;
                n += 1;
                if n >= 12 || t0.elapsed().as_secs_f64() > 0.003 {
                    ctx.request_repaint();
                    break;
                }
            }
        }
        if !self.inbox.is_empty() {
            ctx.request_repaint();
        }
    }

    /// Tell the scheduler what is on screen, and drop far-away thumbnails if there are many.
    pub(crate) fn update_wanted(&mut self) {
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

    /// Select the file at `pos` and bring it into view.
    pub(crate) fn select(&mut self, pos: usize) -> Events {
        let mut ev = Events::default();
        if self.order.is_empty() {
            return ev;
        }
        let pos = pos.min(self.order.len() - 1);
        let forward = self.sel.is_none_or(|s| pos >= s);
        let same_file = self.sel == Some(pos);
        self.sel = Some(pos);
        self.held = None;
        self.sel_dir = None;
        self.scroll_to_sel();
        ev.push(Event::Selected { forward, same_file });
        ev
    }

    /// The file on screen: the selected one, or one the filter hides.
    pub(crate) fn sel_entry(&self) -> Option<&Arc<Entry>> {
        self.sel.and_then(|s| self.order.get(s)).map(|&i| &self.files[i]).or(self.held.as_ref().map(|h| &h.0))
    }

    pub(crate) fn entry_at(&self, pos: usize) -> Option<&Arc<Entry>> {
        self.order.get(pos).map(|&i| &self.files[i])
    }

    /// What to read: the file on screen in `channel`, then the files most likely next.
    pub(crate) fn reads_wanted(&self, channel: usize, forward: bool) -> Vec<loader::Req> {
        let listed: Vec<&Arc<Entry>> = self.order.iter().map(|&i| &self.files[i]).collect();
        let held = self.held.as_ref().map(|(e, at)| (e, *at));
        reads_wanted(&listed, self.sel, held, channel, forward)
    }
}

/// Where the newest file is in the browser's order: last, unless sorted newest first.
fn newest_pos(n: usize, newest_first: bool) -> Option<usize> {
    match (n, newest_first) {
        (0, _) => None,
        (_, true) => Some(0),
        (n, false) => Some(n - 1),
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
