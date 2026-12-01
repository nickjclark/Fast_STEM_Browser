//! The file browser: its folder bar, grid and list, going to folders, the metadata filter, the
//! small tiles drawn while it is flung, and the Info section.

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

use eframe::egui;
use fsb_engine::listing::Entry;
use fsb_engine::sched::{Scheduler, ThumbResult};
use fsb_engine::thumb::ThumbMeta;

use crate::args::Args;
use crate::{ThumbStats, Tile};
use nav::{ListReq, ListRes, Place};

/// The file browser: the folder open, its files as listed, their small pictures, which file is
/// selected and where the list is scrolled to.
pub(crate) struct Browser {
    /// Makes the thumbnails.
    pub(crate) sched: Scheduler,
    /// Folders to list, and their listings.
    pub(crate) list_tx: Sender<ListReq>,
    pub(crate) list_rx: Receiver<ListRes>,
    pub(crate) folder: Option<PathBuf>,
    pub(crate) path_text: String,
    pub(crate) recursive: bool,
    pub(crate) files: Vec<Arc<Entry>>,
    pub(crate) order: Vec<usize>,
    /// Subfolders of the open folder, and those the filter lets through.
    pub(crate) all_dirs: Vec<PathBuf>,
    pub(crate) dirs: Vec<PathBuf>,
    /// The subfolder picked out with a click (Enter opens it).
    pub(crate) sel_dir: Option<PathBuf>,
    pub(crate) back: Vec<Place>,
    pub(crate) forward: Vec<Place>,
    /// Where a move still being listed started from, and the place to restore when it arrives.
    pub(crate) from: Option<Place>,
    pub(crate) restore: Option<Place>,
    /// Number of the latest folder request; older answers are ignored.
    pub(crate) open_gen: u64,
    pub(crate) loading: bool,
    pub(crate) list_error: Option<String>,
    /// The folder shown can't be read just now: the listing stays, and it is tried again.
    pub(crate) list_warning: Option<String>,
    pub(crate) picking: Option<fsb_engine::task::Task<Option<PathBuf>>>,
    /// Rows on screen (folders and images), the scroll position, and one to go back to.
    pub(crate) view_rows: std::ops::Range<usize>,
    pub(crate) scroll_y: f32,
    pub(crate) restore_scroll: Option<f32>,
    /// The folder being opened is the one remembered from last time: if it has gone, say nothing.
    pub(crate) quiet_open: bool,
    pub(crate) filter: String,
    /// The metadata filter: the value a file must have.
    pub(crate) meta_want: Option<meta_filter::Want>,
    /// What each file's thumbnail read, kept when its picture is dropped, for the metadata filter.
    pub(crate) metas: HashMap<u64, ThumbMeta>,
    /// A file's metadata arrived while the metadata filter is on: list again.
    pub(crate) metas_new: bool,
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
    pub(crate) list_gen: u64,
    pub(crate) scroll_to: Option<f32>,
    /// A scroll position the list is gliding to, in the same units as `scroll_to`.
    pub(crate) glide_to: Option<f32>,
    pub(crate) cols: usize,
    pub(crate) stats: ThumbStats,
    pub(crate) list_ms: f64,
    pub(crate) open_at: Option<Instant>,
    pub(crate) sel: Option<usize>,
    /// The file on screen while the name or metadata filter hides it, and the place in `order`
    /// where it would be: it stays shown, and the arrow keys go on from that place.
    pub(crate) held: Option<(Arc<Entry>, usize)>,
    /// Thumbnails that have arrived and are still to be taken.
    pub(crate) inbox: Vec<ThumbResult>,
    pub(crate) atlas: atlas::Atlas,
    /// Scroll speed of the list (points per second, smoothed) and the last offset seen.
    pub(crate) scroll_v: f32,
    pub(crate) last_scroll: Option<(f32, Instant)>,
    pub(crate) scroll_sel_later: bool,
    /// The path is to be typed, and is being typed.
    pub(crate) focus_path: bool,
    pub(crate) editing_path: bool,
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
}
