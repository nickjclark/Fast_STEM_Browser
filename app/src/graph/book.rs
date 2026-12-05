//! What the filters panel keeps of each file: its recipe, its channels' keys, the channel it was
//! last looked at on, its second files, the live detector of its 4D view, a convergence angle
//! typed for it; and what is to be put on the first image (`--layers`, `--view`, the filters
//! saved last time). Read and changed through the functions in `recipes.rs`.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use fsb_engine::graph::{BoxId, Recipe};

use crate::Args;

use super::{OPEN, saved, second};

pub(crate) struct Book {
    /// One recipe per file, by file key: the file's box, and each channel's filters as a line of
    /// boxes from it.
    pub(super) recipes: HashMap<u64, Recipe>,
    /// Each file's channel keys in its recipe, in the channels' order.
    pub(super) keys: HashMap<u64, Vec<String>>,
    /// The channel each file's recipe was last looked at on (`look_at`): what it shows is of that
    /// channel's list.
    pub(super) looked: HashMap<u64, usize>,
    /// For a file whose scan the window holds a rough picture of, which of its channels that is
    /// (`fsb_engine::reader::scan_channel`): that channel's key is the scan's, and it is no image.
    pub(super) scan_channels: HashMap<u64, usize>,
    /// The files whose filters are a graph, with the stamps of the recipes it was worked out from
    /// (`graph_files`).
    pub(super) graph_marks: RefCell<(Vec<(u64, u64)>, HashSet<u64>)>,
    /// The live detector of each file's 4D view, as set on the scan by itself: the settings of its
    /// view box (`Link::view_boxes`), kept by the window and in no file's graph. Counted by
    /// `view_set`.
    pub(super) view_dets: HashMap<u64, fsb_engine::filters::Params>,
    pub(super) view_set: u64,
    /// The convergence semi-angle in mrad typed for a file's scan, by its path.
    pub(super) convergence: HashMap<std::path::PathBuf, f64>,
    /// The mask's settings for a file's scan, by its path, where they were changed.
    pub(super) masks: HashMap<std::path::PathBuf, fsb_engine::fourd::mask::MaskSettings>,
    /// The files of the graph's second file boxes, and the files being read for one.
    pub(super) seconds: second::Seconds,
    /// Filters to put on the first image (`--layers`).
    pub(super) start_with: Vec<String>,
    /// Layers saved last time, waiting for their image.
    pub(super) waiting: Option<saved::Waiting>,
    /// The view to start in once a layer is selected (`--view`).
    pub(super) start_view: Option<String>,
    /// A fixed graph to put on the first image (`--graph-demo`).
    #[cfg(feature = "dev")]
    pub(super) demo: Option<String>,
}

impl Book {
    pub(super) fn new(args: &Args) -> Self {
        Book {
            recipes: HashMap::new(),
            keys: HashMap::new(),
            looked: HashMap::new(),
            scan_channels: HashMap::new(),
            graph_marks: RefCell::new((Vec::new(), HashSet::new())),
            view_dets: HashMap::new(),
            view_set: 0,
            convergence: HashMap::new(),
            masks: HashMap::new(),
            seconds: Default::default(),
            start_with: args.layers.clone(),
            waiting: None,
            start_view: args.view.clone(),
            #[cfg(feature = "dev")]
            demo: args.dev.graph_demo.clone(),
        }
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
}
