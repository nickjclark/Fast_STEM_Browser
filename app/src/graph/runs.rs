//! The filters panel's runs: a video's background run over every frame, boxes that run only on
//! Run (slow filters and others), and guesses awaited from a box.

use std::collections::{HashMap, HashSet};

use fsb_engine::filters::video::Video;
use fsb_engine::graph::BoxId;

use super::VideoFrame;

pub(crate) struct Runs {
    /// Processes whole videos in the background.
    pub(super) video: Video,
    /// The background run's key: the list's end on every frame of the file (`Asking::whole`).
    pub(super) video_key: Option<u64>,
    pub(super) video_frame: Option<VideoFrame>,
    pub(super) video_version: u64,
    /// The key of the run the user asked for on the whole video (`Asking::whole`).
    pub(super) whole: Option<u64>,
    /// Boxes that run on Run to start at the next chance.
    pub(super) slow_want: HashSet<BoxId>,
    /// The request each such box was last started for, and on which frame.
    pub(super) slow_issued: HashMap<BoxId, u64>,
    pub(super) slow_frame: HashMap<BoxId, usize>,
    /// Boxes that run on Run, not filters', to start at the next chance.
    pub(super) box_run: HashSet<BoxId>,
    /// Boxes whose guess is awaited, with their file and the count of guesses asked for: what it
    /// finds goes to their settings once it has run.
    pub(super) guessing: HashMap<BoxId, (u64, u64)>,
    /// Each Patch-PCA filter's left-out list as last taken from a refit (`refit_left_out`).
    pub(super) left_out_taken: HashMap<u64, Vec<usize>>,
}

impl Runs {
    pub(super) fn new(video: Video) -> Self {
        Runs {
            video,
            video_key: None,
            video_frame: None,
            video_version: 0,
            whole: None,
            slow_want: HashSet::new(),
            slow_issued: HashMap::new(),
            slow_frame: HashMap::new(),
            box_run: HashSet::new(),
            guessing: HashMap::new(),
            left_out_taken: HashMap::new(),
        }
    }
}
