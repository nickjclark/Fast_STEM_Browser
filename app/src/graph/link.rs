//! The filters panel's link to the engine: what was asked of it and what came back, and whether
//! there is a change to send (`dirty`) or a setting being dragged. The asking itself is
//! `asking.rs`, the sending `step.rs`, the taking in of results `results.rs`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use fsb_engine::graph::{BoxId, OnScreen};
use fsb_engine::loader::Loaded;

use super::asking::{Asking, CompNow, Profiles, ScanNow, Sent, Source};
use super::{Preview, Stats};

#[derive(Default)]
pub(crate) struct Link {
    /// What is asked about the image on screen, as last made (`asking.rs`).
    pub(super) asking: RefCell<Option<Arc<Asking>>>,
    /// The latest requests sent, newest first: results are read by the request they answer.
    pub(super) sent: Vec<Arc<Sent>>,
    /// What the last request sent to the engine was identified by.
    pub(super) last_asked: u64,
    /// What the last finished result taken answered.
    pub(super) answered: Option<u64>,
    /// The file's other channels the loader holds, handed to the engine with the image on screen.
    pub(super) siblings: Vec<Arc<Source>>,
    /// The part of the image on screen, in its pixels: sent with each request.
    pub(super) view: Option<OnScreen>,
    /// The stack changed and has to be sent to the engine.
    pub(crate) dirty: bool,
    /// A setting is being dragged: only quick results are asked for.
    pub(super) dragging_slider: bool,
    /// A setting was let go this frame: the full result is asked for.
    pub(super) released: bool,
    /// An arrow key is held down on a setting (`nudge_held`).
    pub(super) nudging: bool,
    /// The numbers of the boxes that make the view's own picture of a 4D scan (true) or a spectrum
    /// image shown by itself, for each file (`Asking::view_out`): never in a file's graph.
    pub(super) view_boxes: RefCell<HashMap<(u64, bool), BoxId>>,
    /// The radial FFT of a row's input, for its plot.
    pub(super) profiles: Arc<Profiles>,
    /// What the engine last sent for the scan or spectrum image the picture area draws its own
    /// pane of, for the file on screen.
    pub(super) scan_now: Option<ScanNow>,
    /// The curves the engine last sent for the picture area's plot (a spectrum, a profile), and
    /// the file they are of.
    pub(super) plot_now: Option<(u64, Arc<fsb_engine::graph::Curves>)>,
    /// The components of the PCA or NMF box that is the 4D view's tool, as the engine last sent them.
    pub(super) comp_now: Option<CompNow>,
    /// Full-resolution result on screen, and the one still being copied to the GPU.
    pub(super) full: Option<Arc<Loaded>>,
    pub(super) full_stats: Option<Stats>,
    pub(super) pending: Option<Arc<Loaded>>,
    /// The pending result has been handed to the GPU copier.
    pub(super) offered: bool,
    /// The latest quick result, drawn over the image.
    pub(super) preview: Option<Preview>,
    /// The result when it is a colour picture (an Overlay's).
    pub(crate) colour: crate::picture::colour::ColourShown,
    /// The image's own statistics, for the image they were made for.
    pub(super) raw_stats: Option<((u64, usize, u64), Stats)>,
    /// Counts the quick results taken: each one's picture is known by it.
    pub(super) version: u64,
    /// Each box's error and note, by box number.
    pub(super) errors: HashMap<u64, String>,
    pub(super) notes: HashMap<u64, String>,
    /// The full result is still to come.
    pub(super) waiting_full: bool,
    /// Each image's result size and pixel size when last seen: measurements are kept with the
    /// size they were made at, and shown only on a picture of that size.
    pub(super) result_frames: HashMap<(u64, usize), (usize, usize, Option<f64>)>,
    /// Small pictures are asked for with this request: the canvas was drawn last frame.
    pub(super) small_on: bool,
    /// The small pictures the canvas last wanted (`small_wanted`), to ask again when they change.
    pub(super) small_seen: Vec<(fsb_engine::graph::OutRef, usize, u32)>,
    /// The file and version the small pictures were last asked for.
    pub(super) small_for: Option<(u64, u64)>,
}

impl Link {
    /// A layer's setting is being dragged.
    pub(crate) fn is_dragging(&self) -> bool {
        self.dragging_slider
    }

    /// Once a frame, before the layers are worked out: an arrow key held on a setting is a drag,
    /// so each repeat is only previewed; letting it go is the release, as for a slider. Without
    /// this, every repeat (about 30 a second) started full-resolution work that the next stopped.
    pub(crate) fn nudge_held(&mut self, held: bool) {
        if held {
            self.dragging_slider = true;
        } else if self.nudging {
            self.released = true;
        }
        self.nudging = held;
    }

    /// Once a frame, before any control is drawn. A drag lasts only while a control still reports
    /// it, so it ends even if the control that started it is no longer drawn.
    pub(crate) fn begin_controls(&mut self) {
        self.dragging_slider = false;
    }

    /// Results that must stay on the GPU.
    pub(crate) fn gpu_ids(&self) -> Vec<(u64, usize)> {
        self.full.iter().chain(self.pending.iter()).map(|l| (l.key, l.channel)).collect()
    }

    /// A setting was changed from a pane of the picture area, through `set_box`: the picture is
    /// asked for again. `dragging` while a drag goes on (only quick results are asked for);
    /// `released` when it ends, or the change is a click.
    pub(crate) fn pane_changed(&mut self, dragging: bool, released: bool) {
        self.dirty = true;
        self.dragging_slider |= dragging;
        self.released |= released;
    }

    /// What the box said of its last result ("≈ 104–107 eV" for a rough one).
    pub(crate) fn note_of(&self, id: BoxId) -> Option<&String> {
        self.notes.get(&id.0)
    }

    /// The file's other channels the loader holds now. One that is the same as before is kept as
    /// it was, so that nothing asked is made again for it.
    pub(super) fn set_siblings(&mut self, now: Vec<Arc<Source>>) {
        let same = |o: &Arc<Source>, n: &Arc<Source>| o.id == n.id && o.version == n.version && o.plane.data.same(&n.plane.data);
        let kept: Vec<Arc<Source>> = now.into_iter().map(|n| self.siblings.iter().find(|o| same(o, &n)).cloned().unwrap_or(n)).collect();
        if kept.len() != self.siblings.len() || kept.iter().zip(&self.siblings).any(|(a, b)| !Arc::ptr_eq(a, b)) {
            self.siblings = kept;
            self.dirty = true;
        }
    }
}
