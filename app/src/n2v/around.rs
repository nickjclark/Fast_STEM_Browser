//! What the Noise2Void panel is given of the rest of the window each frame, and what it asks the
//! window to do (`glue.rs` does it).

use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui;
use fsb_engine::filters::Value;
use fsb_engine::n2v::filter::Noise2Void;
use fsb_engine::loader::Loaded;
use fsb_engine::Colormap;
use fsb_engine::export::Look;

use crate::graph::LayerPanel;
use crate::style::Pal;

/// What the window gives of itself, put together by the glue.
pub(crate) struct Parts {
    pub pal: Pal,
    /// The image on screen, as the window holds it.
    pub shown: Option<Arc<Loaded>>,
    /// The selected file's image once it is read (never the one before it), and its frame on screen.
    pub shown_file: Option<(Arc<Loaded>, usize)>,
    /// The frame on screen, as the picture has it.
    pub frame: usize,
    /// The colour map of the image on screen.
    pub map: Colormap,
    /// The ticked files in the browser's order.
    pub ticked: Vec<PathBuf>,
    /// The folder the browser is in.
    pub folder: Option<PathBuf>,
    /// How Batch saves pictures, and with how many threads.
    pub look: Look,
    pub threads: usize,
}

/// The window as the panel reads it: read only, built before each call.
pub(crate) struct Around<'a> {
    pub ctx: &'a egui::Context,
    pub pal: Pal,
    pub shown: Option<Arc<Loaded>>,
    pub shown_file: Option<(Arc<Loaded>, usize)>,
    pub frame: usize,
    pub map: Colormap,
    pub ticked: Vec<PathBuf>,
    pub folder: Option<PathBuf>,
    pub look: Look,
    pub threads: usize,
    pub layers: &'a LayerPanel,
}

impl<'a> Around<'a> {
    pub(crate) fn of(ctx: &'a egui::Context, p: Parts, layers: &'a LayerPanel) -> Self {
        Around { ctx, pal: p.pal, shown: p.shown, shown_file: p.shown_file, frame: p.frame, map: p.map, ticked: p.ticked, folder: p.folder, look: p.look, threads: p.threads, layers }
    }
}

impl Around<'_> {
    /// The name of the image shown, to find the same image in other files.
    pub(crate) fn channel_name(&self) -> Option<String> {
        self.shown.as_ref().and_then(|s| s.meta.channels.get(s.channel).cloned())
    }
}

/// What the panel asks of the rest of the window.
pub(crate) enum Event {
    /// A model's filter goes on a box of a file's graph that is already there.
    SetBox { file: u64, id: u64, filter: Arc<Noise2Void> },
    /// The model's filter, from Use as filter or Use model: on the box `on` (file, box) when the
    /// view was opened for one, else in the stack of the image on screen. `N2vUi::added` is told
    /// whether it went on.
    UseModel { on: Option<(u64, u64)>, filter: Arc<Noise2Void>, set: Vec<(usize, Value)> },
    /// Batch opens.
    OpenBatch,
    /// A line for the status bar.
    Status(String),
}
