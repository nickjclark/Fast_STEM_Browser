//! What the graph panel is given of the rest of the window each time it draws or steps
//! (`Around`, built by `around!` where it is used so that nothing is copied), and what it asks
//! the window to do (`Event`, done in `glue.rs`).

use std::sync::Arc;

use eframe::egui;
use fsb_engine::loader::Loaded;
use fsb_engine::Colormap;

use crate::n2v::n2v_box::Boxes;
use crate::picture::compare::ViewMode;
use crate::routing::ArrowsOn;
use crate::style::Pal;

/// The window as the panel reads it: read only.
pub(crate) struct Around<'a> {
    pub ctx: &'a egui::Context,
    pub pal: Pal,
    /// The image on screen, whole or not yet.
    pub shown: Option<&'a Arc<Loaded>>,
    /// The frame on screen.
    pub frame: usize,
    /// The picture's view now.
    pub mode: ViewMode,
    /// The colour maps of the image, of its residual, and of the FFT.
    pub map: Colormap,
    pub map_residual: Colormap,
    pub map_fft: Colormap,
    /// What the arrow keys act on now.
    pub arrows: ArrowsOn,
    /// The buttons of Noise2Void rows and boxes, and what they say.
    pub n2v: &'a Boxes,
}

/// Builds an [`Around`] from the window's fields, so that the panel's own can be changed meanwhile.
macro_rules! around {
    ($s:expr) => {
        $crate::graph::around::Around {
            ctx: &$s.ctx,
            pal: $s.pal,
            shown: $s.shown.as_ref(),
            frame: $s.pic.frame,
            mode: $s.pic.cmp.mode,
            map: $s.pic.disp.shown($crate::picture::display::Slot::Image),
            map_residual: $s.pic.disp.shown($crate::picture::display::Slot::ImageResidual),
            map_fft: $s.pic.disp.shown($crate::picture::display::Slot::Fft),
            arrows: $s.arrows_now(),
            n2v: &$s.n2v.boxes,
        }
    };
}
pub(crate) use around;

/// What the panel asks of the rest of the window.
pub(crate) enum Event {
    /// Show this view of the picture.
    ShowView(ViewMode),
    /// Pick this channel of the file on screen.
    SetChannel(usize),
    /// Where a place the arrow keys can belong to is drawn.
    ArrowArea(egui::Rect, ArrowsOn),
    /// The canvas goes into the column, from its window.
    DockCanvas,
    /// The canvas goes into a window of its own.
    CanvasWindow,
    /// Open the view this filter is added from.
    OpenView(&'static str),
    /// A button of Noise2Void was pressed, on the box of a file.
    N2v(crate::n2v::n2v_box::Ask, u64, u64),
    /// A table to save as CSV.
    SaveCsv(&'static str, String),
}

impl super::LayerPanel {
    /// Asks the window to do something once this call is over.
    pub(crate) fn tell(&mut self, e: Event) {
        self.events.push(e);
    }

    /// Where a place the arrow keys can belong to is drawn this frame.
    pub(crate) fn ask_arrow_area(&mut self, r: egui::Rect, on: ArrowsOn) {
        self.tell(Event::ArrowArea(r, on));
    }
}
