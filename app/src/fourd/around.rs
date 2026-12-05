//! What the 4D view is given of the rest of the window each time it draws or steps (`Around`,
//! built by `around!` where it is used so that nothing is copied), and what it asks the window to
//! do (`Event`, done in `glue.rs`).

use std::sync::Arc;

use eframe::egui::{self, Pos2, Rect};
use fsb_engine::filters::Params;
use fsb_engine::graph::{BoxId, OutRef};
use fsb_engine::loader::Loaded;
use fsb_engine::measure::Scale;

use crate::graph::LayerPanel;
use crate::style::Pal;
use crate::tools::around::Around as ToolsAround;
use crate::tools::measure_ui::Measure;

/// The window as the 4D view reads it: read only.
pub(crate) struct Around<'a> {
    pub pal: Pal,
    /// The file's graph: its results, the boxes in hand, the components.
    pub layers: &'a LayerPanel,
    /// The image on screen, whole or not yet.
    pub shown: Option<&'a Arc<Loaded>>,
    /// The file selected in the browser.
    pub selected: Option<u64>,
}

/// Builds an [`Around`] from the window's fields, so that the view's own can be changed meanwhile.
macro_rules! around {
    ($s:expr) => {
        $crate::fourd::around::Around { pal: $s.pal, layers: &$s.layers, shown: $s.shown.as_ref(), selected: $s.sel_entry().map(|e| e.key) }
    };
}
pub(crate) use around;

/// What the view asks of the rest of the window, in the order it asked.
pub(crate) enum Event {
    /// Write these settings to a box of a file.
    SetBox(u64, u64, Params),
    /// A box was changed by dragging on a pane (`dragging`), or the drag was let go (`released`).
    PaneChanged { dragging: bool, released: bool },
    /// Show this component of a box's components.
    SetComp(BoxId, usize),
    /// Show the output of the box (or of the file, for `None`) as the picture.
    LookAt(u64, Option<OutRef>),
    /// The live detector's image added to the list.
    AddDetector,
    /// The convergence semi-angle was typed in, in mrad.
    SetConvergence(f64),
    /// The scan's mask settings were changed.
    SetMask(fsb_engine::fourd::mask::MaskSettings),
    /// A table to save as CSV.
    SaveCsv(&'static str, String),
}

/// What measuring on the pattern pane is given: the measurements, what they read of the window, and
/// the scale of the patterns.
pub(crate) struct Measuring<'a> {
    pub measure: &'a mut Measure,
    pub tools: ToolsAround,
    pub scale: Scale,
}

impl super::FourDUi {
    /// Asks the window to do something once this call is over.
    pub(super) fn tell(&mut self, e: Event) {
        self.events.push(e);
    }
}

impl Measuring<'_> {
    /// The pattern's own measurements, over the pane.
    pub(super) fn draw(&self, ui: &egui::Ui, rect: Rect, zoom: f32, to_scr: &dyn Fn([f64; 2]) -> Pos2) {
        self.measure.draw_pattern(&self.tools, ui, rect, zoom, &self.scale, to_scr);
    }

    /// A press or drag on the pattern, measuring there: points in pattern pixels. True if it was
    /// used, so that the pane doesn't take it.
    pub(super) fn input(&mut self, ui: &egui::Ui, resp: &egui::Response, to_pt: &dyn Fn(Pos2) -> [f64; 2], to_scr: &dyn Fn([f64; 2]) -> Pos2) -> bool {
        self.measure.input_pattern(&self.tools, ui, resp, to_pt, to_scr)
    }

    /// A right-click was used by the measurements, so the pane's own menu stays shut.
    pub(super) fn took_right(&self) -> bool {
        self.measure.took_right
    }
}
