//! What is selected in the filters panel and how its canvas stands: the selected rows or boxes,
//! a comparison's other outputs, the box whose Edit was pressed, the boxes copied; the List or
//! Graph face, the canvas and its window.

use fsb_engine::graph::{BoxId, OutRef};
use eframe::egui::Rect;

use crate::Args;
use crate::picture::compare::ViewMode;

use super::{ORIGINAL, canvas};

pub(crate) struct Pick {
    /// The one selected layer: the views compare it, and the settings bar is for it.
    pub(super) selected: Option<u64>,
    /// The layers selected when there are several. The settings bar isn't shown for them.
    pub(super) several: Vec<u64>,
    /// Where a Shift-click extends from.
    pub(super) anchor: Option<u64>,
    /// The Original row is selected: the file's own image is on screen.
    pub(super) original: bool,
    /// The picture shows the file's own image, not the list's result (`--before`, the Original
    /// row selected).
    pub(super) before: bool,
    /// The boxes selected together on the canvas, the one clicked last among them (the picture is
    /// of that one); empty unless there are two or more. Boxes only, the file's included.
    pub(super) group: Vec<u64>,
    /// The box whose tool is beside the picture without it being selected (its Edit button was
    /// pressed): the settings bar and the tools are its, the picture stays on the selection.
    pub(super) edit: Option<u64>,
    /// The output Ctrl+click picked as the second of a comparison with the one selected.
    pub(super) second: Option<OutRef>,
    /// The third and fourth outputs picked with Ctrl.
    pub(super) more: Vec<OutRef>,
    /// The box that finds components, and the one of them the picture and the pattern show.
    pub(super) comp: (BoxId, usize),
    /// A view the picture is to open, as a layer just selected asks (`Filters › opens_on`).
    pub(crate) opens: Option<ViewMode>,
    /// The row being dragged in the list.
    pub(super) drag_row: Option<u64>,
    /// Where the open rows' settings are, so that a click there doesn't count as empty space.
    pub(super) open_areas: Vec<Rect>,
    /// The boxes copied on the canvas, for pasting in this file or another's.
    pub(super) clip: Option<fsb_engine::graph::Clip>,
    /// The switch at the top of the Filters section says Graph, not List. One choice for the
    /// program: a file whose filters are a graph shows as Graph whatever it says.
    pub(crate) graph_face: bool,
    /// The canvas is in a window of its own: the Filters section holds the list.
    pub(crate) window_open: bool,
    /// The canvas window is drawn inside the main window (a saved picture of it).
    pub(crate) window_embedded: bool,
    /// The graph's boxes and wires on the canvas: its pan and zoom for each file, the order the
    /// boxes are drawn in, and a box being dragged.
    pub(super) canvas: canvas::Canvas,
    /// The frame the canvas was last drawn in.
    pub(super) canvas_seen: u64,
    /// The boxes were laid out again after one was placed by hand: the step is Tidy.
    pub(super) tidied: bool,
    /// A box was moved by the window itself, to make room for one opened out: not a step of Undo
    /// (`take_shifted`).
    pub(super) shifted: bool,
}

impl Pick {
    pub(super) fn new(args: &Args) -> Self {
        Pick {
            selected: None,
            several: Vec::new(),
            anchor: None,
            original: false,
            before: args.before,
            group: Vec::new(),
            edit: None,
            second: None,
            more: Vec::new(),
            comp: (BoxId(0), 0),
            opens: None,
            drag_row: None,
            open_areas: Vec::new(),
            clip: None,
            graph_face: args.graph,
            window_open: false,
            window_embedded: false,
            canvas: Default::default(),
            canvas_seen: 0,
            tidied: false,
            shifted: false,
        }
    }

    /// The selected layer when it is the only box selected: its settings bar, tools and views.
    pub(crate) fn solo(&self) -> Option<u64> {
        self.selected.filter(|_| self.group.is_empty())
    }

    /// The box the settings bar and the tools are for: the one whose Edit was pressed, else the
    /// one selected.
    pub(crate) fn in_hand(&self) -> Option<u64> {
        self.edit.or_else(|| self.solo())
    }

    /// The boxes selected together on the canvas, the last one clicked among them; none when one
    /// or no box is selected.
    pub(crate) fn group(&self) -> &[u64] {
        &self.group
    }

    /// Selects these boxes together. The picture is of the selected layer, which must be the
    /// one clicked last; fewer than two make no group.
    pub(crate) fn set_group(&mut self, ids: Vec<u64>) {
        let any = self.selected.is_some() || self.original;
        self.group = if any && ids.len() > 1 { ids } else { Vec::new() };
    }

    /// Back to the one clicked last: the others are no longer selected.
    pub(crate) fn clear_group(&mut self) {
        self.group.clear();
    }

    /// Boxes were moved by the window to make room: the next change of places is no step.
    pub(crate) fn take_shifted(&mut self) -> bool {
        std::mem::take(&mut self.shifted)
    }

    /// The selected layers, or [`ORIGINAL`] alone.
    pub(crate) fn selection(&self) -> Vec<u64> {
        if self.original {
            return vec![ORIGINAL];
        }
        match self.selected {
            Some(id) => vec![id],
            None => self.several.clone(),
        }
    }

    pub(crate) fn has_selection(&self) -> bool {
        self.selected.is_some() || !self.several.is_empty() || self.original
    }

    /// The Original row is selected.
    pub(crate) fn original_selected(&self) -> bool {
        self.original
    }
}
