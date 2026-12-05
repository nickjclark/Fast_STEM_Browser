//! What the spectrum view is given of the rest of the window each time it draws or steps
//! (`Around`, built by `around!` where it is used so that nothing is copied), and what it asks
//! the window to do (`Event`, done in `glue.rs`).

use std::sync::Arc;

use fsb_engine::filters::Params;
use fsb_engine::graph::BoxId;
use fsb_engine::spectrum::{EelsSignal, EnergyAxis};

use crate::graph::LayerPanel;
use crate::graph::asking::CompNow;
use crate::style::Pal;

/// The window as the spectrum view reads it: read only.
pub(crate) struct Around<'a> {
    pub pal: Pal,
    /// The file's graph: its results, the boxes in hand, the components.
    pub layers: &'a LayerPanel,
}

/// Builds an [`Around`] from the window's fields, so that the view's own can be changed meanwhile.
macro_rules! around {
    ($s:expr) => {
        $crate::spectrum::around::Around { pal: $s.pal, layers: &$s.layers }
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
}

impl Around<'_> {
    /// The spectrum image the pane is of, once the engine has sent it.
    pub(super) fn signal(&self) -> Option<Arc<EelsSignal>> {
        let view = self.layers.spectrum_view()?;
        let now = self.layers.scan_now()?;
        now.signal().filter(|_| now.data_of.as_ref() == Some(&view.data)).cloned()
    }

    /// What the box in hand marks on this energy axis, when it has a box in hand.
    pub(super) fn marks_on(&self, file: u64, axis: &EnergyAxis) -> Option<fsb_engine::graph::SpectrumMarks> {
        let node = self.layers.recipe(file)?.graph().node(BoxId(self.layers.pick.in_hand()?))?;
        match &node.what {
            fsb_engine::graph::What::Box(def) => Some(def.spectrum_marks_on(&node.v, axis)),
            _ => None,
        }
    }

    /// The box with a zero level that is in hand (the one whose Edit was pressed, else the one
    /// selected, else the one the picture is of), with its file, settings, and the places of its
    /// tick and level.
    pub(super) fn level_box(&self) -> Option<(u64, BoxId, Params, (usize, usize))> {
        let view = self.layers.spectrum_view()?;
        let (file, _) = self.layers.file_on_screen()?;
        let graph = self.layers.recipe(file)?.graph();
        [self.layers.pick.in_hand().map(BoxId), view.tool].into_iter().flatten().find_map(|id| {
            let node = graph.node(id)?;
            let fsb_engine::graph::What::Box(def) = &node.what else { return None };
            Some((file, id, node.v.clone(), def.zero_level()?))
        })
    }

    /// The zero level of the box in hand, when it is ticked: the box as [`Around::level_box`]
    /// gives it, and the level.
    pub(super) fn level_in_hand(&self) -> Option<((u64, BoxId, Params, (usize, usize)), f64)> {
        let b = self.level_box()?;
        let (tick, at) = b.3;
        let on = b.2.get(tick).is_some_and(|v| v.choice() & 1 == 1);
        let level = b.2.get(at).map_or(0.0, |v| v.num());
        (on && level.is_finite()).then_some((b, level))
    }

    /// The energy window box in hand, with its file and settings.
    pub(super) fn hand(&self) -> Option<(u64, BoxId, Params)> {
        let view = self.layers.spectrum_view()?;
        let (file, _) = self.layers.file_on_screen()?;
        let (id, v) = self.layers.window_in_hand(file, &view)?;
        Some((file, id, v))
    }

    /// The components the engine sent for the box that is the spectrum view's tool.
    pub(super) fn comps(&self) -> Option<&CompNow> {
        let tool = self.layers.spectrum_view().and_then(|v| v.tool);
        self.layers.comp_now().filter(|c| Some(c.tool) == tool)
    }
}

impl super::SpecUi {
    /// Asks the window to do something once this call is over.
    pub(super) fn tell(&mut self, e: Event) {
        self.events.push(e);
    }
}
