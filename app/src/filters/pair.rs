//! Two outputs compared: a second box or row picked with Ctrl, or the two a Compare box reads.
//! The picture shows them as it shows a filter's Before and After.

use fsb_engine::graph::{BoxId, DataKind, InRef, Node, OutRef, What};

use super::asking::Asking;
use super::{LayerPanel, ORIGINAL};
use crate::picture::compare::{Probe, ViewMode, Which};

impl Asking {
    /// The two outputs wired into the Compare box the list starts at, when it starts at one and
    /// both have a wire.
    pub(super) fn compares_at_start(&self) -> Option<(OutRef, OutRef)> {
        let start = self.points.first()?;
        let node = self.graph.node(start.node)?;
        let What::Box(def) = &node.what else { return None };
        let (a, b) = def.compares()?;
        let inputs = def.inputs();
        let read = |i: usize| self.graph.wires_into(InRef { node: start.node, input: inputs.get(i)?.key }).first().map(|w| w.from.clone());
        Some((read(a)?, read(b)?))
    }

    /// What the one selected row or the Original row shows: the output the compared picture
    /// starts from.
    pub(super) fn first_of(&self, selection: &[u64]) -> Option<&OutRef> {
        match selection {
            [ORIGINAL] => self.points.first(),
            [one] => self.points.iter().find(|o| o.node == BoxId(*one)),
            _ => None,
        }
    }

    /// The name a picture of an output has on the bar and over the picture: the channel for a
    /// file's box, else the box's name, with the output's when it is not the box's first.
    pub(super) fn name_of(&self, o: &OutRef) -> String {
        let shapes = self.shapes();
        let name = shapes.iter().find(|s| s.0 == *o).map(|s| s.1.name.clone()).unwrap_or_else(|| o.output.clone());
        match self.graph.node(o.node).map(|n| &n.what) {
            Some(What::Box(def)) => {
                let first = shapes.iter().find(|s| s.0.node == o.node).map(|s| &s.0);
                if first == Some(o) { def.name().to_string() } else { format!("{}, {name}", def.name()) }
            }
            _ => name,
        }
    }

    /// The two outputs are of one size and pixel size, so that they have a difference.
    pub(super) fn same_size(&self, a: &OutRef, b: &OutRef) -> bool {
        match (self.info_of(a), self.info_of(b)) {
            (Some(x), Some(y)) => crate::picture::main_view::same_frame(&x, &y),
            _ => true,
        }
    }
}

impl LayerPanel {
    /// The two outputs the picture compares when they are not a filter's own input and output: the
    /// one selected and the second picked with Ctrl, or what the Compare box selected reads.
    pub(super) fn pair_in(&self, a: &Asking) -> Option<(OutRef, OutRef)> {
        let sel = self.selection();
        if let (Some(second), Some(first)) = (&self.second, a.first_of(&sel)) {
            if second != first && a.shapes().iter().any(|s| s.0 == *second) {
                return Some((first.clone(), second.clone()));
            }
        }
        if sel == [ORIGINAL] && a.start_apart { a.compares_at_start() } else { None }
    }

    /// The picture compares two outputs, not a filter's own input and output.
    pub(crate) fn comparing_pair(&self) -> bool {
        self.source.as_ref().and_then(|s| self.asking(s)).is_some_and(|a| self.pair_in(&a).is_some())
    }

    /// The comparison of two outputs, if that is what is selected.
    pub(super) fn pair_probe(&self, a: &Asking) -> Option<Probe> {
        let (before, after) = self.pair_in(a)?;
        let from_file = a.is_own(&before);
        Some(Probe { before, after, from_file })
    }

    /// Ctrl+click on a box, an output or a row: this output is the second of a comparison with
    /// the one selected. The same one again, or none selected, goes back to one.
    pub(crate) fn pick_second(&mut self, out: OutRef) {
        let Some(a) = self.source.as_ref().and_then(|s| self.asking(s)) else { return };
        let sel = self.selection();
        let Some(first) = a.first_of(&sel).cloned() else { return };
        if first == out {
            return;
        }
        if self.second.as_ref() == Some(&out) {
            self.clear_second();
        } else {
            self.second = Some(out);
            self.opens = Some(ViewMode::SplitImage);
        }
        self.dirty = true;
    }

    /// The output a row of the list on screen shows, or the Original row's.
    pub(super) fn row_output(&self, id: u64) -> Option<OutRef> {
        let a = self.source.as_ref().and_then(|s| self.asking(s))?;
        a.first_of(&[id]).cloned()
    }

    /// Back to one selected: the picture shows its own result again.
    pub(crate) fn clear_second(&mut self) {
        if self.second.take().is_some() {
            self.opens = Some(ViewMode::After);
            self.dirty = true;
        }
    }

    /// What a picture of this version is called: the two boxes' names and Difference when two are
    /// compared, else Before, After and Residual.
    pub(crate) fn side_name(&self, w: Which) -> String {
        let plain = match w {
            Which::Before => "Before",
            Which::Residual => "Residual",
            _ => "After",
        };
        let Some(a) = self.source.as_ref().and_then(|s| self.asking(s)) else { return plain.to_string() };
        let Some((first, second)) = self.pair_in(&a) else { return plain.to_string() };
        match w {
            Which::Before => a.name_of(&first),
            Which::Residual => "Difference".to_string(),
            _ => a.name_of(&second),
        }
    }

    /// What a view on the bar is called.
    pub(crate) fn view_name(&self, m: ViewMode) -> String {
        match m {
            ViewMode::Before => self.side_name(Which::Before),
            ViewMode::After => self.side_name(Which::After),
            ViewMode::Residual => self.side_name(Which::Residual),
            _ => m.name().to_string(),
        }
    }

    /// The views of two compared outputs, first and second and their difference, then the splits.
    pub(super) fn pair_modes(&self) -> Option<Vec<ViewMode>> {
        let a = self.source.as_ref().and_then(|s| self.asking(s))?;
        let (first, second) = self.pair_in(&a)?;
        let mut modes = vec![ViewMode::Before, ViewMode::After];
        if a.same_size(&first, &second) {
            modes.push(ViewMode::Residual);
        }
        modes.extend([ViewMode::SplitImage, ViewMode::SplitFft, ViewMode::Divider, ViewMode::Blink]);
        Some(modes)
    }

    /// Add Compare on a box while two are selected: a Compare box to the right of the two, with
    /// the first wired into A and the second into B, looked at.
    pub(crate) fn add_compare(&mut self, k: (u64, usize)) {
        let Some(a) = self.source.as_ref().and_then(|s| self.asking(s)) else { return };
        let Some((first, second)) = self.pair_in(&a) else { return };
        let Some(def) = self.boxes.defs.iter().find(|d| d.compares().is_some()).cloned() else { return };
        let Some(r) = self.recipes.get_mut(&k.0) else { return };
        let at = |o: &OutRef| r.graph().node(o.node).map_or([0.0, 0.0], |n| n.pos);
        let (p, q) = (at(&first), at(&second));
        let mut node = Node::new(What::Box(def.clone()), Vec::new());
        node.pos = [p[0].max(q[0]) + super::canvas::BOX_W + 60.0, (p[1] + q[1]) * 0.5];
        let out = OutRef { node: node.id, output: def.leaves_by(&node.v) };
        let inputs = def.inputs();
        r.edit(|g| {
            let id = node.id;
            g.add(node);
            for (from, input) in [(first, &inputs[0]), (second, &inputs[1])] {
                let _ = g.connect(from, DataKind::Image, InRef { node: id, input: input.key });
            }
        });
        r.settle_ends();
        r.keep_arranged();
        self.second = None;
        self.look_at(k.0, Some(out));
        self.opens = Some(ViewMode::SplitImage);
        self.dirty = true;
    }
}
