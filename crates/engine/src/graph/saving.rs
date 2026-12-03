//! What a save works from: the part of a graph behind an output, the output a box's Removed is,
//! and the ending of a file's name for a box that saves.

use std::collections::HashSet;

use super::def::SaveAs;
use super::graph::{BoxId, Graph, InRef, OutRef, REMOVED, What};

impl Graph {
    /// The part of the graph behind an output: the box it belongs to and every box that feeds
    /// it, with the wires between them. For a box's Removed, only what its Removed is made from.
    /// Boxes keep their numbers, places and settings.
    pub fn behind(&self, o: &OutRef) -> Graph {
        let reached: HashSet<BoxId> = self.walk_back(o).into_iter().map(|(r, _)| r.node).collect();
        // A box's Removed is made from one of its inputs only.
        let only = (o.output == REMOVED)
            .then(|| self.node(o.node).zip(self.def(o.node)))
            .flatten()
            .and_then(|(node, def)| def.removed_from(&node.v, &self.feeds(o.node, def, &|_| None)).and_then(|i| def.inputs().get(i).map(|i| i.key)));
        Graph {
            nodes: self.nodes.iter().filter(|n| reached.contains(&n.id)).cloned().collect(),
            wires: self.wires.iter().filter(|w| reached.contains(&w.from.node) && reached.contains(&w.to.node) && !(w.to.node == o.node && only.is_some_and(|k| w.to.input != k))).cloned().collect(),
        }
    }

    /// The box's Removed output, if it has one.
    pub fn removed_of(&self, id: BoxId) -> Option<OutRef> {
        let (node, def) = self.node(id).zip(self.def(id))?;
        def.removed_from(&node.v, &self.feeds(id, def, &|_| None))?;
        Some(OutRef { node: id, output: REMOVED.to_string() })
    }

    /// Where a box that saves reads from: what is wired into its first input.
    pub fn saved_by(&self, id: BoxId) -> Option<OutRef> {
        let def = self.def(id)?;
        let input = def.inputs().into_iter().next()?;
        self.wires_into(InRef { node: id, input: input.key }).first().map(|w| w.from.clone())
    }

    /// The boxes that save, each with the format it writes and what is wired into it. A box with
    /// nothing wired in is left out.
    pub fn savers(&self) -> Vec<(BoxId, SaveAs, OutRef)> {
        self.nodes
            .iter()
            .filter_map(|n| {
                let What::Box(def) = &n.what else { return None };
                Some((n.id, def.saves_as(&n.v)?, self.saved_by(n.id)?))
            })
            .collect()
    }

    /// Whether the graph has a box that saves, wired or not.
    pub fn has_savers(&self) -> bool {
        self.nodes.iter().any(|n| matches!(&n.what, What::Box(def) if def.saves_as(&n.v).is_some()))
    }

    /// The ending a box that saves gives its file's name: the label typed on it, else `_` and
    /// the name of the output it reads (`_gaussian`, `_fft_low`, `_HAADF`). Characters that a
    /// file name cannot hold are replaced.
    pub fn ending_of(&self, id: BoxId) -> String {
        let typed = self.node(id).map(|n| n.label.clone()).unwrap_or_default();
        let ending = if typed.is_empty() { self.default_ending(id) } else { typed };
        ending.chars().map(|c| if "\\/:*?\"<>|".contains(c) || c.is_control() { '_' } else { c }).collect()
    }

    /// The ending a box that saves has while none is typed on it: `_` and the name of the output
    /// it reads.
    pub fn default_ending(&self, id: BoxId) -> String {
        match self.saved_by(id) {
            Some(from) => match self.node(from.node).map(|n| &n.what) {
                Some(What::Box(def)) => {
                    let first = self.outputs_of(from.node).first().is_some_and(|o| o.key == from.output);
                    let tail = if first || from.output == "result" { String::new() } else { format!("_{}", from.output) };
                    format!("_{}{tail}", def.id())
                }
                _ => format!("_{}", from.output),
            },
            None => "_saved".to_string(),
        }
    }

    /// Gives a box a label (see [`super::Node::label`]).
    pub fn set_label(&mut self, id: BoxId, label: String) {
        if let Some(n) = self.nodes.iter_mut().find(|n| n.id == id) {
            n.label = label;
        }
    }
}
