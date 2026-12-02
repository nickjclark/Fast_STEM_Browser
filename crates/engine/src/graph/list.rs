//! A Filters list in a graph: the list read out of its line of boxes, and the rules that keep the
//! boxes' wires in step with what the list says when a row's settings change. The window's
//! Filters panel and Save both go by these.

use std::sync::Arc;

use super::data::DataKind;
use super::def::FilterBox;
use super::graph::{BoxId, Graph, InRef, Node, OutRef, What};
use crate::layers::{Filter, ImageInfo, Kind, Layer, Params, Value};

/// The filter a box holds.
fn filter_of(node: &Node) -> Option<&Arc<dyn Filter>> {
    match &node.what {
        What::Box(def) => def.as_filter(),
        What::File(_) => None,
    }
}

/// Where among a filter's settings its "With", "Apply to" or "Patches from" is, if it has one.
fn level_setting(f: &Arc<dyn Filter>) -> Option<usize> {
    f.params(&ImageInfo::default()).iter().position(|d| matches!(d.kind, Kind::Level))
}

/// The second input of a filter's box: what its "With", "Apply to" or "Patches from" reads.
fn second_in(id: BoxId) -> InRef {
    InRef { node: id, input: FilterBox::SECOND }
}

impl Graph {
    /// The input a list follows back through a box.
    pub fn main_in(&self, id: BoxId) -> Option<InRef> {
        let What::Box(def) = &self.node(id)?.what else { return None };
        let main = def.inputs().into_iter().nth(def.main_input()?)?;
        Some(InRef { node: id, input: main.key })
    }

    /// The list ending at `end`: the route back from it, each row a layer with its box's number.
    /// A "With", "Apply to" or "Patches from" setting says what the box's wire says: the level
    /// the wire comes from, counted as the list counts levels (0 the original, k after the k-th
    /// row that is on). With no wire the filter reads its own input, and the setting says so.
    pub fn list(&self, end: &OutRef) -> Vec<Layer> {
        let route = self.route(end);
        // What the list starts from and each row's output so far, with the level it is.
        let mut levels: Vec<(OutRef, usize)> = route.start.iter().map(|o| (o.clone(), 0)).collect();
        let mut on = 0;
        let mut out = Vec::with_capacity(route.rows.len());
        for row in &route.rows {
            let Some(node) = self.node(row.node) else { continue };
            let Some(f) = filter_of(node) else { continue };
            let mut params = node.v.clone();
            if let Some(at) = level_setting(f).filter(|at| *at < params.len()) {
                let level = match self.wires_into(second_in(row.node)).first() {
                    // A wire from somewhere that isn't a level of this list leaves the setting be.
                    Some(w) => levels.iter().find(|l| l.0 == w.from).map(|l| l.1),
                    // Its own input: any level from the one just below it up.
                    None => Some(params[at].choice().max(on)),
                };
                if let Some(level) = level {
                    params[at] = Value::Choice(level);
                }
            }
            out.push(Layer { id: node.id.0, filter: f.clone(), params, on: node.on });
            on += node.on as usize;
            levels.push((OutRef { node: row.node, output: row.leaves_by.clone() }, on));
        }
        out
    }

    /// The rows of the list ending at `end` whose box keeps another "With", "Apply to" or
    /// "Patches from" than its wire says, with the settings the wire says. Before a change to
    /// the list these go into the boxes' settings: the number is what a change keeps.
    pub fn stale_levels(&self, end: &OutRef) -> Vec<Layer> {
        self.list(end).into_iter().filter(|l| level_setting(&l.filter).is_some_and(|at| self.node(BoxId(l.id)).is_some_and(|n| n.v.get(at) != l.params.get(at)))).collect()
    }

    /// What [`Graph::wire_levels`] would change: each row's second input that should be wired
    /// elsewhere, with what it should come from (None: no wire).
    pub fn level_changes(&self, end: &OutRef) -> Vec<(InRef, Option<OutRef>)> {
        let route = self.route(end);
        let Some(start) = route.start.clone() else { return Vec::new() };
        let mut levels = vec![start];
        let mut changes = Vec::new();
        for row in &route.rows {
            let Some(node) = self.node(row.node) else { continue };
            if let Some(level) = filter_of(node).filter(|f| level_setting(f).is_some()).and_then(|f| f.second_input(&node.v)) {
                let want = (level + 1 < levels.len()).then(|| levels[level].clone());
                if want.as_ref() != self.wires_into(second_in(row.node)).first().map(|w| &w.from) {
                    changes.push((second_in(row.node), want));
                }
            }
            if node.on {
                levels.push(OutRef { node: row.node, output: row.leaves_by.clone() });
            }
        }
        changes
    }

    /// Wires each row's second input to the level its setting names, as a list counts levels:
    /// after a change to the list the number stays and the wire moves, as the choice did when the
    /// list was kept as a list. A level that isn't below the row is its own input: no wire.
    pub fn wire_levels(&mut self, end: &OutRef) {
        let changes = self.level_changes(end);
        self.rewire(changes);
    }

    /// Makes the changes [`Graph::level_changes`] gave.
    pub fn rewire(&mut self, changes: Vec<(InRef, Option<OutRef>)>) {
        // Every wire that goes is taken out before one is put in, so that none is refused as a
        // loop through a wire about to go.
        for (to, _) in &changes {
            self.disconnect(*to, 0);
        }
        for (to, want) in changes {
            if let Some(from) = want {
                let made = self.connect(from, DataKind::Image, to);
                debug_assert!(made.is_ok(), "a wire from a lower row was refused");
            }
        }
    }

    /// After a change to a row's settings: the row leaves by the output its settings choose
    /// (Bragg's and Strain's Output), so the next row reads that one. When the row is the list's
    /// last, the list's end moves instead: gives the new end.
    pub fn leave_by_choice(&mut self, end: &OutRef, id: BoxId) -> Option<OutRef> {
        let route = self.route(end);
        let at = route.rows.iter().position(|row| row.node == id)?;
        let node = self.node(id)?;
        let What::Box(def) = &node.what else { return None };
        let outs = def.outputs(&node.v, &[]);
        let key = outs.get(def.default_output(&node.v)).or(outs.first()).map(|o| o.key.clone())?;
        if key == route.rows[at].leaves_by {
            return None;
        }
        let out = OutRef { node: id, output: key };
        match route.rows.get(at + 1).map(|next| self.main_in(next.node)) {
            Some(Some(next)) => drop(self.connect(out, DataKind::Image, next)),
            Some(None) => {}
            None => return Some(out),
        }
        None
    }

    /// Changes a row's settings in the list ending at `end` as the Filters panel does: each
    /// row's "With" keeps its number, the row leaves by the output its settings choose, and the
    /// second inputs follow. Gives the list's end, which moves if the last row's output does.
    pub fn set_row(&mut self, end: &OutRef, id: BoxId, v: Params) -> OutRef {
        for l in self.stale_levels(end) {
            self.set(BoxId(l.id), l.params);
        }
        self.set(id, v);
        let end = self.leave_by_choice(end, id).unwrap_or_else(|| end.clone());
        self.wire_levels(&end);
        end
    }
}

impl Graph {
    /// A graph with one file box and a Filters list on its output `channel`: the list's end.
    pub fn of_list(file: super::graph::FileSpec, channel: &str, layers: &[Layer]) -> (Graph, OutRef) {
        let (mut g, id) = Graph::of_file(file);
        let end = g.add_chain(OutRef::new(id, channel), layers);
        (g, end)
    }
}
