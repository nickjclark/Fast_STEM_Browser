//! A Filters list in a graph: its line of boxes as a list of layers, for what carries a list
//! elsewhere (undo, Keep filters, a batch save), and how a row's change of Output moves the wire
//! it leaves by.

use std::sync::Arc;

use super::data::DataKind;
use super::FilterBox;
use super::graph::{BoxId, Graph, InRef, Node, OutRef, What};
use crate::filters::{Filter, ImageInfo, Kind, Layer, Params, Value};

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

impl Graph {
    /// The input a list follows back through a box.
    pub fn main_in(&self, id: BoxId) -> Option<InRef> {
        let What::Box(def) = &self.node(id)?.what else { return None };
        let main = def.inputs().into_iter().nth(def.follows()?)?;
        Some(InRef { node: id, input: main.key })
    }

    /// The input of a filter's box that its "With", "Apply to" or "Patches from" reads, if it has
    /// one. With no wire into it the filter reads its own input.
    pub fn second_in(&self, id: BoxId) -> Option<InRef> {
        let What::Box(def) = &self.node(id)?.what else { return None };
        def.inputs().iter().any(|i| i.key == FilterBox::SECOND).then_some(InRef { node: id, input: FilterBox::SECOND })
    }

    /// The list ending at `end` as layers: the route back from it, each row a layer with its
    /// box's number. A "With", "Apply to" or "Patches from" setting says what the box's wire
    /// says: the level the wire comes from, counted as the list counts levels (0 the original, k
    /// after the k-th filter that is on; a row switched off, or a box that is no filter, gives
    /// the level it passes on). With no wire the filter reads its own input, and the setting says
    /// so. [`Graph::add_chain`] makes the boxes and wires back from such a list.
    pub fn list(&self, end: &OutRef) -> Vec<Layer> {
        let route = self.route(end);
        // What the list starts from and each row's output so far, with the level it is.
        let mut levels: Vec<(OutRef, usize)> = route.start.iter().map(|o| (o.clone(), 0)).collect();
        let mut on = 0;
        let mut out = Vec::with_capacity(route.rows.len());
        for row in &route.rows {
            let Some(node) = self.node(row.node) else { continue };
            let Some(f) = filter_of(node) else {
                levels.push((OutRef { node: row.node, output: row.leaves_by.clone() }, on));
                continue;
            };
            let mut params = node.v.clone();
            if let Some(at) = level_setting(f).filter(|at| *at < params.len()) {
                let level = match self.second_in(row.node).and_then(|i| self.wires_into(i).first().map(|w| w.from.clone())) {
                    // A wire from somewhere that isn't a level of this list leaves the setting be.
                    Some(from) => levels.iter().find(|l| l.0 == from).map(|l| l.1),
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

    /// After a change to a row's settings: the row leaves by the output its settings choose
    /// (Bragg's and Strain's Output), so the next row reads that one. When the row is the list's
    /// last, the list's end moves instead: gives the new end.
    pub fn leave_by_choice(&mut self, end: &OutRef, id: BoxId) -> Option<OutRef> {
        let route = self.route_as_wired(end);
        let at = route.rows.iter().position(|row| row.node == id)?;
        let node = self.node(id)?;
        let What::Box(def) = &node.what else { return None };
        let key = def.leaves_by(&node.v);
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

    /// Wires a row's second input to the level `level` names, as [`Graph::add_chain`] does for a
    /// list of layers: 0 what the first filter below it that is on reads, k what the one after
    /// the k-th reads ([`Graph::list`] counts them so). A level that isn't below the row is its
    /// own input: no wire.
    pub fn wire_level(&mut self, end: &OutRef, id: BoxId, level: usize) {
        let Some(to) = self.second_in(id) else { return };
        let route = self.route(end);
        let mut levels: Vec<(OutRef, usize)> = route.start.iter().map(|o| (o.clone(), 0)).collect();
        let mut on = 0;
        for row in route.rows.iter().take_while(|row| row.node != id) {
            let Some(node) = self.node(row.node).filter(|n| n.on) else { continue };
            on += filter_of(node).is_some() as usize;
            levels.push((OutRef { node: row.node, output: row.leaves_by.clone() }, on));
        }
        self.disconnect(to, 0);
        if let Some((from, _)) = levels.into_iter().rev().find(|l| l.1 == level).filter(|_| level < on) {
            let made = self.connect(from, DataKind::Image, to);
            debug_assert!(made.is_ok(), "a wire from a lower row was refused");
        }
    }

    /// Changes a row's settings in the list ending at `end` as the Filters panel does: the row
    /// leaves by the output its settings choose. Gives the list's end, which moves if the last
    /// row's output does.
    pub fn set_row(&mut self, end: &OutRef, id: BoxId, v: Params) -> OutRef {
        self.set(id, v);
        self.leave_by_choice(end, id).unwrap_or_else(|| end.clone())
    }
}

impl Graph {
    /// A graph with one file box and a Filters list on its output `channel`: the list's end.
    pub fn of_list(file: super::graph::FileSpec, channel: &str, layers: &[Layer]) -> (Graph, OutRef) {
        let (mut g, id) = Graph::of_file(file);
        let end = g.add_chain(OutRef::new(id, channel), layers);
        (g, end)
    }

    /// How a point moves between the levels of a list of layers on an image like `info` (the
    /// image after that many switched-on layers, 0 the list's input), through the crops, bins and
    /// rotations between, as [`crate::filters::MapLevels`] asks: for a list read back, before it
    /// is in the window. A point that can't be carried stays where it is.
    pub fn levels_of_list(layers: &[Layer], info: &ImageInfo) -> Box<dyn Fn(usize, usize, [f64; 2]) -> [f64; 2]> {
        use super::{FileId, FileSpec, OnDisk};
        let file = FileId { key: 1, path: Default::default(), version: 0 };
        let mut disk = OnDisk::new();
        disk.tell_like(&file, &["image".to_string()], info, 1);
        let (g, end) = Graph::of_list(FileSpec::Fixed(file), "image", layers);
        let shapes = g.shapes(&disk, None);
        let route = g.route(&end);
        let on = route.rows.into_iter().filter(|r| g.node(r.node).is_some_and(|n| n.on)).map(|r| OutRef { node: r.node, output: r.leaves_by });
        let points: Vec<OutRef> = route.start.into_iter().chain(on).collect();
        Box::new(move |from, to, p| {
            let n = points.len().saturating_sub(1);
            match (points.get(from.min(n)), points.get(to.min(n))) {
                (Some(a), Some(b)) => g.map_point(&shapes, a, b, p).unwrap_or(p),
                _ => p,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filters::Registry;
    use crate::fourd::boxes::VirtualDetector;
    use crate::graph::{FileSpec, SCAN_KEY};

    /// A 4D scan, a virtual detector, then a Gaussian and a Blend on the detector's image.
    #[test]
    fn levels_count_the_filters_of_a_line_and_not_the_box_that_makes_their_image() {
        let info = ImageInfo { w: 8, h: 8, ..Default::default() };
        let layer = |id: &str| Layer::new(Registry::builtin().get(id).unwrap(), &info);
        let (mut g, file) = Graph::of_file(FileSpec::Follow);
        let detector = Node::new(What::Box(Arc::new(VirtualDetector)), vec![Value::Choice(0), Value::Weights(Vec::new())]);
        let image = OutRef::new(detector.id, VirtualDetector::IMAGE);
        let into = InRef { node: detector.id, input: VirtualDetector::SCAN };
        g.add(detector);
        g.connect(OutRef::new(file, SCAN_KEY), DataKind::FourD, into).unwrap();
        let layers = [layer("gaussian"), layer("blend")];
        let end = g.add_chain(image.clone(), &layers);
        let blend = BoxId(layers[1].id);
        let with = g.second_in(blend).unwrap();
        let level_at = level_setting(&layers[1].filter).unwrap();
        // Level 0 is what the first filter reads: the detector's image, not the scan.
        g.wire_level(&end, blend, 0);
        assert_eq!(g.wires_into(with).first().map(|w| w.from.clone()), Some(image));
        let list = g.list(&end);
        assert_eq!(list.len(), 2, "the detector is no layer");
        assert_eq!(list[1].params[level_at].choice(), 0);
        // Level 1 is the Blend's own input: no wire.
        g.wire_level(&end, blend, 1);
        assert!(g.wires_into(with).is_empty());
        assert_eq!(g.list(&end)[1].params[level_at].choice(), 1);
    }
}
