//! A file's filters as a graph. Each file has one recipe: a file box, and for each channel that
//! has filters a line of boxes from that channel's output, ending at the channel's end. A
//! channel's rows are read from the graph here, box by box along the route back from its end,
//! and every change to a list is made to the graph here.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use fsb_engine::graph::{Added, BoxDef, BoxId, DataKind, Feed, FileId, FileKind, FileSpec, Graph, InRef, MadeOn, Node, OnDisk, OutRef, OutputDef, REMOVED, Recipe, SCAN_KEY, Shape, What, channel_keys};
use fsb_engine::filters::{Filter, ImageInfo, Layer, Params, Value};

use super::{LayerPanel, ORIGINAL};
use crate::picture::compare::ViewMode;
use crate::picture::viewer::Viewer;

/// What a save can write, as [`LayerPanel::save_choices`] gives it.
pub(crate) struct ForSaving {
    pub graph: Arc<Graph>,
    /// The end of the list on screen.
    pub line_end: OutRef,
    pub keys: Vec<String>,
    /// The outputs that can be saved, each with its name.
    pub choices: Vec<(String, OutRef)>,
    /// The one the picture shows.
    pub shown: usize,
}

/// A row of a channel's list, as its box in the graph has it.
#[derive(Clone)]
pub(crate) struct Row {
    /// The box's number.
    pub id: u64,
    pub filter: Arc<dyn Filter>,
    /// The box's settings. A "With", "Apply to" or "Patches from" among them is not what the row
    /// reads: the wire into its second input is ([`Row::with`]).
    pub params: Params,
    pub on: bool,
    /// Where the wire into its second input comes from. None: the filter reads its own input.
    pub with: Option<OutRef>,
}

/// A row of the list on screen: a box on the line, a filter's or any other (a virtual detector).
#[derive(Clone)]
pub(crate) struct LineRow {
    /// The box's number.
    pub id: u64,
    pub def: Arc<dyn BoxDef>,
    pub on: bool,
}

/// How far right of the end it reads a box added from a menu is put.
const NEW_STEP: f32 = 250.0;

/// The input a box added by a wire is wired by: the one a list follows, else its first.
pub(crate) fn takes_in(def: &Arc<dyn BoxDef>) -> Option<fsb_engine::graph::InputDef> {
    let inputs = def.inputs();
    def.follows().and_then(|f| inputs.get(f).cloned()).or_else(|| inputs.into_iter().next())
}

/// The key of the output a new box is shown by.
fn node_leaves(node: &Node) -> Option<String> {
    let What::Box(def) = &node.what else { return None };
    let outs = def.outputs(&node.v, &vec![Vec::new(); def.inputs().len()]);
    (!outs.is_empty()).then(|| def.leaves_by(&node.v))
}

/// A recipe for one file: only its file box, which reads the file the recipe belongs to.
fn new_recipe() -> Recipe {
    Recipe::new(Graph::of_file(FileSpec::Follow).0)
}

/// The box that reads the file the recipe belongs to.
fn file_box(r: &Recipe) -> Option<BoxId> {
    r.graph().nodes().iter().find(|n| matches!(n.what, What::File(FileSpec::Follow))).map(|n| n.id)
}

/// A filter's box as a row. None for any other box.
fn row_at(g: &Graph, id: BoxId) -> Option<Row> {
    let node = g.node(id)?;
    let What::Box(def) = &node.what else { return None };
    let filter = def.as_filter()?;
    let with = g.second_in(id).and_then(|i| g.wires_into(i).first().map(|w| w.from.clone()));
    Some(Row { id: node.id.0, filter: filter.clone(), params: node.v.clone(), on: node.on, with })
}

/// A box's new settings after the box has brought them into line with each other (Last never
/// below First).
fn tidied(g: &Graph, id: BoxId, new: Params) -> Params {
    match g.node(id) {
        Some(Node { what: What::Box(def), v, .. }) => def.tidy_settings(v, &new),
        _ => new,
    }
}

/// The rows of the list ending at `end`, bottom first.
fn rows_to(g: &Graph, end: &OutRef) -> Vec<Row> {
    g.route(end).rows.into_iter().filter_map(|row| row_at(g, row.node)).collect()
}

/// Where a row is in the list ending at `end`.
fn row_of(r: &Recipe, end: &OutRef, id: u64) -> Option<usize> {
    r.graph().route(end).rows.iter().position(|row| row.node == BoxId(id))
}

/// A list's end has moved from `old` to `new`: the channels whose list ended at `old`, and the
/// picture if it was on it, go to `new`.
fn move_ends(r: &mut Recipe, old: &OutRef, new: &OutRef) {
    let channels: Vec<OutRef> = r.ends().iter().filter(|e| e.out == *old).map(|e| e.channel.clone()).collect();
    for channel in channels {
        r.set_end(channel, new.clone());
    }
    if r.shown() == Some(old) {
        r.show(Some(new.clone()));
    }
}

/// An output of `now` that `then` still has: itself, or if its box is not in `then`, what that
/// box read, and so on. None if nothing of it is left.
fn survivor(now: &Recipe, then: &Recipe, mut at: Option<OutRef>) -> Option<OutRef> {
    let mut gone = now.clone();
    while let Some(out) = at {
        if then.graph().node(out.node).is_some() {
            return Some(out);
        }
        gone.show(Some(out.clone()));
        gone.remove(out.node);
        at = gone.shown().cloned();
    }
    None
}

/// After a change to a row's settings: the row leaves by the output its settings choose
/// ([`Graph::leave_by_choice`]), so the next row, or the list's end, reads that one.
fn leave_by_choice(r: &mut Recipe, end: &OutRef, id: BoxId) {
    if let Some(out) = r.edit(|g| g.leave_by_choice(end, id)) {
        move_ends(r, end, &out);
    }
}

impl LayerPanel {
    /// A file's channel names, when it comes on screen. A channel's key is its name as the file
    /// was first seen, and stays that: a list stays with its channel.
    pub(crate) fn know_channels(&mut self, file: u64, names: &[String]) {
        let keys = self.book.keys.entry(file).or_default();
        if names.len() > keys.len() {
            let all: Vec<String> = keys.iter().chain(&names[keys.len()..]).cloned().collect();
            *keys = channel_keys(&all);
        }
        // The channel that is the rough picture of the file's scan is the scan: it has its key.
        if let Some(key) = self.book.scan_channels.get(&file).and_then(|c| keys.get_mut(*c)) {
            *key = SCAN_KEY.to_string();
        }
        self.fit(file);
    }

    /// Which of a file's channels is the rough picture of its 4D scan, if it has one, when the
    /// file comes on screen: told before its channels are ([`LayerPanel::know_channels`]).
    pub(crate) fn know_scan_channel(&mut self, file: u64, path: &std::path::Path, names: &[String]) {
        match fsb_engine::reader::scan_channel(path, names) {
            Some(c) => drop(self.book.scan_channels.insert(file, c)),
            None => drop(self.book.scan_channels.remove(&file)),
        }
    }

    /// The channel of a file that is the rough picture of its 4D scan, if it has one.
    pub(crate) fn scan_channel(&self, file: u64) -> Option<usize> {
        self.book.scan_channels.get(&file).copied()
    }

    /// The key of that scan among what the file holds.
    pub(crate) fn scan_key(&self, file: u64) -> Option<String> {
        self.channel_keys(file).get(self.scan_channel(file)?).cloned()
    }

    /// After a file's channels were told to `disk` as images: the one that is the rough picture
    /// of its scan is told as the scan, from `extras` once the file has said what it holds.
    pub(super) fn tell_scan(&self, disk: &mut OnDisk, file: &FileId, extras: &[(OutputDef, Shape)]) {
        let Some(key) = self.scan_channel(file.key).and_then(|c| self.channel_keys(file.key).get(c)) else { return };
        disk.tell_as(file, key, super::asking::scan_told(key, extras));
    }

    /// A file's recipe is fitted to the channels it is known by, so that a later file's
    /// channels can be matched to them by place ([`Recipe::refit`]).
    pub(super) fn fit(&mut self, file: u64) {
        let (Some(r), Some(keys)) = (self.book.recipes.get_mut(&file), self.book.keys.get(&file)) else { return };
        // A wire from the file's scan or a spectrum image waits until the file has said what it holds.
        let beyond = file_box(r).is_some_and(|b| r.graph().wires().iter().any(|w| w.from.node == b && !keys.contains(&w.from.output)));
        if beyond && !self.book.seconds.knows_extras(file) {
            return;
        }
        let id = FileId { key: file, path: PathBuf::new(), version: 0 };
        let mut disk = OnDisk::new();
        disk.tell_like(&id, keys, &ImageInfo::default(), 1);
        disk.tell_also(&id, self.book.seconds.extras(file));
        if let Some(key) = self.book.scan_channels.get(&file).and_then(|c| keys.get(*c)) {
            disk.tell_as(&id, key, super::asking::scan_told(key, self.book.seconds.extras(file)));
        }
        for (f, outs) in self.book.seconds.told(r.graph()) {
            disk.tell(&f, outs);
        }
        r.refit(&disk, Some(&id));
    }

    /// Gives a file the recipe of the file left, fitted to it ([`Recipe::carried`]): `from_info`
    /// is the image left and `info` the one arrived at. Gives how the recipe looks, the boxes
    /// switched off because the file can't run them, and the slow ones, which wait; none if it
    /// is the recipe the file has already.
    pub(crate) fn carry_graph(&mut self, from: u64, from_info: &ImageInfo, to: &FileId, info: &ImageInfo, frames: usize, parked: &HashSet<BoxId>) -> Option<(u64, Vec<BoxId>, Vec<BoxId>)> {
        let r = self.book.recipes.get(&from)?;
        let left = FileId { key: from, path: PathBuf::new(), version: 0 };
        let then = self.disk_for(&left, from_info, 1, r.graph());
        let old = r.graph().shapes(&then, Some(&left));
        let now = self.disk_for(to, info, frames, r.graph());
        let carried = r.carried(&now, Some(to), &old, parked);
        // None of the wires from the file box found an output of its kind here: it is not put on the file.
        if let Some(file) = file_box(&carried.recipe) {
            let from_file = carried.recipe.graph().wires().iter().filter(|w| w.from.node == file).count();
            if from_file > 0 && carried.broken.iter().filter(|w| w.from.node == file).count() == from_file {
                return None;
            }
        }
        let print = carried.recipe.fingerprint();
        if self.book.recipes.get(&to.key).is_some_and(|own| own.fingerprint() == print) {
            return Some((print, Vec::new(), Vec::new()));
        }
        let slow = carried.recipe.graph().nodes().iter().filter(|n| n.on && matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.slow()))).map(|n| n.id).collect();
        self.book.recipes.insert(to.key, carried.recipe);
        self.link.dirty = true;
        Some((print, carried.parked, slow))
    }

    /// Changing channel inside a file whose filters are lines: the line of the channel left is
    /// copied onto the channel reached ([`Recipe::copy_route`]), unless that has a line of its own.
    /// A line copied before and left as it was, with nothing run, is replaced. Gives how
    /// the new line looks and its slow boxes, none if nothing was copied.
    pub(crate) fn copy_line(&mut self, from: (u64, usize), to: (u64, usize)) -> Option<(u64, Vec<BoxId>)> {
        let (from_out, to_out) = (self.channel_out(from)?, self.channel_out(to)?);
        let r = self.book.recipes.get_mut(&to.0).filter(|r| !r.is_graph())?;
        let source = r.end_of(&from_out)?.clone();
        if from == to || r.graph().route(&source).rows.is_empty() {
            return None;
        }
        if let Some(own) = r.end_of(&to_out).cloned() {
            let mine: Vec<BoxId> = r.graph().route(&own).rows.iter().map(|row| row.node).collect();
            if !mine.is_empty() {
                let print = r.graph().fingerprint_of(&own);
                if self.follow.keeps_line(to, print, mine.iter().any(|b| self.engine.run_status(*b).is_some())) {
                    return None;
                }
                for b in mine {
                    r.remove(b);
                }
            }
        }
        let end = r.copy_route(&source, to_out);
        let print = r.graph().fingerprint_of(&end);
        let slow = r.graph().route(&end).rows.iter().filter_map(|row| r.graph().node(row.node)).filter(|n| n.on && matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.slow()))).map(|n| n.id).collect();
        self.link.dirty = true;
        Some((print, slow))
    }

    /// A file's channel keys in its recipe, in the channels' order.
    pub(super) fn channel_keys(&self, file: u64) -> &[String] {
        self.book.keys.get(&file).map_or(&[], |keys| keys.as_slice())
    }

    /// The image after each switched-on row of the list on screen, where it starts first (the
    /// file's own channel, or the output of a box that joins): where the list's result and the
    /// two sides of a comparison are asked for. A list whose first box has no wire has its rows
    /// alone. None if there is no list.
    pub(crate) fn points(&self, k: (u64, usize)) -> Option<Vec<OutRef>> {
        let (r, end) = self.end(k)?;
        let g = r.graph();
        let route = g.route(end);
        let on = route.rows.into_iter().filter(|row| g.node(row.node).is_some_and(|n| n.on)).map(|row| OutRef { node: row.node, output: row.leaves_by });
        let points: Vec<OutRef> = route.start.into_iter().chain(on).collect();
        (!points.is_empty()).then_some(points)
    }

    /// A file's recipe.
    pub(crate) fn recipe(&self, file: u64) -> Option<&Recipe> {
        self.book.recipes.get(&file)
    }

    /// Whether the file's filters are more than lines ([`Recipe::is_graph`]).
    pub(crate) fn is_graph(&self, file: u64) -> bool {
        self.book.recipes.get(&file).is_some_and(Recipe::is_graph)
    }

    /// For a change: the channel's output, with the file's recipe, the channel's key and its
    /// list made if they weren't there. A channel whose name isn't known is keyed by its place.
    pub(super) fn open_list(&mut self, k: (u64, usize)) -> Option<OutRef> {
        let keys = self.book.keys.entry(k.0).or_default();
        if keys.len() <= k.1 {
            let mut names = keys.clone();
            names.resize(k.1 + 1, String::new());
            *keys = channel_keys(&names);
        }
        let r = self.book.recipes.entry(k.0).or_insert_with(new_recipe);
        if file_box(r).is_none() {
            r.edit(|g| g.add(Node::new(What::File(FileSpec::Follow), Vec::new())));
        }
        self.fit(k.0);
        let channel = self.channel_out(k)?;
        let r = self.book.recipes.get_mut(&k.0)?;
        if r.end_of(&channel).is_none() {
            r.set_end(channel.clone(), channel.clone());
        }
        Some(channel)
    }

    /// The image on screen is this one.
    fn on_screen(&self, k: (u64, usize)) -> bool {
        self.source.as_ref().is_some_and(|s| (s.id.0, s.id.1) == k)
    }

    /// The end of the list that leads to what the picture shows of an image, with its file's
    /// recipe: for the image on screen, what the recipe shows when that is not the end of the
    /// channel's own list; otherwise the end of the channel's list. None if there is no list.
    pub(super) fn end(&self, k: (u64, usize)) -> Option<(&Recipe, &OutRef)> {
        let r = self.book.recipes.get(&k.0)?;
        if let Some(shown) = r.shown().filter(|_| self.on_screen(k)) {
            return Some((r, shown));
        }
        Some((r, r.end_of(&self.channel_out(k)?)?))
    }

    /// The size of the picture the image shows, as last seen: width, height and pixel size.
    pub(crate) fn picture_size(&self, k: (u64, usize)) -> Option<(usize, usize, Option<f64>)> {
        self.link.result_frames.get(&k).copied()
    }

    /// The box the image's line starts at, if it starts at a box (a Mix) and not at the file's channel.
    pub(crate) fn line_start(&self, k: (u64, usize)) -> Option<u64> {
        let (r, end) = self.end(k)?;
        let start = r.graph().route(end).start?;
        (Some(&start) != self.channel_out(k).as_ref()).then_some(start.node.0)
    }

    /// The image has a list, if only an empty one.
    pub(crate) fn has_list(&self, k: (u64, usize)) -> bool {
        self.end(k).is_some()
    }

    /// The filters of the list on screen, bottom first, read from its file's graph. Empty if it
    /// has no list.
    pub(crate) fn rows(&self, k: (u64, usize)) -> Vec<Row> {
        self.end(k).map_or_else(Vec::new, |(r, end)| rows_to(r.graph(), end))
    }

    /// Every row of the list on screen, bottom first: each box on its line, a filter's or not.
    pub(crate) fn line(&self, k: (u64, usize)) -> Vec<LineRow> {
        let Some((r, end)) = self.end(k) else { return Vec::new() };
        let g = r.graph();
        let row = |row: fsb_engine::graph::Row| match g.node(row.node) {
            Some(Node { id, what: What::Box(def), on, .. }) => Some(LineRow { id: id.0, def: def.clone(), on: *on }),
            _ => None,
        };
        g.route(end).rows.into_iter().filter_map(row).collect()
    }

    /// Where a box is on the list on screen, from the bottom, among every box on it.
    pub(crate) fn place_of(&self, k: (u64, usize), id: u64) -> Option<usize> {
        let (r, end) = self.end(k)?;
        row_of(r, end, id)
    }

    /// Which of the list's points ([`LayerPanel::points`]) a level of its layers is
    /// ([`LayerPanel::as_layers`]): what the filter after that many switched-on filters reads, or
    /// past them all the list's result. Boxes that are no filters are no layers.
    pub(crate) fn point_of_level(&self, k: (u64, usize), level: usize) -> usize {
        let Some((r, end)) = self.end(k) else { return level };
        let g = r.graph();
        let (mut point, mut filters) = (0, 0);
        for row in g.route(end).rows {
            let Some(node) = g.node(row.node).filter(|n| n.on) else { continue };
            if matches!(&node.what, What::Box(def) if def.as_filter().is_some()) {
                if filters == level {
                    return point;
                }
                filters += 1;
            }
            point += 1;
        }
        point
    }

    /// One filter's row of a channel's list, by its box's number.
    pub(crate) fn row(&self, k: (u64, usize), id: u64) -> Option<Row> {
        self.rows(k).into_iter().find(|l| l.id == id)
    }

    /// The list on screen as layers ([`Graph::list`]): what undo, Keep filters and a saved list
    /// carry, and what is made into boxes again. Empty if it has no list.
    pub(crate) fn as_layers(&self, k: (u64, usize)) -> Vec<Layer> {
        self.end(k).map_or_else(Vec::new, |(r, end)| r.graph().list(end))
    }

}

mod files;
mod list;
mod boxes;
mod outputs;

#[cfg(test)]
#[path = "recipes_tests.rs"]
mod tests;
