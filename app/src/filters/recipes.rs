//! A file's filters as a graph. Each file has one recipe: a file box, and for each channel that
//! has filters a line of boxes from that channel's output, ending at the channel's end. A
//! channel's rows are read from the graph here, box by box along the route back from its end,
//! and every change to a list is made to the graph here.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use fsb_engine::graph::{Added, BoxDef, BoxId, DataKind, Feed, FileId, FileKind, FileSpec, Graph, InRef, MadeOn, Node, OnDisk, OutRef, OutputDef, REMOVED, Recipe, Shape, What, channel_keys};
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
        let keys = self.keys.entry(file).or_default();
        if names.len() > keys.len() {
            let all: Vec<String> = keys.iter().chain(&names[keys.len()..]).cloned().collect();
            *keys = channel_keys(&all);
        }
        self.fit(file);
    }

    /// A file's recipe is fitted to the channels it is known by, so that a later file's
    /// channels can be matched to them by place ([`Recipe::refit`]).
    pub(super) fn fit(&mut self, file: u64) {
        let (Some(r), Some(keys)) = (self.recipes.get_mut(&file), self.keys.get(&file)) else { return };
        // A wire from the file's scan or a spectrum image waits until the file has said what it holds.
        let beyond = file_box(r).is_some_and(|b| r.graph().wires().iter().any(|w| w.from.node == b && !keys.contains(&w.from.output)));
        if beyond && !self.seconds.knows_extras(file) {
            return;
        }
        let id = FileId { key: file, path: PathBuf::new(), version: 0 };
        let mut disk = OnDisk::new();
        disk.tell_like(&id, keys, &ImageInfo::default(), 1);
        disk.tell_also(&id, self.seconds.extras(file));
        for (f, outs) in self.seconds.told(r.graph()) {
            disk.tell(&f, outs);
        }
        r.refit(&disk, Some(&id));
    }

    /// Gives a file the recipe of the file left, fitted to it ([`Recipe::carried`]): `from_info`
    /// is the image left and `info` the one arrived at. Gives how the recipe looks, the boxes
    /// switched off because the file can't run them, and the slow ones, which wait; none if it
    /// is the recipe the file has already.
    pub(crate) fn carry_graph(&mut self, from: u64, from_info: &ImageInfo, to: &FileId, info: &ImageInfo, frames: usize, parked: &HashSet<BoxId>) -> Option<(u64, Vec<BoxId>, Vec<BoxId>)> {
        let r = self.recipes.get(&from)?;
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
        if self.recipes.get(&to.key).is_some_and(|own| own.fingerprint() == print) {
            return Some((print, Vec::new(), Vec::new()));
        }
        let slow = carried.recipe.graph().nodes().iter().filter(|n| n.on && matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.slow()))).map(|n| n.id).collect();
        self.recipes.insert(to.key, carried.recipe);
        self.dirty = true;
        Some((print, carried.parked, slow))
    }

    /// Changing channel inside a file whose filters are lines: the line of the channel left is
    /// copied onto the channel reached ([`Recipe::copy_route`]), unless that has a line of its own.
    /// A line copied before and left as it was, with nothing run, is replaced. Gives how
    /// the new line looks and its slow boxes, none if nothing was copied.
    pub(crate) fn copy_line(&mut self, from: (u64, usize), to: (u64, usize)) -> Option<(u64, Vec<BoxId>)> {
        let (from_out, to_out) = (self.channel_out(from)?, self.channel_out(to)?);
        let r = self.recipes.get_mut(&to.0).filter(|r| !r.is_graph())?;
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
        self.dirty = true;
        Some((print, slow))
    }

    /// The files a graph is worked out on as the window knows them: this file with its channels
    /// (`info`, `frames`) and what else it holds, and each second file the graph reads.
    fn disk_for(&self, file: &FileId, info: &ImageInfo, frames: usize, graph: &Graph) -> OnDisk {
        let mut disk = OnDisk::new();
        disk.tell_like(file, self.channel_keys(file.key), info, frames);
        disk.tell_also(file, self.seconds.extras(file.key));
        for (f, outs) in self.seconds.told(graph) {
            disk.tell(&f, outs);
        }
        disk
    }

    /// Whether the file has any filters: a box that is not the file's.
    pub(crate) fn has_filters(&self, file: u64) -> bool {
        self.recipes.get(&file).is_some_and(|r| r.graph().nodes().iter().any(|n| matches!(n.what, What::Box(_))))
    }

    /// The file's filters with the file they are on (`name`, and its outputs), as a filters file keeps it.
    pub(crate) fn made_on(&self, file: &FileId, name: &str, info: &ImageInfo, frames: usize) -> Option<MadeOn> {
        let r = self.recipes.get(&file.key)?;
        let disk = self.disk_for(file, info, frames, r.graph());
        MadeOn::of(r, name, &r.graph().shapes(&disk, Some(file)))
    }

    /// What kind of file this is, from what it gives.
    fn kind_of_file(&self, file: &FileId, info: &ImageInfo, frames: usize) -> FileKind {
        let (graph, first) = Graph::of_file(FileSpec::Follow);
        let disk = self.disk_for(file, info, frames, &graph);
        FileKind::of_outputs(graph.shapes(&disk, Some(file)).iter().filter(|s| s.0.node == first).map(|s| s.1.kind))
    }

    /// Puts filters read from a filters file on the file in the place of what it has, fitted as
    /// browsing fits a graph ([`Recipe::carried`]); the picture, the canvas and the selection go
    /// to it. Gives the boxes switched off because the file can't run them. A refusal, with the
    /// words for it, leaves the file as it was.
    pub(crate) fn load_filters(&mut self, recipe: Recipe, to: &FileId, info: &ImageInfo, frames: usize, parked: &HashSet<BoxId>) -> Result<Vec<BoxId>, String> {
        if !recipe.graph().nodes().iter().any(|n| matches!(n.what, What::Box(_))) {
            return Err("No filters in this file".to_string());
        }
        if let Some(made) = recipe.made_on().filter(|m| m.kind != self.kind_of_file(to, info, frames)) {
            return Err(made.kind.made_for().to_string());
        }
        let now = self.disk_for(to, info, frames, recipe.graph());
        // Without the file they were made on the settings are taken as they are, and brought into range.
        let mut old = recipe.made_on_shapes();
        if old.is_empty() {
            old = recipe.graph().shapes(&now, Some(to));
        }
        let carried = recipe.carried(&now, Some(to), &old, parked);
        self.recipes.insert(to.key, carried.recipe);
        self.know_channels(to.key, &info.channels);
        if let Some(r) = self.recipes.get(&to.key) {
            if self.selection().iter().any(|id| *id != super::ORIGINAL && r.graph().node(BoxId(*id)).is_none()) {
                self.deselect();
            }
        }
        self.canvas.fit(to.key);
        self.dirty = true;
        Ok(carried.parked)
    }

    /// A channel's output of its file's box, from the channel's number. The one place a number
    /// becomes a key. None if the file has no recipe, or the channel no key yet: it has no list.
    pub(super) fn channel_out(&self, k: (u64, usize)) -> Option<OutRef> {
        let key = self.keys.get(&k.0)?.get(k.1)?;
        Some(OutRef::new(file_box(self.recipes.get(&k.0)?)?, key))
    }

    /// What a save of a file's channel works on: the file's graph and the end of the list on
    /// screen (with no list, a graph of the file alone and the channel itself), and the keys of
    /// the file's channels. `names` are the file's channel names, for a file with no keys yet.
    pub(crate) fn for_saving(&self, k: (u64, usize), names: &[String]) -> (Arc<Graph>, OutRef, Vec<String>) {
        let known = self.channel_keys(k.0);
        let keys = if known.len() > k.1 { known.to_vec() } else { fsb_engine::graph::keys_for(names, k.1 + 1) };
        if let Some((r, channel)) = self.recipes.get(&k.0).zip(self.channel_out(k)) {
            let out = self.end(k).map_or(channel, |(_, end)| end.clone());
            return (Arc::new(r.graph().clone()), out, keys);
        }
        let (g, out) = Graph::of_list(FileSpec::Follow, &keys[k.1], &[]);
        (Arc::new(g), out, keys)
    }

    /// What File > Save can write for the image on screen: the graph, the end of the list on screen
    /// and the keys of the channel ([`LayerPanel::for_saving`]), with the outputs that can be saved,
    /// each named, and which of them the picture shows. With nothing selected, only the list's
    /// end. With one box selected, its result and its Removed, and with `residual` on screen the
    /// Removed is what is shown. With several, the result of each, the last shown.
    pub(crate) fn save_choices(&self, k: (u64, usize), names: &[String], residual: bool) -> ForSaving {
        let (graph, end, keys) = self.for_saving(k, names);
        let g = &*graph;
        let name_of = |o: &OutRef| match g.node(o.node).map(|n| &n.what) {
            Some(What::Box(def)) if o.output == REMOVED => def.removed_name().to_string(),
            Some(What::Box(def)) => def.name().to_string(),
            _ => o.output.clone(),
        };
        let rows = g.route(&end).rows;
        // The output of a selected box that the picture shows: the end where that is its box's.
        let result = |id: BoxId| -> Option<OutRef> {
            if end.node == id && end.output != REMOVED {
                return Some(end.clone());
            }
            if let Some(row) = rows.iter().find(|r| r.node == id) {
                return Some(OutRef { node: id, output: row.leaves_by.clone() });
            }
            let (node, What::Box(def)) = g.node(id).map(|n| (n, &n.what))? else { return None };
            (!def.outputs(&node.v, &vec![Vec::new(); def.inputs().len()]).is_empty()).then(|| OutRef { node: id, output: def.leaves_by(&node.v) })
        };
        let mut boxes: Vec<BoxId> = self.selection().into_iter().filter(|id| *id != ORIGINAL).map(BoxId).filter(|id| g.node(*id).is_some_and(|n| matches!(n.what, What::Box(_)))).collect();
        boxes.sort_by_key(|id| rows.iter().position(|r| r.node == *id).unwrap_or(usize::MAX));
        let mut choices: Vec<(String, OutRef)> = Vec::new();
        let mut shown = 0;
        for id in &boxes {
            let Some(out) = result(*id) else { continue };
            choices.push((name_of(&out), out));
            if let (true, Some(removed)) = (boxes.len() == 1, g.removed_of(*id)) {
                if choices[0].1 != removed {
                    choices.push((name_of(&removed), removed));
                    shown = if residual { 1 } else { 0 };
                }
            }
        }
        if boxes.len() > 1 {
            shown = choices.len().saturating_sub(1);
        }
        if choices.is_empty() {
            choices.push((name_of(&end), end.clone()));
            shown = 0;
        }
        // Two compared: each of the two, and their difference, from a Compare box added to this copy of the graph.
        let pair = self.second.as_ref().and_then(|_| self.source.as_ref().filter(|s| (s.id.0, s.id.1) == k)).and_then(|s| self.asking(s)).and_then(|a| self.pair_in(&a).map(|p| (p.clone(), a.same_size(&p.0, &p.1))));
        // A third and fourth beside them are offered too, before the difference.
        let more = self.source.as_ref().and_then(|s| self.asking(s)).map_or_else(Vec::new, |a| self.more_in(&a));
        let pair_choices = pair.as_ref().map(|((first, second), _)| [first, second].into_iter().chain(&more).map(|o| (name_of(o), o.clone())).collect::<Vec<_>>());
        let mut graph = graph;
        if let (Some(((first, second), same_size)), Some(found)) = (pair, pair_choices) {
            choices = found;
            shown = 1;
            if let (true, Some(def)) = (same_size && more.is_empty(), self.boxes.defs.iter().find(|d| d.compares().is_some())) {
                let node = Node::new(What::Box(def.clone()), Vec::new());
                let out = OutRef { node: node.id, output: def.leaves_by(&node.v) };
                let id = node.id;
                let inputs = def.inputs();
                let g = Arc::make_mut(&mut graph);
                g.add(node);
                for (from, input) in [(first, &inputs[0]), (second, &inputs[1])] {
                    let _ = g.connect(from, DataKind::Image, InRef { node: id, input: input.key });
                }
                choices.push(("Difference".to_string(), out));
                shown = if residual { 2 } else { 1 };
            }
        }
        ForSaving { graph, line_end: end, keys, choices, shown }
    }

    /// A file's channel keys in its recipe, in the channels' order.
    pub(super) fn channel_keys(&self, file: u64) -> &[String] {
        self.keys.get(&file).map_or(&[], |keys| keys.as_slice())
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
        self.recipes.get(&file)
    }

    /// Whether the file's filters are more than lines ([`Recipe::is_graph`]).
    pub(crate) fn is_graph(&self, file: u64) -> bool {
        self.recipes.get(&file).is_some_and(Recipe::is_graph)
    }

    /// For a change: the channel's output, with the file's recipe, the channel's key and its
    /// list made if they weren't there. A channel whose name isn't known is keyed by its place.
    pub(super) fn open_list(&mut self, k: (u64, usize)) -> Option<OutRef> {
        let keys = self.keys.entry(k.0).or_default();
        if keys.len() <= k.1 {
            let mut names = keys.clone();
            names.resize(k.1 + 1, String::new());
            *keys = channel_keys(&names);
        }
        let r = self.recipes.entry(k.0).or_insert_with(new_recipe);
        if file_box(r).is_none() {
            r.edit(|g| g.add(Node::new(What::File(FileSpec::Follow), Vec::new())));
        }
        self.fit(k.0);
        let channel = self.channel_out(k)?;
        let r = self.recipes.get_mut(&k.0)?;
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
        let r = self.recipes.get(&k.0)?;
        if let Some(shown) = r.shown().filter(|_| self.on_screen(k)) {
            return Some((r, shown));
        }
        Some((r, r.end_of(&self.channel_out(k)?)?))
    }

    /// The size of the picture the image shows, as last seen: width, height and pixel size.
    pub(crate) fn picture_size(&self, k: (u64, usize)) -> Option<(usize, usize, Option<f64>)> {
        self.result_frames.get(&k).copied()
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

    /// The rows of the list on screen, bottom first, read from its file's graph. Empty if it has
    /// no list.
    pub(crate) fn rows(&self, k: (u64, usize)) -> Vec<Row> {
        self.end(k).map_or_else(Vec::new, |(r, end)| rows_to(r.graph(), end))
    }

    /// One row of a channel's list, by its box's number.
    pub(crate) fn row(&self, k: (u64, usize), id: u64) -> Option<Row> {
        self.rows(k).into_iter().find(|l| l.id == id)
    }

    /// The list on screen as layers ([`Graph::list`]): what undo, Keep filters and a saved list
    /// carry, and what is made into boxes again. Empty if it has no list.
    pub(crate) fn as_layers(&self, k: (u64, usize)) -> Vec<Layer> {
        self.end(k).map_or_else(Vec::new, |(r, end)| r.graph().list(end))
    }

    /// What a row's "With", "Apply to" or "Patches from" can read, bottom first: the file's own
    /// image, then the result of each row below it. The last is the row's own input, which it
    /// reads with no wire.
    pub(crate) fn with_choices(&self, k: (u64, usize), id: u64) -> Vec<(String, OutRef)> {
        let Some((r, end)) = self.end(k) else { return Vec::new() };
        let g = r.graph();
        let route = g.route(end);
        // The line's start is the file's own image, or the box it starts at.
        let start_name = |s: &OutRef| match g.node(s.node).map(|n| &n.what) {
            Some(What::Box(def)) => def.name().to_string(),
            _ => "Original".to_string(),
        };
        let mut out: Vec<(String, OutRef)> = route.start.iter().map(|s| (start_name(s), s.clone())).collect();
        for row in route.rows.iter().take_while(|row| row.node != BoxId(id)) {
            let Some(n) = g.node(row.node) else { continue };
            let What::Box(def) = &n.what else { continue };
            let off = if n.on { "" } else { " (off)" };
            out.push((format!("After {}{off}", def.name()), OutRef { node: row.node, output: row.leaves_by.clone() }));
        }
        if let Some(last) = out.last_mut() {
            last.0 += " (this filter's input)";
        }
        out
    }

    /// Sets what a row's "With", "Apply to" or "Patches from" reads: a wire from `from` into its
    /// second input, or with None no wire, so that it reads its own input. The wire stays on the
    /// box it comes from when rows are moved or switched off.
    pub(crate) fn set_with(&mut self, k: (u64, usize), id: u64, from: Option<OutRef>) {
        self.change_list(k, |r, _, end| {
            let Some(to) = row_of(r, end, id).and_then(|_| r.graph().second_in(BoxId(id))) else { return };
            r.edit(|g| match from {
                Some(from) => drop(g.connect(from, DataKind::Image, to)),
                None => g.disconnect(to, 0),
            });
        });
    }

    /// A change to the list on screen, made to the graph. It is given the channel's output and
    /// the list's end.
    fn change_list(&mut self, k: (u64, usize), change: impl FnOnce(&mut Recipe, &OutRef, &OutRef)) {
        let Some(channel) = self.open_list(k) else { return };
        let Some(end) = self.end(k).map(|(_, end)| end.clone()) else { return };
        let Some(r) = self.recipes.get_mut(&k.0) else { return };
        change(r, &channel, &end);
    }

    /// Gives a channel an empty list if it has none.
    pub(crate) fn begin_list(&mut self, k: (u64, usize)) {
        self.open_list(k);
    }

    /// Adds a row at the end of the list on screen. Gives its number.
    pub(crate) fn add_row(&mut self, k: (u64, usize), l: Layer) -> u64 {
        self.insert_row(k, l, usize::MAX)
    }

    /// Adds a row at place `at` of the list on screen (0 is the first applied), or at the end if
    /// the list is shorter. Gives its number. A "With", "Apply to" or "Patches from" in its
    /// settings names the level below its place that its wire comes from, as in a list of layers.
    pub(crate) fn insert_row(&mut self, k: (u64, usize), l: Layer, at: usize) -> u64 {
        let id = l.id;
        let level = l.filter.second_input(&l.params);
        self.change_list(k, |r, channel, old| {
            let on_shown = r.shown() == Some(old);
            let end = r.edit(|g| g.add_chain(old.clone(), std::slice::from_ref(&l)));
            move_ends(r, old, &end);
            let rows = r.graph().route(&end).rows.len();
            r.move_row(&end, rows.saturating_sub(1), at);
            let end = if on_shown { r.shown().cloned() } else { r.end_of(channel).cloned() };
            if let (Some(level), Some(end)) = (level, end) {
                r.edit(|g| g.wire_level(&end, BoxId(id), level));
            }
        });
        id
    }

    /// Where a box added to the list on screen goes: the end of the line of the one box selected,
    /// followed on as the list on screen is, else the end of the list on screen.
    pub(super) fn add_end(&self, k: (u64, usize)) -> Option<OutRef> {
        let (r, end) = self.end(k)?;
        let g = r.graph();
        let chosen = match self.selection().as_slice() {
            [one] if *one != ORIGINAL => Some(BoxId(*one)).filter(|id| g.node(*id).is_some_and(|n| matches!(n.what, What::Box(_)))),
            _ => None,
        };
        let found = chosen.and_then(|id| g.end_through(id, &self.line_boxes(k.0)));
        Some(found.unwrap_or_else(|| end.clone()))
    }

    /// Adds a box that reads the line of the selected box, or the list on screen
    /// ([`Recipe::add_reading`]): at the end of it, and selected and shown. A box that joins is
    /// wired from that end by its first input, which makes the file a graph. Its settings are the
    /// defaults for what it reads. `shapes` is what the file's outputs will be. A new box goes a
    /// step right of the end it reads. Gives its number and what was done.
    pub(crate) fn add_box_on_line(&mut self, k: (u64, usize), def: Arc<dyn BoxDef>, shapes: &[(OutRef, OutputDef, Shape)]) -> Option<(BoxId, Added)> {
        self.open_list(k)?;
        let end = self.add_end(k)?;
        let r = self.recipes.get_mut(&k.0)?;
        let mut feeds = vec![Vec::new(); def.inputs().len()];
        if let Some(input) = takes_in(&def) {
            let shape = r.graph().nearest(&end, input.kind, shapes).and_then(|o| shapes.iter().find(|s| s.0 == o)).map(|s| s.2.clone());
            if let Some(at) = def.inputs().iter().position(|i| i.key == input.key) {
                feeds[at] = shape.into_iter().map(|shape| Feed { shape, v: Vec::new() }).collect();
            }
        }
        let mut node = Node::new(What::Box(def.clone()), def.params(&feeds).into_iter().map(|d| d.default).collect());
        if let Some(from) = r.graph().node(end.node) {
            node.pos = [from.pos[0] + NEW_STEP, from.pos[1]];
        }
        let (id, leaves) = (node.id, node_leaves(&node));
        let added = r.add_reading(&end, node, shapes);
        self.select_new(k, id, leaves, added != Added::Unwired);
        Some((id, added))
    }

    /// Adds a box to the file's graph at the place `node` has on the canvas, wired from `wire` (an
    /// output and the kind it carries) by the box's first input if that is given, and selected and
    /// shown. The boxes stay where they are from now on.
    pub(crate) fn add_box_at(&mut self, k: (u64, usize), node: Node, wire: Option<(OutRef, DataKind)>) -> bool {
        if self.open_list(k).is_none() {
            return false;
        }
        let (id, leaves) = (node.id, node_leaves(&node));
        let to = match &node.what {
            What::Box(def) => takes_in(def).map(|i| i.key),
            What::File(_) => None,
        };
        let Some(r) = self.recipes.get_mut(&k.0) else { return false };
        r.edit(|g| {
            g.add(node);
            if let (Some((from, kind)), Some(input)) = (wire, to) {
                let _ = g.connect(from, kind, InRef { node: id, input });
            }
        });
        r.settle_ends();
        r.keep_arranged();
        self.select_new(k, id, leaves, true);
        true
    }

    /// A box just added is the one selected, and the picture shows what it makes if it is wired.
    fn select_new(&mut self, k: (u64, usize), id: BoxId, leaves: Option<String>, wired: bool) {
        if let (true, Some(output)) = (wired, leaves) {
            self.look_at(k.0, Some(OutRef { node: id, output }));
        }
        self.set_selection(vec![id.0]);
        self.before = false;
        self.dirty = true;
    }

    /// Whether the box is a row of the list on screen.
    pub(crate) fn on_list(&self, k: (u64, usize), id: BoxId) -> bool {
        self.rows(k).iter().any(|l| l.id == id.0)
    }

    /// Removes a row. A "With", "Apply to" or "Patches from" that read it goes with it: that
    /// filter reads its own input.
    pub(crate) fn remove_row(&mut self, k: (u64, usize), id: u64) {
        self.change_list(k, |r, _, end| {
            if row_of(r, end, id).is_none() {
                return;
            }
            let g = r.graph();
            let reading: Vec<_> = g.wires().iter().filter(|w| w.from.node == BoxId(id) && g.second_in(w.to.node) == Some(w.to)).map(|w| w.to).collect();
            r.edit(|g| reading.into_iter().for_each(|to| g.disconnect(to, 0)));
            r.remove(BoxId(id));
        });
    }

    /// Moves a row so that it ends up at place `to` of its list. A "With" that the move would
    /// make read from above its own row goes: that filter reads its own input.
    pub(crate) fn move_row(&mut self, k: (u64, usize), id: u64, to: usize) {
        self.change_list(k, |r, _, end| {
            if let Some(at) = row_of(r, end, id) {
                r.move_row(end, at, to);
            }
        });
    }

    /// Switches a row on or off.
    pub(crate) fn switch_row(&mut self, k: (u64, usize), id: u64, on: bool) {
        self.change_list(k, |r, _, end| {
            if row_of(r, end, id).is_some() {
                r.edit(|g| g.set_on(BoxId(id), on));
            }
        });
    }

    /// Changes a row's settings. A changed Output moves the wire the row leaves by.
    pub(crate) fn set_params(&mut self, k: (u64, usize), id: u64, params: Params) {
        self.change_list(k, |r, _, end| {
            if row_of(r, end, id).is_some() {
                let params = tidied(r.graph(), BoxId(id), params);
                r.edit(|g| g.set(BoxId(id), params));
                leave_by_choice(r, end, BoxId(id));
            }
        });
    }

    /// Changes one of a row's settings.
    pub(crate) fn set_param(&mut self, k: (u64, usize), id: u64, setting: usize, value: Value) {
        let Some(mut params) = self.row(k, id).map(|l| l.params) else { return };
        if setting < params.len() {
            params[setting] = value;
            self.set_params(k, id, params);
        }
    }

    /// A filter's box anywhere in the file's graph, as a row.
    pub(crate) fn box_row(&self, file: u64, id: u64) -> Option<Row> {
        row_at(self.recipes.get(&file)?.graph(), BoxId(id))
    }

    /// The boxes of the list on screen, for choosing at a fork which way the list goes.
    fn line_boxes(&self, file: u64) -> Vec<BoxId> {
        let Some(src) = self.source.as_ref().filter(|s| s.id.0 == file) else { return Vec::new() };
        self.end((file, src.id.1)).map_or_else(Vec::new, |(r, end)| r.graph().route(end).rows.iter().map(|row| row.node).collect())
    }

    /// Changes the settings of a box anywhere in the file's graph, on the list on screen or not.
    /// A changed Output moves the wire the box leaves by.
    pub(crate) fn set_box(&mut self, file: u64, id: u64, params: Params) {
        let prefer = self.line_boxes(file);
        let Some(r) = self.recipes.get_mut(&file) else { return };
        let id = BoxId(id);
        if r.graph().node(id).is_none() {
            return;
        }
        let params = tidied(r.graph(), id, params);
        r.edit(|g| g.set(id, params));
        if let Some(end) = r.graph().end_through(id, &prefer) {
            leave_by_choice(r, &end, id);
        }
    }

    /// Gives a box anywhere in the file's graph another definition (a filter another model), as one
    /// change: it keeps its place and wires, and its settings are fitted ([`Recipe::set_def`]); `set`
    /// (setting, value) are then put on it. The box leaves by the output its settings choose.
    pub(crate) fn set_box_def(&mut self, file: u64, id: u64, def: Arc<dyn BoxDef>, set: &[(usize, Value)]) {
        let prefer = self.line_boxes(file);
        let Some(r) = self.recipes.get_mut(&file) else { return };
        let id = BoxId(id);
        if !r.graph().node(id).is_some_and(|n| matches!(n.what, What::Box(_))) {
            return;
        }
        r.edit(|g| {
            g.set_def(id, def);
            let mut v = g.node(id).map(|n| n.v.clone()).unwrap_or_default();
            for (i, x) in set {
                if let Some(p) = v.get_mut(*i) {
                    *p = x.clone();
                }
            }
            g.set(id, v);
        });
        if let Some(end) = r.graph().end_through(id, &prefer) {
            leave_by_choice(r, &end, id);
        }
        self.dirty = true;
    }

    /// Gives a box anywhere in the file's graph a label (`Node::label`).
    pub(crate) fn set_box_label(&mut self, file: u64, id: u64, label: String) {
        let Some(r) = self.recipes.get_mut(&file) else { return };
        if r.graph().node(BoxId(id)).is_some_and(|n| n.label != label) {
            r.edit(|g| g.set_label(BoxId(id), label));
        }
    }

    /// Switches a box anywhere in the file's graph on or off.
    pub(crate) fn switch_box(&mut self, file: u64, id: u64, on: bool) {
        let Some(r) = self.recipes.get_mut(&file) else { return };
        if r.graph().node(BoxId(id)).is_some() {
            r.edit(|g| g.set_on(BoxId(id), on));
        }
    }

    /// Removes a box anywhere in the file's graph, as a row's × does for the list on screen: a
    /// "With", "Apply to" or "Patches from" that read it goes with it, and each channel's end
    /// settles where its branch now ends. Nothing is done for the file's box.
    pub(crate) fn remove_box(&mut self, file: u64, id: u64) {
        let Some(r) = self.recipes.get_mut(&file) else { return };
        let g = r.graph();
        if !g.node(BoxId(id)).is_some_and(|n| matches!(n.what, What::Box(_) | What::File(FileSpec::Fixed(_)))) {
            return;
        }
        let reading: Vec<_> = g.wires().iter().filter(|w| w.from.node == BoxId(id) && g.second_in(w.to.node) == Some(w.to)).map(|w| w.to).collect();
        r.edit(|g| reading.into_iter().for_each(|to| g.disconnect(to, 0)));
        r.remove(BoxId(id));
        r.settle_ends();
    }

    /// Puts a box of the file's graph at `pos` on the canvas. Not a change to the filters.
    pub(crate) fn move_box(&mut self, file: u64, id: u64, pos: [f32; 2]) {
        if let Some(r) = self.recipes.get_mut(&file) {
            r.arrange(|g| g.set_pos(BoxId(id), pos));
        }
    }

    /// Puts boxes of the file's graph at their places together, as a drag of several does. Not a
    /// change to the filters.
    pub(crate) fn move_boxes(&mut self, file: u64, to: &[(u64, [f32; 2])]) {
        if let Some(r) = self.recipes.get_mut(&file) {
            r.arrange(|g| to.iter().for_each(|(id, pos)| g.set_pos(BoxId(*id), *pos)));
        }
    }

    /// Copies boxes of the file's graph, with the wires between them, for pasting in this file or
    /// another. Nothing is copied from none.
    pub(crate) fn copy_boxes(&mut self, file: u64, ids: &[BoxId]) {
        let Some(clip) = self.recipes.get(&file).map(|r| r.graph().copy_of(ids)).filter(|c| !c.is_empty()) else { return };
        self.clip = Some(clip);
    }

    /// Pastes boxes copied ([`Recipe::paste`]) in the file's graph, where each channel's end
    /// settles as it does for any wire made on the canvas. Gives the new boxes.
    pub(crate) fn paste_boxes(&mut self, file: u64, clip: &fsb_engine::graph::Clip, at: [f32; 2]) -> Vec<BoxId> {
        let keys = self.keys.get(&file).cloned().unwrap_or_default();
        let Some(r) = self.recipes.get_mut(&file) else { return Vec::new() };
        let made = r.paste(clip, at, &keys);
        if !made.is_empty() {
            r.settle_ends();
            r.keep_arranged();
            self.dirty = true;
        }
        made
    }

    /// Sets how much of a box is drawn on the canvas (`Node::size`). Not a change to the filters.
    pub(crate) fn set_box_size(&mut self, file: u64, id: u64, size: u8) {
        if let Some(r) = self.recipes.get_mut(&file) {
            r.arrange(|g| g.set_size(BoxId(id), size));
        }
    }

    /// The boxes under a box in its column move down by `by` (up if negative), as one opened out
    /// grows. Not a change to the filters, and not a move by hand.
    pub(crate) fn shift_below(&mut self, file: u64, id: u64, by: f32) {
        let Some(r) = self.recipes.get_mut(&file) else { return };
        let Some(top) = r.graph().node(BoxId(id)).map(|n| n.pos) else { return };
        let below: Vec<BoxId> = r.graph().nodes().iter().filter(|n| n.id != BoxId(id) && n.pos[1] > top[1] && (n.pos[0] - top[0]).abs() < super::canvas::BOX_W).map(|n| n.id).collect();
        r.arrange(|g| {
            for b in below {
                if let Some(p) = g.node(b).map(|n| n.pos) {
                    g.set_pos(b, [p[0], p[1] + by]);
                }
            }
        });
        self.shifted = true;
    }

    /// Lays the file's boxes out on the canvas ([`Recipe::tidy`]); `size` gives a box's width and
    /// height.
    pub(crate) fn tidy_boxes(&mut self, file: u64, size: &dyn Fn(&Node) -> [f32; 2]) {
        if let Some(r) = self.recipes.get_mut(&file) {
            // The window lays boxes out by itself only while none has been placed by hand.
            self.tidied |= r.arranged();
            r.tidy(size);
        }
    }

    /// The boxes were tidied since this was last asked, after one was placed by hand.
    pub(crate) fn take_tidied(&mut self) -> bool {
        std::mem::take(&mut self.tidied)
    }

    /// Where every box of the file sits on the canvas, by number: what undo keeps, since a move
    /// is a step.
    pub(crate) fn places(&self, file: u64) -> Vec<(u64, [f32; 2])> {
        self.recipes.get(&file).map_or_else(Vec::new, |r| r.graph().nodes().iter().map(|n| (n.id.0, n.pos)).collect())
    }

    /// Whether a box has been placed by hand in the file's graph. Until then the window lays the
    /// boxes out itself.
    pub(crate) fn arranged(&self, file: u64) -> bool {
        self.recipes.get(&file).is_some_and(|r| r.arranged())
    }

    /// Puts boxes back where they were ([`LayerPanel::places`]); a box no longer there is left out.
    #[cfg(test)]
    pub(crate) fn set_places(&mut self, file: u64, places: &[(u64, [f32; 2])]) {
        if let Some(r) = self.recipes.get_mut(&file) {
            r.arrange(|g| places.iter().for_each(|(id, pos)| g.set_pos(BoxId(*id), *pos)));
        }
    }

    /// The canvas is on screen, in the Filters section or in its own window.
    pub(crate) fn graph_on_screen(&self) -> bool {
        self.window_open && self.source.is_some() || self.graph_in_panel()
    }

    /// The Graph face is the one drawn in the Filters section for the image on screen.
    pub(crate) fn graph_in_panel(&self) -> bool {
        self.source.as_ref().is_some_and(|s| self.graph_shown(s.id.0))
    }

    /// Ctrl+E: the switch at the top of the Filters section goes to the other side.
    pub(crate) fn toggle_graph_face(&mut self) {
        self.graph_face = !self.graph_face;
    }

    /// The Graph face is the one drawn in the Filters section for a file: the switch says Graph,
    /// or its filters are a graph. With the canvas in a window of its own the section holds the
    /// list.
    pub(crate) fn graph_shown(&self, file: u64) -> bool {
        !self.window_open && (self.graph_face || self.is_graph(file))
    }

    /// The keys of the files whose filters are a graph this session, for the mark on their tiles.
    /// Made again only when a recipe has changed.
    pub(crate) fn graph_files(&self) -> HashSet<u64> {
        let mut stamps: Vec<(u64, u64)> = self.recipes.iter().map(|(file, r)| (*file, r.stamp())).collect();
        stamps.sort_unstable();
        let mut cache = self.graph_marks.borrow_mut();
        if cache.0 != stamps {
            cache.1 = self.recipes.iter().filter(|(_, r)| r.is_graph()).map(|(file, _)| *file).collect();
            cache.0 = stamps;
        }
        cache.1.clone()
    }

    /// The picture goes to what `out` leads to: the end of the branch it is on, followed as the
    /// list on screen goes at a fork. That is the channel's own end, or what the recipe shows
    /// instead. The box is selected if it is on the list now on screen (its start is the Original
    /// row). With None the picture goes back to the channel's own end. For the image on screen.
    pub(crate) fn look_at(&mut self, file: u64, out: Option<OutRef>) {
        let Some(src) = self.source.as_ref().filter(|s| s.id.0 == file) else { return };
        let k = (file, src.id.1);
        let (Some(channel), Some(r)) = (self.channel_out(k), self.recipes.get(&file)) else { return };
        let own = r.end_of(&channel).cloned();
        let prefer = self.line_boxes(file);
        let shown = out.as_ref().map(|o| r.graph().end_from(o, &prefer)).filter(|end| Some(end) != own.as_ref());
        let Some(r) = self.recipes.get_mut(&file) else { return };
        if r.shown() != shown.as_ref() {
            r.show(shown);
        }
        self.looked.insert(file, k.1);
        let Some(out) = out else { return };
        let Some((r, end)) = self.end(k) else { return };
        let route = r.graph().route(end);
        let compares = r.graph().node(out.node).is_some_and(|n| matches!(&n.what, What::Box(d) if d.compares().is_some()));
        if route.rows.iter().any(|row| row.node == out.node) {
            self.set_selection(vec![out.node.0]);
        } else if route.start.as_ref() == Some(&out) {
            self.set_selection(vec![super::ORIGINAL]);
            // A box that compares opens on the two side by side.
            if compares {
                self.opens = Some(ViewMode::SplitImage);
            }
        }
    }

    /// A channel was picked: the picture is that channel's own end, and nothing is selected.
    pub(crate) fn picked_channel(&mut self, file: u64) {
        if let Some(r) = self.recipes.get_mut(&file).filter(|r| r.shown().is_some()) {
            r.show(None);
        }
        self.looked.remove(&file);
        self.deselect();
    }

    /// An image has come on screen: what the file's recipe shows goes if it was looked at on
    /// another channel.
    pub(crate) fn arrived_at(&mut self, k: (u64, usize)) {
        if self.looked.get(&k.0).is_some_and(|c| *c != k.1) {
            self.looked.remove(&k.0);
            if let Some(r) = self.recipes.get_mut(&k.0).filter(|r| r.shown().is_some()) {
                r.show(None);
            }
        }
    }

    /// The channel the picker lights for an image: the one the list on screen starts at, if it
    /// starts at one of the file's own channels (the image's own when it has no list); none when
    /// it starts at a box.
    pub(crate) fn lit_channel(&self, k: (u64, usize)) -> Option<usize> {
        let Some((r, end)) = self.end(k) else { return Some(k.1) };
        let start = r.graph().route(end).start?;
        let own = file_box(r)?;
        if start.node != own || self.is_extra(k.0, &start) {
            return None;
        }
        Some(self.channel_keys(k.0).iter().position(|key| *key == start.output).unwrap_or(k.1))
    }

    /// An output of the file's box that is its 4D scan or one of its spectrum images, not one of
    /// the channels the window lists.
    pub(super) fn is_extra(&self, file: u64, o: &OutRef) -> bool {
        self.recipes.get(&file).and_then(file_box) == Some(o.node) && self.seconds.extras(file).iter().any(|e| e.0.key == o.output)
    }

    /// What the file gives besides its images, each with its name: the 4D scan and the spectrum
    /// images, listed after the channels.
    pub(crate) fn extra_outputs(&self, file: u64) -> Vec<(String, String)> {
        self.seconds.extras(file).iter().map(|e| (e.0.key.clone(), e.0.name.clone())).collect()
    }

    /// The scan or spectrum image the list on screen starts at, by its key in the file.
    pub(crate) fn lit_output(&self, k: (u64, usize)) -> Option<String> {
        let (r, end) = self.end(k)?;
        let start = r.graph().route(end).start?;
        self.is_extra(k.0, &start).then_some(start.output)
    }

    /// The name of the scan or spectrum image the list on screen starts at: what its bottom row
    /// is called.
    pub(crate) fn start_output_name(&self, k: (u64, usize)) -> Option<String> {
        let key = self.lit_output(k)?;
        self.extra_outputs(k.0).into_iter().find(|e| e.0 == key).map(|e| e.1)
    }

    /// The view the picture area is in, from what the picture shows.
    pub(crate) fn viewer(&self) -> Viewer {
        self.source.as_ref().and_then(|s| self.asking(s)).map_or(Viewer::Image, |a| a.viewer())
    }

    /// The files given a first row since this was last called.
    pub(crate) fn take_first_rows(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.first_rows)
    }

    /// A scan or spectrum image of the file was picked in the channel list: the picture goes to
    /// its line. A scan or spectrum image that nothing reads is given its first row, a virtual
    /// detector or an energy window, which is selected and shown. That is the program's own
    /// change, not a step of Undo (`take_first_rows`). Gives whether the picture went.
    pub(crate) fn pick_output(&mut self, k: (u64, usize), key: &str, names: &[String]) -> bool {
        let Some((def, shape)) = self.seconds.extras(k.0).iter().find(|e| e.0.key == key).map(|e| (e.0.clone(), e.1.clone())) else { return false };
        self.know_channels(k.0, names);
        if self.open_list(k).is_none() {
            return false;
        }
        let Some(file) = self.recipes.get(&k.0).and_then(|r| file_box(r).and_then(|b| r.graph().node(b))).map(|n| (n.id, n.pos)) else { return false };
        let out = OutRef::new(file.0, key);
        let Some(r) = self.recipes.get(&k.0) else { return false };
        let read = r.graph().wires().iter().find(|w| w.from == out).and_then(|w| r.graph().node(w.to.node)).and_then(|n| Some(OutRef { node: n.id, output: node_leaves(n)? }));
        let reader = match read {
            Some(reader) => reader,
            None => {
                let Some(row) = self.boxes.defs.iter().find(|d| d.first_row_of() == Some(def.kind)).cloned() else { return false };
                let mut feeds = vec![Vec::new(); row.inputs().len()];
                if let Some(at) = takes_in(&row).and_then(|i| row.inputs().iter().position(|x| x.key == i.key)) {
                    feeds[at] = vec![Feed { shape, v: Vec::new() }];
                }
                let mut node = Node::new(What::Box(row.clone()), row.params(&feeds).into_iter().map(|d| d.default).collect());
                node.pos = [file.1[0] + NEW_STEP, file.1[1]];
                let reader = OutRef { node: node.id, output: node_leaves(&node).unwrap_or_default() };
                if !self.add_box_at(k, node, Some((out, def.kind))) {
                    return false;
                }
                self.first_rows.push(k.0);
                reader
            }
        };
        // The picture goes to the end of the line from it.
        let prefer = self.line_boxes(k.0);
        let Some(r) = self.recipes.get_mut(&k.0) else { return false };
        let end = r.graph().end_from(&reader, &prefer);
        if r.shown() != Some(&end) {
            r.show(Some(end));
        }
        self.looked.insert(k.0, k.1);
        self.set_selection(vec![reader.node.0]);
        self.dirty = true;
        true
    }

    /// The file's picture is of a line from its scan or a spectrum image: set by picking one in
    /// the channel list, with or without its image on screen.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn on_data(&self, file: u64) -> bool {
        let Some(r) = self.recipes.get(&file) else { return false };
        let Some(shown) = r.shown() else { return false };
        r.graph().route(shown).start.is_some_and(|s| self.is_extra(file, &s))
    }

    /// Puts back a file's whole recipe, as undo had it. What the picture shows stays unless its
    /// box is gone: it goes to what that box read, and so does the selection.
    pub(crate) fn set_recipe(&mut self, file: u64, mut recipe: Recipe) {
        let Some(now) = self.recipes.get(&file) else { return };
        recipe.show(survivor(now, &recipe, now.shown().cloned()));
        let selected = self.selected.filter(|id| *id != super::ORIGINAL).filter(|id| recipe.graph().node(BoxId(*id)).is_none());
        let then = selected.and_then(|id| {
            let node = now.graph().node(BoxId(id))?;
            let What::Box(def) = &node.what else { return None };
            let first = def.outputs(&node.v, &[]).first()?.key.clone();
            survivor(now, &recipe, Some(OutRef { node: BoxId(id), output: first }))
        });
        let gone = self.selection().iter().any(|id| *id != super::ORIGINAL && recipe.graph().node(BoxId(*id)).is_none());
        self.recipes.insert(file, recipe);
        if gone {
            match then {
                Some(o) if self.recipes[&file].graph().node(o.node).is_some_and(|n| matches!(n.what, What::Box(_))) => self.set_selection(vec![o.node.0]),
                Some(_) => self.set_selection(vec![super::ORIGINAL]),
                None => self.deselect(),
            }
        }
        self.dirty = true;
    }

    /// Removes every row of a channel's list. Only the scripted checks do, so far.
    #[cfg_attr(not(any(test, feature = "dev")), allow(dead_code))]
    pub(crate) fn clear_rows(&mut self, k: (u64, usize)) {
        self.change_list(k, |r, channel, _| {
            let Some(end) = r.end_of(channel) else { return };
            for row in r.graph().route(end).rows {
                r.remove(row.node);
            }
            r.set_end(channel.clone(), channel.clone());
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsb_engine::graph::{FilterBox, InRef};
    use fsb_engine::lattice::LatticeKind;
    use fsb_engine::filters::{ImageInfo, bragg};

    fn panel() -> LayerPanel {
        LayerPanel::new(&eframe::egui::Context::default(), &crate::Args::default())
    }

    /// Puts `layers` in the place of a channel's whole list, keeping how open each box was.
    fn replace_list(p: &mut LayerPanel, k: (u64, usize), layers: Vec<Layer>) {
        p.change_list(k, |r, channel, _| {
            let Some(end) = r.end_of(channel) else { return };
            let sizes: Vec<(BoxId, u8)> = r.graph().route(end).rows.iter().filter_map(|row| Some((row.node, r.graph().node(row.node)?.size))).collect();
            for row in r.graph().route(end).rows {
                r.remove(row.node);
            }
            let end = r.edit(|g| g.add_chain(channel.clone(), &layers));
            r.arrange(|g| sizes.iter().for_each(|(id, size)| g.set_size(*id, *size)));
            r.set_end(channel.clone(), end);
        });
    }

    fn layer(p: &LayerPanel, id: &str) -> Layer {
        let info = ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() };
        Layer::new(p.reg.get(id).unwrap(), &info)
    }

    /// A layer with the setting labelled `label` set.
    fn layer_with(p: &LayerPanel, id: &str, label: &str, value: Value) -> Layer {
        let mut l = layer(p, id);
        let at = setting(&l, label);
        l.params[at] = value;
        l
    }

    fn setting(l: &Layer, label: &str) -> usize {
        l.filter.params(&ImageInfo::default()).iter().position(|d| d.label == label).unwrap()
    }

    /// Everything a list says: each row's number, filter, settings, and whether it is on.
    fn said(layers: &[Layer]) -> Vec<(u64, &'static str, String, bool)> {
        layers.iter().map(|l| (l.id, l.filter.id(), format!("{:?}", l.params), l.on)).collect()
    }

    /// The channel's list is `want`, and its boxes are wired as that list's would be.
    fn check(p: &LayerPanel, k: (u64, usize), want: &[Layer], after: &str) {
        assert_eq!(said(&p.as_layers(k)), said(want), "{after}");
        let r = &p.recipes[&k.0];
        let channel = p.channel_out(k).unwrap();
        let (mut g, file) = Graph::of_file(FileSpec::Follow);
        let end = g.add_chain(OutRef::new(file, &channel.output), want);
        assert_eq!(r.graph().fingerprint_of(r.end_of(&channel).unwrap()), g.fingerprint_of(&end), "{after}: the wires");
    }

    /// What a row's second input is wired to: the box's number, or 0 for the file's.
    fn second_from(p: &LayerPanel, k: (u64, usize), id: u64) -> Option<u64> {
        let r = &p.recipes[&k.0];
        let file = file_box(r).unwrap();
        r.graph().wires_into(InRef { node: BoxId(id), input: FilterBox::SECOND }).first().map(|w| if w.from.node == file { 0 } else { w.from.node.0 })
    }

    /// Gaussian, Median, a Blend with Gaussian's result, Flatten switched off, a Mask applied to
    /// the original, a Patch-PCA with its patches from Median's result, a Blend with its own input.
    fn seven(p: &LayerPanel) -> Vec<Layer> {
        let mut flatten = layer(p, "flatten");
        flatten.on = false;
        let mut mask = layer_with(p, "mask", "Apply to", Value::Choice(0));
        let strength = setting(&mask, "Strength");
        mask.params[strength] = Value::Num(0.25);
        let mut gaussian = layer(p, "gaussian");
        gaussian.params[0] = Value::Num(3.0);
        vec![
            gaussian,
            layer(p, "median"),
            layer_with(p, "blend", "With", Value::Choice(1)),
            flatten,
            mask,
            layer_with(p, "patch_pca", "Patches from", Value::Choice(2)),
            layer_with(p, "blend", "With", Value::Choice(9)),
        ]
    }

    #[test]
    fn a_list_read_back_from_the_graph_is_the_list_put_in() {
        let mut p = panel();
        let k = (1, 0);
        assert!(!p.has_list(k) && p.rows(k).is_empty());
        let layers = seven(&p);
        replace_list(&mut p, k, layers.clone());
        check(&p, k, &layers, "put in whole");
        // Each "With" is a wire: to Gaussian's box, to the file's, to Median's, and none.
        let from: Vec<Option<u64>> = [2, 4, 5, 6].iter().map(|i| second_from(&p, k, layers[*i].id)).collect();
        assert_eq!(from, [Some(layers[0].id), Some(0), Some(layers[1].id), None]);
        // Put in a row at a time, it is the same list.
        let mut q = panel();
        for l in &layers {
            assert_eq!(q.add_row(k, l.clone()), l.id);
        }
        check(&q, k, &layers, "put in row by row");
        // The rows are the boxes, in order, each with where its wire comes from.
        let rows = p.rows(k);
        assert_eq!(rows.iter().map(|r| r.id).collect::<Vec<_>>(), layers.iter().map(|l| l.id).collect::<Vec<_>>());
        assert_eq!(rows[2].with, Some(OutRef::new(BoxId(layers[0].id), FilterBox::RESULT)));
        assert_eq!(rows[6].with, None);
    }

    /// What every output of the file's graph will be: each an image of 64 by 48.
    fn shapes_of(p: &LayerPanel, k: (u64, usize)) -> Vec<(OutRef, fsb_engine::graph::OutputDef, fsb_engine::graph::Shape)> {
        use fsb_engine::graph::{OutputDef, Shape, Values};
        let info = ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() };
        let image = || Shape::Image { info: info.clone(), frames: 1, values: Values::counts() };
        let channel = p.channel_out(k).unwrap();
        let mut shapes = vec![(channel.clone(), OutputDef { key: channel.output.clone(), name: "Channel".into(), kind: DataKind::Image }, image())];
        for n in p.recipes[&k.0].graph().nodes() {
            if let What::Box(def) = &n.what {
                for o in def.outputs(&n.v, &vec![Vec::new(); def.inputs().len()]) {
                    shapes.push((OutRef { node: n.id, output: o.key.clone() }, o, image()));
                }
            }
        }
        shapes
    }

    #[test]
    fn a_box_added_goes_at_the_end_of_the_selected_boxs_line_and_one_that_joins_is_wired_from_it() {
        use fsb_engine::graph::{Added, Boxes};
        let mut p = panel();
        let k = (1, 0);
        let (gaussian, median) = (layer(&p, "gaussian"), layer(&p, "median"));
        let (gaussian_id, median_id) = (gaussian.id, median.id);
        p.add_row(k, gaussian);
        p.add_row(k, median);
        // A lower row selected: the new box still goes at the end of the line, and is selected.
        p.set_selection(vec![gaussian_id]);
        let sobel = Arc::new(FilterBox(p.reg.get("sobel").unwrap()));
        let shapes = shapes_of(&p, k);
        let (sobel_id, added) = p.add_box_on_line(k, sobel, &shapes).unwrap();
        assert_eq!(added, Added::After);
        assert_eq!(p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>(), [gaussian_id, median_id, sobel_id.0]);
        assert_eq!(p.selection(), [sobel_id.0]);
        assert!(!p.is_graph(k.0));
        // Its settings are the defaults for the image it reads.
        let want: Params = p.reg.get("sobel").unwrap().params(&ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() }).into_iter().map(|d| d.default).collect();
        assert_eq!(format!("{:?}", p.rows(k)[2].params), format!("{want:?}"));
        // A box with no main input is wired from the end of the line by its first input, and the file is a graph.
        let mix = Boxes::builtin().get("mix").unwrap();
        let shapes = shapes_of(&p, k);
        let (mix_id, added) = p.add_box_on_line(k, mix, &shapes).unwrap();
        assert_eq!(added, Added::Reader);
        let g = p.recipes[&k.0].graph();
        let fed: Vec<OutRef> = g.wires_into(InRef { node: mix_id, input: "in" }).iter().map(|w| w.from.clone()).collect();
        assert_eq!(fed, [OutRef::new(sobel_id, FilterBox::RESULT)]);
        assert!(p.is_graph(k.0));
        assert_eq!(p.selection(), [mix_id.0]);
    }

    #[test]
    fn a_noise2void_box_given_a_model_keeps_its_place_wires_and_settings_and_a_deconvolving_one_has_an_output() {
        use fsb_engine::n2v::filter::{Model, Noise2Void};
        let mut p = panel();
        let k = (1, 0);
        let ls = vec![layer(&p, "gaussian"), layer(&p, "noise2void"), layer(&p, "median")];
        replace_list(&mut p, k, ls);
        let id = p.as_layers(k)[1].id;
        p.move_box(1, id, [30.0, 40.0]);
        let flips = Value::Choice(1);
        p.set_param(k, id, 0, flips.clone());
        let wires = p.recipe(1).unwrap().graph().wires().len();
        let ids_before: Vec<u64> = p.as_layers(k).iter().map(|l| l.id).collect();
        let model = |deco: bool| Model::new("m".into(), Vec::new(), serde_json::json!({"settings": {"deco": deco}, "steps_done": 3 + deco as u64}));
        let (stamp, boxes) = (p.recipe(1).unwrap().stamp(), p.recipe(1).unwrap().graph().nodes().len());
        p.set_box_def(1, id, Arc::new(FilterBox(Arc::new(Noise2Void::with(model(true))))), &[]);
        let r = p.recipe(1).unwrap();
        assert_ne!(r.stamp(), stamp);
        let n = r.graph().node(BoxId(id)).unwrap();
        assert_eq!((n.pos, r.graph().wires().len(), r.graph().nodes().len()), ([30.0, 40.0], wires, boxes));
        assert_eq!(n.v, vec![flips.clone(), Value::Choice(0)]);
        assert_eq!(p.as_layers(k).iter().map(|l| l.id).collect::<Vec<_>>(), ids_before);
        assert_eq!(p.as_layers(k)[1].filter.model().unwrap().steps_done(), 4);
        // A plain model drops Output; the view's flips and output can go with a model.
        p.set_box_def(1, id, Arc::new(FilterBox(Arc::new(Noise2Void::with(model(false))))), &[(0, Value::Choice(0)), (1, Value::Choice(1))]);
        assert_eq!(p.recipe(1).unwrap().graph().node(BoxId(id)).unwrap().v, vec![Value::Choice(0)]);
        p.set_box_def(1, id, Arc::new(FilterBox(Arc::new(Noise2Void::with(model(true))))), &[(1, Value::Choice(1))]);
        assert_eq!(p.recipe(1).unwrap().graph().node(BoxId(id)).unwrap().v, vec![Value::Choice(0), Value::Choice(1)]);
        // A box that is not there, or a file that is not: nothing happens.
        let stamp = p.recipe(1).unwrap().stamp();
        p.set_box_def(1, 999, Arc::new(FilterBox(Arc::new(Noise2Void::default()))), &[]);
        p.set_box_def(2, id, Arc::new(FilterBox(Arc::new(Noise2Void::default()))), &[]);
        assert_eq!(p.recipe(1).unwrap().stamp(), stamp);
    }

    #[test]
    fn a_line_put_back_keeps_its_boxes_numbers_and_every_boxs_place() {
        let mut p = panel();
        let (a, b) = ((1, 0), (1, 1));
        let first = vec![layer(&p, "gaussian"), layer(&p, "median")];
        replace_list(&mut p, a, first.clone());
        let ls = vec![layer(&p, "gaussian")];
        replace_list(&mut p, b, ls);
        for (i, id) in p.places(1).iter().map(|(id, _)| *id).collect::<Vec<_>>().into_iter().enumerate() {
            p.move_box(1, id, [10.0 * i as f32, 7.0]);
        }
        let mut placed = p.places(1);
        placed.sort_by_key(|(id, _)| *id);
        // The line is set again: its boxes keep their numbers, and every place comes back.
        replace_list(&mut p, a, first.clone());
        assert_eq!(p.as_layers(a).iter().map(|l| l.id).collect::<Vec<_>>(), first.iter().map(|l| l.id).collect::<Vec<_>>());
        p.set_places(1, &placed);
        let mut back = p.places(1);
        back.sort_by_key(|(id, _)| *id);
        assert_eq!(back, placed);
    }

    #[test]
    fn a_with_stays_on_its_box_when_rows_move_switch_off_or_go() {
        let mut p = panel();
        let k = (7, 0);
        let layers = seven(&p);
        replace_list(&mut p, k, layers.clone());
        let ids: Vec<u64> = layers.iter().map(|l| l.id).collect();
        let (gaussian, median, blend, pca) = (ids[0], ids[1], ids[2], ids[5]);
        // A lower row switched off, a row put in below, rows moved: each wire stays where it was.
        p.switch_row(k, gaussian, false);
        let sobel = layer(&p, "sobel");
        p.insert_row(k, sobel.clone(), 1);
        p.move_row(k, median, 0);
        assert_eq!((second_from(&p, k, blend), second_from(&p, k, pca)), (Some(gaussian), Some(median)));
        // Moved below the row it reads, a "With" would read from above: its wire goes.
        p.move_row(k, blend, 0);
        assert_eq!(second_from(&p, k, blend), None);
        // A row removed takes the wires from it with it; the others stay.
        p.remove_row(k, median);
        assert_eq!(second_from(&p, k, pca), None);
        assert!(p.rows(k).iter().all(|r| r.id != median));
        // Chosen in the list: a wire from that row, or none for the row's own input.
        let choices = p.with_choices(k, pca);
        let after_sobel = choices.iter().find(|c| c.1.node == BoxId(sobel.id)).unwrap().1.clone();
        p.set_with(k, pca, Some(after_sobel));
        assert_eq!(second_from(&p, k, pca), Some(sobel.id));
        p.set_with(k, pca, None);
        assert_eq!(second_from(&p, k, pca), None);
    }

    #[test]
    fn a_strain_row_leaves_by_the_map_chosen_and_an_old_row_by_the_default() {
        let mut p = panel();
        let k = (3, 0);
        let ls = vec![layer(&p, "gpa"), layer(&p, "median")];
        replace_list(&mut p, k, ls);
        let strain_id = p.rows(k)[0].id;
        let next = BoxId(p.rows(k)[1].id);
        let wired = |p: &LayerPanel| {
            let g = p.recipes[&k.0].graph();
            g.wires_into(g.main_in(next).unwrap())[0].from.clone()
        };
        assert_eq!(wired(&p), OutRef::new(BoxId(strain_id), "exx"));
        for (choice, key) in [(4, "exy"), (5, "rotation"), (4, "exy")] {
            p.set_param(k, strain_id, 0, Value::Choice(choice));
            assert_eq!(wired(&p), OutRef::new(BoxId(strain_id), key));
        }
        // A wire from `result`, as a Strain row had before it had eight outputs, is read as leaving by the map chosen.
        let old = OutRef::new(BoxId(strain_id), FilterBox::RESULT);
        p.recipes.get_mut(&k.0).unwrap().edit(|g| {
            drop(g.connect(old.clone(), DataKind::Image, g.main_in(next).unwrap()));
        });
        assert_eq!(wired(&p), old);
        let end = p.recipes[&k.0].ends()[0].out.clone();
        let leaves: Vec<String> = p.recipes[&k.0].graph().route(&end).rows.iter().map(|r| r.leaves_by.clone()).collect();
        assert_eq!(leaves[0], "exy");
        // The next change of settings puts the wire right.
        p.set_param(k, strain_id, 0, Value::Choice(3));
        assert_eq!(wired(&p), OutRef::new(BoxId(strain_id), "eyy"));
    }

    #[test]
    fn a_row_with_a_choice_of_outputs_leaves_by_the_one_chosen() {
        let mut p = panel();
        let k = (3, 0);
        let ls = vec![layer(&p, "gaussian"), layer(&p, "median")];
        replace_list(&mut p, k, ls);
        let mut lattice = layer(&p, "bragg");
        lattice.params[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true)]);
        let bragg_id = lattice.id;
        p.insert_row(k, lattice, 1);
        let next = BoxId(p.rows(k)[2].id);
        for (output, key) in [(bragg::OUTPUT_REST, "rest"), (0, FilterBox::RESULT)] {
            p.set_param(k, bragg_id, bragg::OUTPUT, Value::Choice(output));
            let g = p.recipes[&k.0].graph();
            assert_eq!(g.wires_into(g.main_in(next).unwrap())[0].from, OutRef::new(BoxId(bragg_id), key));
        }
        p.move_row(k, bragg_id, 99);
        p.set_param(k, bragg_id, bragg::OUTPUT, Value::Choice(bragg::OUTPUT_REST));
        assert_eq!(p.recipes[&k.0].ends()[0].out, OutRef::new(BoxId(bragg_id), "rest"));
        // Cleared, the channel still has a list, an empty one; nothing but the file's box is left.
        p.clear_rows(k);
        assert!(p.has_list(k) && p.rows(k).is_empty());
        assert_eq!((p.recipes[&k.0].graph().nodes().len(), p.recipes[&k.0].graph().wires().len()), (1, 0));
    }

    #[test]
    fn two_channels_of_a_file_keep_separate_lists_in_one_recipe() {
        let mut p = panel();
        p.know_channels(1, &["HAADF".to_string(), "BF".to_string(), "BF".to_string()]);
        let (a, b) = (seven(&p), vec![layer(&p, "sobel"), layer_with(&p, "blend", "With", Value::Choice(0))]);
        replace_list(&mut p, (1, 0), a.clone());
        for l in &b {
            p.add_row((1, 2), l.clone());
        }
        p.add_row((2, 0), layer(&p, "median"));
        check(&p, (1, 0), &a, "the first channel");
        check(&p, (1, 2), &b, "the third channel");
        assert!(!p.has_list((1, 1)), "a channel with no filters has no list");
        // One recipe for the file, with one file box; a channel's key is its name.
        assert_eq!(p.recipes.len(), 2);
        let r = &p.recipes[&1];
        assert_eq!(r.graph().nodes().iter().filter(|n| matches!(n.what, What::File(FileSpec::Follow))).count(), 1);
        assert_eq!(r.graph().nodes().len(), 1 + a.len() + b.len());
        let keys: Vec<&str> = r.ends().iter().map(|e| e.channel.output.as_str()).collect();
        assert_eq!(keys, ["HAADF", "BF 2"]);
        // A change to one channel's list leaves the other's as it was.
        p.remove_row((1, 2), b[0].id);
        p.switch_row((1, 0), a[6].id, false);
        let mut a2 = a.clone();
        a2[6].on = false;
        check(&p, (1, 0), &a2, "the first channel, changed");
        assert_eq!(said(&p.as_layers((1, 2))), said(&b[1..]), "the third channel, a row gone");
        // Its Blend still reads the original, by a wire, now that the original is its input too.
        assert_eq!(second_from(&p, (1, 2), b[1].id), Some(0));
        // A row is removed only from the list it is in.
        p.remove_row((1, 2), a[0].id);
        check(&p, (1, 0), &a2, "the first channel, after a row of it was asked of the third");
        // The keys given stay when the file is seen again with other names.
        p.know_channels(1, &["DF4".to_string()]);
        check(&p, (1, 0), &a2, "the first channel, the file seen again");
        // A file never seen has its channels keyed by their place.
        assert_eq!(p.recipes[&2].ends()[0].channel.output, "Channel 1");
    }

    /// Two channels of file 1 joined by a Maths box, then Gaussian, Bin and Median after it, with
    /// the image on screen the file's first channel.
    struct Joined {
        p: LayerPanel,
        maths: OutRef,
        gaussian: u64,
        bin: u64,
        median: u64,
    }

    impl Joined {
        fn new() -> Joined {
            use crate::filters::asking::Source;
            use fsb_engine::graph::Maths;
            use fsb_engine::filters::Plane;
            let mut p = panel();
            let names = ["HAADF".to_string(), "BF".to_string()];
            p.know_channels(1, &names);
            p.begin_list((1, 0));
            p.begin_list((1, 1));
            let info = ImageInfo { w: 8, h: 6, scale: Some(0.1), unit: "nm".into(), channels: names.to_vec(), ..Default::default() };
            let data: Vec<f32> = (0..48).map(|v| v as f32).collect();
            p.source = Some(Arc::new(Source { id: (1, 0, 0), version: 0, info, plane: Plane::new(8, 6, data), path: Default::default(), frames: 1 }));
            let r = p.recipes.get_mut(&1).unwrap();
            let file = file_box(r).unwrap();
            let maths = Node::new(What::Box(Arc::new(Maths)), vec![Value::Choice(0)]);
            let maths_id = maths.id;
            r.edit(|g| {
                g.add(maths);
                g.connect(OutRef::new(file, "HAADF"), DataKind::Image, InRef { node: maths_id, input: Maths::A }).unwrap();
                g.connect(OutRef::new(file, "BF"), DataKind::Image, InRef { node: maths_id, input: Maths::B }).unwrap();
            });
            let maths = OutRef::new(maths_id, Maths::RESULT);
            let layers = [layer(&p, "gaussian"), layer(&p, "bin"), layer(&p, "median")];
            let ids = [layers[0].id, layers[1].id, layers[2].id];
            let r = p.recipes.get_mut(&1).unwrap();
            r.edit(|g| g.add_chain(maths.clone(), &layers));
            Joined { p, maths, gaussian: ids[0], bin: ids[1], median: ids[2] }
        }

        fn out(&self, id: u64) -> OutRef {
            OutRef::new(BoxId(id), FilterBox::RESULT)
        }
    }

    /// File 1 with these channels, as a window sees it, and the image left of it.
    fn two_channel_file(p: &mut LayerPanel, names: &[&str]) -> ImageInfo {
        let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
        p.know_channels(1, &names);
        ImageInfo { w: 8, h: 6, scale: Some(0.1), unit: "nm".into(), channels: names, ..Default::default() }
    }

    /// What the file's Mix box is wired to, by channel name.
    fn mix_sources(p: &LayerPanel, file: u64) -> Vec<String> {
        let g = p.recipe(file).unwrap().graph();
        let mix = g.nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_none() && d.inputs().iter().any(|i| i.key == fsb_engine::graph::Mix::IN))).unwrap().id;
        g.wires_into(InRef { node: mix, input: fsb_engine::graph::Mix::IN }).iter().map(|w| w.from.output.clone()).collect()
    }

    #[test]
    fn a_carried_mix_follows_the_channel_names_and_a_box_that_cannot_run_is_switched_off_and_listed() {
        use fsb_engine::graph::Mix;
        let mut p = panel();
        let from_info = two_channel_file(&mut p, &["HAADF", "BF"]);
        p.begin_list((1, 0));
        let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(0)]);
        let mix_id = mix.id;
        let channel_mix = layer(&p, "channel_mix");
        let cm = channel_mix.id;
        p.recipes.get_mut(&1).unwrap().edit(|g| {
            let file = g.nodes().iter().find(|n| matches!(n.what, What::File(_))).unwrap().id;
            g.add(mix);
            for key in ["HAADF", "BF"] {
                g.connect(OutRef::new(file, key), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
            }
            g.add_chain(OutRef::new(file, "HAADF"), &[channel_mix]);
        });
        assert_eq!(mix_sources(&p, 1), ["HAADF", "BF"]);
        let to = |key: u64| FileId { key, path: PathBuf::new(), version: 0 };
        // The same channels in the other order: the wires follow the names.
        p.know_channels(2, &["BF".to_string(), "HAADF".to_string()]);
        let info = ImageInfo { channels: vec!["BF".into(), "HAADF".into()], ..from_info.clone() };
        let (print, off, slow) = p.carry_graph(1, &from_info, &to(2), &info, 1, &HashSet::new()).unwrap();
        assert!(off.is_empty() && slow.is_empty());
        assert_eq!(print, p.recipe(2).unwrap().fingerprint());
        assert_eq!(mix_sources(&p, 2), ["HAADF", "BF"], "the same names, not the same places");
        assert!(p.is_graph(2));
        // The file left is as it was.
        assert_eq!(mix_sources(&p, 1), ["HAADF", "BF"]);
        // A file with one channel can't run Channel mix: that box is off and listed.
        p.know_channels(3, &["HAADF".to_string()]);
        let one = ImageInfo { channels: vec!["HAADF".into()], ..from_info.clone() };
        let (_, off, _) = p.carry_graph(1, &from_info, &to(3), &one, 1, &HashSet::new()).unwrap();
        assert_eq!(off.len(), 1);
        let carried = p.recipe(3).unwrap().graph().nodes().iter().find(|n| n.id == off[0]).unwrap();
        assert!(!carried.on);
        assert!(matches!(&carried.what, What::Box(d) if d.as_filter().is_some_and(|f| f.id() == "channel_mix")));
        assert!(p.recipe(1).unwrap().graph().node(BoxId(cm)).unwrap().on, "the file left keeps it on");
        // Carried again to a file that can run it, the box parked comes back on.
        p.know_channels(4, &["HAADF".to_string(), "BF".to_string()]);
        let two = ImageInfo { channels: vec!["HAADF".into(), "BF".into()], ..from_info.clone() };
        let (_, off4, _) = p.carry_graph(3, &one, &to(4), &two, 1, &off.iter().copied().collect()).unwrap();
        assert!(off4.is_empty());
        assert!(p.recipe(4).unwrap().graph().nodes().iter().filter(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_some())).all(|n| n.on));
        // Nothing to carry from a file with no recipe.
        assert!(p.carry_graph(99, &from_info, &to(5), &info, 1, &HashSet::new()).is_none());
    }

    #[test]
    fn each_channel_wired_on_the_canvas_has_a_branch_of_its_own_and_a_mix_joins_them() {
        use fsb_engine::graph::Mix;
        let mut p = panel();
        two_channel_file(&mut p, &["HAADF", "BF"]);
        p.begin_list((1, 0));
        let r = p.recipes.get_mut(&1).unwrap();
        assert!(r.end_of(&OutRef::new(file_box(r).unwrap(), "BF")).is_none(), "the channel on screen has an end, the other has none yet");
        let (gaussian, median) = (layer(&p, "gaussian"), layer(&p, "median"));
        let (gaussian_id, median_id) = (gaussian.id, median.id);
        let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(0)]);
        let mix_id = mix.id;
        let r = p.recipes.get_mut(&1).unwrap();
        let file = file_box(r).unwrap();
        r.edit(|g| {
            g.add_chain(OutRef::new(file, "HAADF"), &[gaussian]);
            g.add_chain(OutRef::new(file, "BF"), &[median]);
            g.add(mix);
            g.connect(OutRef::new(BoxId(gaussian_id), FilterBox::RESULT), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
            g.connect(OutRef::new(BoxId(median_id), FilterBox::RESULT), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
        });
        r.settle_ends();
        // Each channel's list goes through its own box, and the other channel's box is not in it.
        let rows = |ch: &str| r.graph().route(r.end_of(&OutRef::new(file, ch)).expect("an end")).rows.iter().map(|x| x.node.0).collect::<Vec<u64>>();
        assert!(rows("HAADF").contains(&gaussian_id) && !rows("HAADF").contains(&median_id));
        assert!(rows("BF").contains(&median_id) && !rows("BF").contains(&gaussian_id));
        let before: Vec<(OutRef, OutRef)> = r.ends().iter().map(|e| (e.channel.clone(), e.out.clone())).collect();
        r.settle_ends();
        assert_eq!(r.ends().iter().map(|e| (e.channel.clone(), e.out.clone())).collect::<Vec<_>>(), before, "settling again changes nothing");
        // The channel numbers are the picker's: the keys never change.
        assert_eq!(p.channel_keys(1), ["HAADF", "BF"]);
    }

    #[test]
    fn what_is_wired_into_a_box_is_its_own_image_and_not_the_files() {
        use crate::filters::feed::Feed;
        use fsb_engine::task::Stop;
        let mut j = Joined::new();
        // The Median reads the Bin's result, which is smaller than the file's image.
        let Feed::Wired(binned) = j.p.feed_of(1, BoxId(j.median)) else { panic!("not wired to a box") };
        assert!(binned.info.w < 8 && binned.info.h <= 6);
        // The Bin reads the Gaussian's result, at the file's size.
        let Feed::Wired(w) = j.p.feed_of(1, BoxId(j.bin)) else { panic!("not wired to a box") };
        assert_eq!((w.info.w, w.info.h, w.frames), (8, 6, 1));
        assert_ne!(binned.name, w.name);
        // A chain from the file's channel on screen: the box after the first reads the first's result, whose pixels come out.
        let layers = [layer(&j.p, "gaussian"), layer(&j.p, "bin"), layer(&j.p, "median")];
        let ids = [layers[0].id, layers[1].id, layers[2].id];
        let r = j.p.recipes.get_mut(&1).unwrap();
        let file = file_box(r).unwrap();
        r.edit(|g| g.add_chain(OutRef::new(file, "HAADF"), &layers));
        let Feed::Wired(after_gaussian) = j.p.feed_of(1, BoxId(ids[1])) else { panic!("not wired to a box") };
        assert_eq!(after_gaussian.frame(0, &Stop::never()).unwrap().len(), 48);
        let Feed::Wired(after_bin) = j.p.feed_of(1, BoxId(ids[2])) else { panic!("not wired to a box") };
        assert_eq!(after_bin.frame(0, &Stop::never()).unwrap().len(), after_bin.info.w * after_bin.info.h);
        assert!(after_bin.info.w < 8);
        // A box wired to the file's channel on screen takes the file's own image.
        assert!(matches!(j.p.feed_of(1, BoxId(ids[0])), Feed::Own));
        // Another file's box, or one that is not there: nothing.
        assert!(matches!(j.p.feed_of(2, BoxId(ids[0])), Feed::Nothing));
        assert!(matches!(j.p.feed_of(1, BoxId(u64::MAX)), Feed::Nothing));
    }

    #[test]
    fn the_list_on_screen_is_the_line_that_leads_to_the_box_looked_at() {
        let mut j = Joined::new();
        let k = (1, 0);
        // Nothing looked at: the channel's own list, which is empty.
        assert!(j.p.has_list(k) && j.p.rows(k).is_empty());
        j.p.look_at(1, Some(j.out(j.median)));
        let rows: Vec<u64> = j.p.rows(k).iter().map(|r| r.id).collect();
        assert_eq!(rows, [j.gaussian, j.bin, j.median]);
        // The line starts at the Maths output, then each switched-on row's output.
        assert_eq!(j.p.points(k).unwrap(), vec![j.maths.clone(), j.out(j.gaussian), j.out(j.bin), j.out(j.median)]);
        assert_eq!(j.p.selected_one(), Some(j.median));
        // A row switched off has no place among the points.
        j.p.switch_row(k, j.bin, false);
        assert_eq!(j.p.points(k).unwrap(), vec![j.maths.clone(), j.out(j.gaussian), j.out(j.median)]);
        j.p.switch_row(k, j.bin, true);
        // What a save writes is the end of that line, and the list as layers is the line's.
        let (_, out, keys) = j.p.for_saving(k, &[]);
        assert_eq!((out, keys), (j.out(j.median), vec!["HAADF".to_string(), "BF".to_string()]));
        assert_eq!(j.p.as_layers(k).iter().map(|l| l.id).collect::<Vec<_>>(), rows);
        // The start looked at: the picture is still the line's end, and the Original row is on.
        j.p.look_at(1, Some(j.maths.clone()));
        assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.median)));
        assert!(j.p.original_selected());
        // Back to the channel's own end.
        j.p.look_at(1, None);
        assert!(j.p.rows(k).is_empty());
        let own = OutRef::new(file_box(j.p.recipe(1).unwrap()).unwrap(), "HAADF");
        assert_eq!(j.p.points(k).unwrap(), vec![own.clone()]);
        assert_eq!(j.p.for_saving(k, &[]).1, own);
    }

    #[test]
    fn a_box_of_another_branch_is_changed_by_its_number_and_the_line_on_screen_stays() {
        let mut j = Joined::new();
        let k = (1, 0);
        let branch = layer(&j.p, "gaussian");
        let branch_id = branch.id;
        let maths = j.maths.clone();
        j.p.recipes.get_mut(&1).unwrap().edit(|g| g.add_chain(maths, std::slice::from_ref(&branch)));
        j.p.look_at(1, Some(j.out(j.median)));
        let line = |p: &LayerPanel| p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>();
        assert_eq!(line(&j.p), [j.gaussian, j.bin, j.median]);
        // The branch is not a row of the list on screen: a change to a row of it does nothing.
        let before = j.p.box_row(1, branch_id).unwrap().params;
        j.p.set_params(k, branch_id, vec![Value::Num(9.0)]);
        j.p.switch_row(k, branch_id, false);
        assert_eq!(j.p.box_row(1, branch_id).map(|r| (r.params, r.on)), Some((before, true)));
        // By its number it is changed, and the line on screen is as it was.
        let gaussian_before = j.p.rows(k)[0].params.clone();
        let mut v = j.p.box_row(1, branch_id).unwrap().params;
        v[0] = Value::Num(7.0);
        j.p.set_box(1, branch_id, v.clone());
        j.p.switch_box(1, branch_id, false);
        let changed = j.p.box_row(1, branch_id).unwrap();
        assert_eq!((changed.params, changed.on), (v, false));
        assert_eq!(line(&j.p), [j.gaussian, j.bin, j.median]);
        assert_eq!(j.p.rows(k)[0].params, gaussian_before);
        // Looking at it puts the line on screen on that branch.
        j.p.look_at(1, Some(j.out(branch_id)));
        assert_eq!(line(&j.p), [branch_id]);
        assert_eq!(j.p.selected_one(), Some(branch_id));
        assert_eq!(j.p.points(k).unwrap()[0], j.maths);
        // Picking a channel clears it and selects nothing.
        j.p.picked_channel(1);
        assert!(j.p.recipe(1).unwrap().shown().is_none() && j.p.rows(k).is_empty());
        assert!(!j.p.has_selection());
    }

    #[test]
    fn a_changed_setting_is_brought_into_line_by_the_box_itself() {
        let mut j = Joined::new();
        let node = Node::new(What::Box(std::sync::Arc::new(fsb_engine::graph::FramesBox)), vec![Value::Num(2.0), Value::Num(5.0)]);
        let id = node.id;
        j.p.recipes.get_mut(&1).unwrap().edit(|g| g.add(node));
        let v = |p: &LayerPanel| p.recipes[&1].graph().node(id).unwrap().v.iter().map(|v| v.num()).collect::<Vec<_>>();
        j.p.set_box(1, id.0, vec![Value::Num(7.0), Value::Num(5.0)]);
        assert_eq!(v(&j.p), [7.0, 7.0]);
        j.p.set_box(1, id.0, vec![Value::Num(7.0), Value::Num(3.0)]);
        assert_eq!(v(&j.p), [3.0, 3.0]);
    }

    #[test]
    fn a_box_gives_its_settings_and_the_size_of_what_it_reads() {
        let mut j = Joined::new();
        j.p.look_at(1, Some(j.out(j.median)));
        let size = |p: &LayerPanel, id: u64| p.box_at(1, id).map(|o| (o.info.w, o.info.h, o.k, o.vals));
        let gaussian = j.p.box_row(1, j.gaussian).unwrap().params;
        assert_eq!(size(&j.p, j.gaussian), Some((8, 6, (1, 0), gaussian)));
        // Median reads what Bin made.
        assert_eq!(size(&j.p, j.median).map(|s| (s.0, s.1)), Some((4, 3)));
        // Nothing that isn't a filter's box, and no file but the one on screen.
        assert!(j.p.box_at(1, j.maths.node.0).is_none() && j.p.box_at(2, j.median).is_none());
    }

    #[test]
    fn a_setting_changed_by_number_moves_the_end_of_the_line_it_ends() {
        let mut j = Joined::new();
        let k = (1, 0);
        let mut l = layer(&j.p, "bragg");
        l.params[bragg::OBJECTS] = bragg::to_value(&[bragg::Object::lattice(LatticeKind::Rectangular, [[0.1, 0.0], [0.0, 0.125]], 1, true)]);
        let id = l.id;
        let maths = j.maths.clone();
        let end = j.p.recipes.get_mut(&1).unwrap().edit(|g| g.add_chain(maths, &[l]));
        j.p.look_at(1, Some(end));
        assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&OutRef::new(BoxId(id), FilterBox::RESULT)));
        // Its Output chosen as the rest of the picture: the picture follows it.
        let mut v = j.p.box_row(1, id).unwrap().params;
        v[bragg::OUTPUT] = Value::Choice(bragg::OUTPUT_REST);
        j.p.set_box(1, id, v);
        assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&OutRef::new(BoxId(id), "rest")));
        assert_eq!(j.p.points(k).unwrap().last(), Some(&OutRef::new(BoxId(id), "rest")));
    }

    #[test]
    fn a_row_added_to_a_list_that_starts_at_a_join_follows_the_end() {
        let mut j = Joined::new();
        let k = (1, 0);
        j.p.look_at(1, Some(j.out(j.median)));
        let sobel = layer(&j.p, "sobel");
        let id = j.p.add_row(k, sobel);
        let rows: Vec<u64> = j.p.rows(k).iter().map(|r| r.id).collect();
        assert_eq!(rows, [j.gaussian, j.bin, j.median, id]);
        // The picture and the end of what is saved went with it.
        assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(id)));
        assert_eq!(j.p.for_saving(k, &[]).1, j.out(id));
        j.p.remove_row(k, id);
        assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.median)));
    }

    #[test]
    fn the_channel_picker_lights_a_channel_only_when_the_list_starts_at_one() {
        let mut j = Joined::new();
        let k = (1, 0);
        assert_eq!(j.p.lit_channel(k), Some(0));
        j.p.look_at(1, Some(j.out(j.median)));
        assert_eq!(j.p.lit_channel(k), None);
        j.p.picked_channel(1);
        assert_eq!(j.p.lit_channel(k), Some(0));
        // An image with no list lights its own channel.
        assert_eq!(j.p.lit_channel((5, 1)), Some(1));
        // What was looked at on one channel goes when another comes on screen.
        j.p.look_at(1, Some(j.out(j.median)));
        j.p.arrived_at((1, 1));
        assert!(j.p.recipe(1).unwrap().shown().is_none());
    }

    #[test]
    fn a_recipe_put_back_keeps_what_is_shown_unless_its_box_is_gone() {
        let mut j = Joined::new();
        let k = (1, 0);
        j.p.look_at(1, Some(j.out(j.median)));
        let sobel = layer(&j.p, "sobel");
        let id = j.p.add_row(k, sobel);
        j.p.look_at(1, Some(j.out(id)));
        assert_eq!(j.p.selected_one(), Some(id));
        // Back to the list as it was: the box looked at is gone, so the picture and the selection
        // go to what it read.
        let mut then = j.p.recipe(1).unwrap().clone();
        then.remove(BoxId(id));
        j.p.set_recipe(1, then);
        assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.median)));
        assert_eq!(j.p.selected_one(), Some(j.median));
        // A box that is still there stays shown.
        let same = j.p.recipe(1).unwrap().clone();
        j.p.set_recipe(1, same);
        assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.median)));
        // A recipe with none of the line in it: nothing of it is left, so the picture is the
        // channel's own end.
        let mut bare = j.p.recipe(1).unwrap().clone();
        for id in [j.median, j.bin, j.gaussian, j.maths.node.0] {
            bare.remove(BoxId(id));
        }
        j.p.set_recipe(1, bare);
        assert!(j.p.recipe(1).unwrap().shown().is_none());
    }

    #[test]
    fn a_box_deleted_on_the_canvas_takes_what_reads_it_with_it_and_the_file_box_stays() {
        let mut j = Joined::new();
        let k = (1, 0);
        // The Bin in the middle of the line: Median reads what Bin read, and the line ends there.
        j.p.look_at(1, Some(j.out(j.median)));
        j.p.remove_box(1, j.bin);
        assert!(j.p.recipe(1).unwrap().graph().node(BoxId(j.bin)).is_none());
        assert_eq!(j.p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>(), [j.gaussian, j.median]);
        // The box at the end: the picture goes to what it read.
        j.p.remove_box(1, j.median);
        assert_eq!(j.p.recipe(1).unwrap().shown(), Some(&j.out(j.gaussian)));
        // The Maths box that joins two channels goes with the wires from it.
        let wires = j.p.recipe(1).unwrap().graph().wires().len();
        j.p.remove_box(1, j.maths.node.0);
        assert!(j.p.recipe(1).unwrap().graph().wires().len() < wires);
        // Nothing is done for the file's box, or for a box that isn't there.
        let file = file_box(j.p.recipe(1).unwrap()).unwrap();
        let nodes = j.p.recipe(1).unwrap().graph().nodes().len();
        j.p.remove_box(1, file.0);
        j.p.remove_box(1, 12345);
        j.p.remove_box(9, j.gaussian);
        assert_eq!(j.p.recipe(1).unwrap().graph().nodes().len(), nodes);
    }

    #[test]
    fn a_box_moved_or_resized_is_no_change_to_the_filters_and_tidy_leaves_the_boxes_unplaced() {
        let mut j = Joined::new();
        let stamp = j.p.recipe(1).unwrap().stamp();
        assert!(!j.p.recipe(1).unwrap().arranged());
        j.p.set_box_size(1, j.gaussian, 0);
        assert_eq!(j.p.recipe(1).unwrap().graph().node(BoxId(j.gaussian)).unwrap().size, 0);
        assert!(!j.p.recipe(1).unwrap().arranged(), "a size is not a place");
        j.p.tidy_boxes(1, &|n| [100.0, if n.size == 0 { 26.0 } else { 80.0 }]);
        let places: Vec<[f32; 2]> = j.p.recipe(1).unwrap().graph().nodes().iter().map(|n| n.pos).collect();
        assert!(places.windows(2).any(|w| w[0] != w[1]));
        assert!(!j.p.recipe(1).unwrap().arranged());
        j.p.move_box(1, j.median, [5.0, 6.0]);
        assert_eq!(j.p.recipe(1).unwrap().graph().node(BoxId(j.median)).unwrap().pos, [5.0, 6.0]);
        assert!(j.p.recipe(1).unwrap().arranged());
        // None of it changed the filters.
        assert_eq!(j.p.recipe(1).unwrap().stamp(), stamp);
        // A box that isn't there, or a file that isn't: nothing happens.
        j.p.move_box(1, 999, [1.0, 1.0]);
        j.p.set_box_size(2, j.median, 0);
    }

    #[cfg(feature = "dev")]
    #[test]
    fn each_graph_the_dev_build_can_put_on_an_image_is_a_graph_with_every_wire_on_an_output() {
        use super::super::canvas::sample::shapes_of;
        use crate::filters::asking::Source;
        use fsb_engine::filters::Plane;
        // (name, boxes, wires)
        for (name, boxes, wires) in [("mix", 2, 2), ("overlay", 2, 2), ("bands", 4, 5), ("branches", 4, 3)] {
            let mut p = panel();
            let names = ["HAADF".to_string(), "BF".to_string()];
            p.know_channels(1, &names);
            let info = ImageInfo { w: 8, h: 6, scale: Some(0.1), unit: "nm".into(), channels: names.to_vec(), ..Default::default() };
            p.source = Some(Arc::new(Source { id: (1, 0, 0), version: 0, info, plane: Plane::new(8, 6, vec![0.0; 48]), path: Default::default(), frames: 1 }));
            p.graph_demo(name, (1, 0));
            let r = p.recipe(1).unwrap();
            assert!(r.is_graph(), "{name}");
            assert_eq!((r.graph().nodes().len(), r.graph().wires().len()), (boxes, wires), "{name}");
            assert!(r.graph().broken(&shapes_of(r.graph())).is_empty(), "{name}: a wire from an output that is not there");
            assert_eq!(p.is_graph(1), p.graph_files().contains(&1));
        }
        // A name it does not know changes nothing.
        let mut p = panel();
        p.graph_demo("nothing", (1, 0));
        assert!(p.recipe(1).is_none_or(|r| !r.is_graph()));
    }

    #[test]
    fn the_face_drawn_is_the_switch_or_a_graph_and_a_graph_is_marked() {
        let mut j = Joined::new();
        let lines = seven(&j.p);
        replace_list(&mut j.p, (2, 0), lines);
        let p = &mut j.p;
        // File 1 is a graph (a Maths box joins its channels), file 2 is lines.
        assert!(p.graph_shown(1) && !p.graph_shown(2) && !p.graph_shown(3));
        p.graph_face = true;
        assert!(p.graph_shown(2) && p.graph_shown(3), "the switch says Graph");
        p.toggle_graph_face();
        assert!(!p.graph_face && p.graph_shown(1), "a graph is drawn as one whatever it says");
        // The mark is on the graph's file only, and is not worked out again while nothing changes.
        assert_eq!(p.graph_files(), HashSet::from([1]));
        let before = p.graph_marks.borrow().0.clone();
        assert_eq!(p.graph_files(), HashSet::from([1]));
        assert_eq!(p.graph_marks.borrow().0, before);
        // It goes when the graph does: with the Maths box and the line after it gone, the file
        // has its box alone.
        for id in [j.median, j.bin, j.gaussian, j.maths.node.0] {
            p.remove_box(1, id);
        }
        assert!(!p.graph_shown(1));
        assert!(p.graph_files().is_empty());
    }

    #[test]
    fn with_the_canvas_in_its_own_window_the_section_holds_the_list_and_the_canvas_is_still_on_screen() {
        let mut j = Joined::new();
        let p = &mut j.p;
        // File 1 is a graph: drawn as one in the section, unless the canvas has a window.
        assert!(p.graph_shown(1) && p.graph_in_panel() && p.graph_on_screen());
        p.set_window(true);
        assert!(!p.graph_shown(1) && !p.graph_in_panel(), "the section draws the list");
        assert!(p.graph_on_screen(), "the canvas is on screen, in its window");
        // The switch saying Graph makes no difference while the window is open.
        p.graph_face = true;
        assert!(!p.graph_shown(1) && !p.graph_shown(2));
        p.set_window(false);
        assert!(p.graph_shown(1) && p.graph_shown(2) && p.graph_in_panel());
        // With no image there is no canvas.
        p.source = None;
        p.set_window(true);
        assert!(!p.graph_on_screen());
    }

    #[test]
    fn a_list_that_starts_at_a_box_names_it_for_its_start_and_for_what_a_row_can_read() {
        let mut j = Joined::new();
        let k = (1, 0);
        j.p.look_at(1, Some(j.out(j.median)));
        let maths = j.maths.node;
        assert_eq!(j.p.line_start(k), Some(maths.0), "the list starts at the Maths box");
        let name = match &j.p.recipe(1).unwrap().graph().node(maths).unwrap().what {
            What::Box(d) => d.name().to_string(),
            _ => unreachable!(),
        };
        let choices = j.p.with_choices(k, j.median);
        assert_eq!(choices[0].0, name, "the start is named by its box, not Original");
        assert_eq!(choices[0].1, j.maths);
        assert!(choices.iter().all(|c| c.0 != "Original"));
        // The row after the start, and the start's own row, read it.
        assert_eq!(j.p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>(), [j.gaussian, j.bin, j.median]);
        // A line that starts at the file's channel has Original for its start.
        j.p.look_at(1, Some(OutRef::new(file_box(j.p.recipe(1).unwrap()).unwrap(), "HAADF")));
        assert_eq!(j.p.line_start(k), None);
    }

    #[test]
    fn what_a_save_writes_is_what_the_picture_shows_and_the_others_are_named() {
        let mut j = Joined::new();
        let k = (1, 0);
        let name = |p: &LayerPanel, id: u64| p.box_row(1, id).unwrap().filter.name().to_string();
        let removed = |id: u64| OutRef::new(BoxId(id), fsb_engine::graph::REMOVED);
        j.p.look_at(1, Some(j.out(j.median)));
        // Nothing selected: the end of the line on screen, as a save has always written.
        j.p.deselect();
        let none = j.p.save_choices(k, &[], false);
        assert_eq!((none.choices.clone(), none.shown, none.line_end.clone()), (vec![(name(&j.p, j.median), j.out(j.median))], 0, j.out(j.median)));
        assert_eq!(none.line_end, j.p.for_saving(k, &[]).1);
        // One box selected: its result, then its Removed; with Residual on screen that one is shown.
        j.p.set_selection(vec![j.gaussian]);
        let one = j.p.save_choices(k, &[], false);
        assert_eq!(one.choices, vec![(name(&j.p, j.gaussian), j.out(j.gaussian)), ("Removed".to_string(), removed(j.gaussian))]);
        assert_eq!((one.shown, one.line_end.clone()), (0, j.out(j.median)));
        assert_eq!(j.p.save_choices(k, &[], true).shown, 1);
        // A box with no Removed (Bin changes the size) has only its result, Residual or not.
        j.p.set_selection(vec![j.bin]);
        let bin = j.p.save_choices(k, &[], true);
        assert_eq!((bin.choices, bin.shown), (vec![(name(&j.p, j.bin), j.out(j.bin))], 0));
        // Two selected: each in the order of the line, the later one shown, and no Removed.
        j.p.set_selection(vec![j.median, j.gaussian]);
        let two = j.p.save_choices(k, &[], false);
        assert_eq!((two.choices, two.shown), (vec![(name(&j.p, j.gaussian), j.out(j.gaussian)), (name(&j.p, j.median), j.out(j.median))], 1));
        // The Original row selected: the end of the line, as before.
        j.p.set_selection(vec![ORIGINAL]);
        assert_eq!(j.p.save_choices(k, &[], false).choices.len(), 1);
    }

    #[test]
    fn two_compared_are_saved_each_and_as_their_difference_from_a_compare_box_in_the_copy() {
        let mut j = Joined::new();
        let k = (1, 0);
        j.p.look_at(1, Some(j.out(j.median)));
        let nodes = j.p.recipe(1).unwrap().graph().nodes().len();
        // Of one size: both, and their difference.
        j.p.set_selection(vec![j.gaussian]);
        j.p.pick_second(j.maths.clone());
        let s = j.p.save_choices(k, &[], false);
        let names: Vec<&str> = s.choices.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(names, ["Gaussian blur", "Maths", "Difference"]);
        assert_eq!((s.choices[0].1.clone(), s.choices[1].1.clone(), s.shown), (j.out(j.gaussian), j.maths.clone(), 1));
        assert_eq!(j.p.save_choices(k, &[], true).shown, 2);
        // The Compare box is in the copy the save is given, wired, and not in the file's graph.
        let diff = s.choices[2].1.clone();
        let copy = &s.graph;
        assert_eq!(copy.nodes().len(), nodes + 1);
        assert_eq!(copy.wires_into(InRef { node: diff.node, input: "a" }).first().map(|w| w.from.clone()), Some(j.out(j.gaussian)));
        assert_eq!(copy.wires_into(InRef { node: diff.node, input: "b" }).first().map(|w| w.from.clone()), Some(j.maths.clone()));
        assert_eq!(j.p.recipe(1).unwrap().graph().nodes().len(), nodes);
        assert_eq!(s.line_end, j.out(j.median));
        // Of two sizes (a Bin between them): the two, and no difference.
        j.p.set_selection(vec![j.gaussian]);
        j.p.unpick();
        j.p.pick_second(j.out(j.median));
        assert_eq!(j.p.save_choices(k, &[], true).choices.len(), 2);
        // A third beside them is offered by its name too, and there is no difference of three.
        j.p.pick_second(j.maths.clone());
        let three = j.p.save_choices(k, &[], false);
        assert_eq!(three.choices.len(), 3);
        assert_eq!(three.choices[2].1, j.maths);
    }

    #[test]
    fn a_save_box_is_a_box_of_a_graph_that_no_line_runs_through() {
        use fsb_engine::graph::Save;
        let mut j = Joined::new();
        let k = (1, 0);
        j.p.look_at(1, Some(j.out(j.median)));
        let node = Node::new(What::Box(Arc::new(Save)), vec![Value::Choice(1)]);
        let id = node.id;
        let median = j.out(j.median);
        j.p.recipes.get_mut(&1).unwrap().edit(|g| {
            g.add(node);
            g.connect(median.clone(), DataKind::Image, InRef { node: id, input: Save::IN }).unwrap();
        });
        // The line on screen still ends at the Median, and the Save box is not a row.
        assert_eq!(j.p.rows(k).iter().map(|r| r.id).collect::<Vec<_>>(), [j.gaussian, j.bin, j.median]);
        assert_eq!(j.p.for_saving(k, &[]).1, median);
        // Selected alone it has no result of its own to save: the line's end is.
        j.p.set_selection(vec![id.0]);
        assert_eq!(j.p.save_choices(k, &[], false).choices.len(), 1);
        // Its label is part of the recipe, and typing one changes nothing it reads.
        let before = j.p.recipe(1).unwrap().fingerprint();
        j.p.set_box_label(1, id.0, "_x".into());
        assert_ne!(j.p.recipe(1).unwrap().fingerprint(), before);
        assert_eq!(j.p.recipe(1).unwrap().graph().ending_of(id), "_x");
        assert_eq!(j.p.for_saving(k, &[]).1, median);
    }

    /// A Mix in file 1 reading the file's two channels.
    fn add_mix(j: &mut Joined) -> u64 {
        use fsb_engine::graph::Mix;
        let node = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(1)]);
        let id = node.id;
        let r = j.p.recipes.get_mut(&1).unwrap();
        let file = file_box(r).unwrap();
        r.edit(|g| {
            g.add(node);
            for name in ["HAADF", "BF"] {
                g.connect(OutRef::new(file, name), DataKind::Image, InRef { node: id, input: Mix::IN }).unwrap();
            }
        });
        id.0
    }

    /// One frame of a box's settings drawn in a window, with these events.
    fn draw_settings(p: &mut LayerPanel, ctx: &eframe::egui::Context, id: u64, events: Vec<eframe::egui::Event>) {
        use eframe::egui;
        let raw = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 600.0))), time: Some(ctx.input(|i| i.time) + 0.1), events, ..Default::default() };
        let out = ctx.run_ui(raw, |ui| {
            let b = p.plain_box(1, id).unwrap();
            let mut vals = b.vals;
            p.box_controls(ui, &crate::style::DARK, 1, id, &b.def, &b.feeds, &mut vals);
        });
        out.drop_without_applying_deltas();
    }

    /// A click on `at`, over three frames drawn after the first (which shows where things are).
    fn click_settings(p: &mut LayerPanel, ctx: &eframe::egui::Context, id: u64, at: eframe::egui::Pos2) {
        use eframe::egui::{Event, PointerButton};
        let button = |pressed| Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Default::default() };
        draw_settings(p, ctx, id, vec![Event::PointerMoved(at)]);
        draw_settings(p, ctx, id, vec![button(true)]);
        draw_settings(p, ctx, id, vec![button(false)]);
        draw_settings(p, ctx, id, vec![]);
    }

    #[test]
    fn a_mix_opened_out_shows_a_line_for_each_wire_and_its_changes_reach_the_graph() {
        use fsb_engine::graph::Mix;
        let mut j = Joined::new();
        let id = add_mix(&mut j);
        crate::dev::places::start();
        let ctx = eframe::egui::Context::default();
        let before = j.p.selection();
        draw_settings(&mut j.p, &ctx, id, vec![]);
        let lines = j.p.wire_lines(1, id);
        assert_eq!(lines.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["HAADF", "BF"]);
        let to = InRef { node: BoxId(id), input: Mix::IN };
        let wire = |j: &Joined, place: usize| j.p.recipe(1).unwrap().graph().wires_into(to)[place].v.clone();
        // The second wire's Invert tick.
        let tick = crate::dev::places::at(&format!("wire_setting:{id}:1:1"));
        click_settings(&mut j.p, &ctx, id, tick.center());
        assert_eq!(wire(&j, 1)[Mix::INVERT], Value::Choice(1));
        assert_eq!(wire(&j, 0)[Mix::INVERT], Value::Choice(0));
        // Normalise, the box's own tick, is on and goes off.
        let normalise = crate::dev::places::at(&format!("box_setting:{id}:0"));
        let node = |j: &Joined| j.p.recipe(1).unwrap().graph().node(BoxId(id)).unwrap().v.clone();
        assert_eq!(node(&j), [Value::Choice(1)]);
        click_settings(&mut j.p, &ctx, id, eframe::egui::pos2(normalise.left() + 6.0, normalise.center().y));
        assert_eq!(node(&j), [Value::Choice(0)]);
        // A weight dragged to the left end of its slider is exactly 0.
        let slider = crate::dev::places::at(&format!("wire_setting:{id}:0:0"));
        click_settings(&mut j.p, &ctx, id, eframe::egui::pos2(slider.left() + 0.5, slider.center().y));
        assert_eq!(wire(&j, 0)[Mix::WEIGHT], Value::Num(0.0));
        assert_eq!(wire(&j, 1)[Mix::WEIGHT], Value::Num(1.0));
        // None of it touched what is selected.
        assert_eq!(j.p.selection(), before);
    }

    #[test]
    fn a_weight_steps_from_0_to_one_thousandth_and_back() {
        use crate::routing::nudged;
        let (min, max) = (0.0, 100.0);
        assert_eq!(nudged(0.0, min, max, true, false, true), 0.001);
        assert_eq!(nudged(0.001, min, max, true, false, false), 0.0);
        assert_eq!(nudged(0.0, min, max, true, false, false), 0.0);
        let up = nudged(1.0, min, max, true, false, true);
        assert!(up > 1.0 && up < 1.2);
        assert_eq!(nudged(100.0, min, max, true, false, true), 100.0);
    }

    #[test]
    fn a_save_box_opened_out_draws_its_format_and_changes_nothing_until_asked() {
        let mut j = Joined::new();
        let node = Node::new(What::Box(Arc::new(fsb_engine::graph::Save)), vec![Value::Choice(0)]);
        let id = node.id;
        j.p.recipes.get_mut(&1).unwrap().edit(|g| g.add(node));
        crate::dev::places::start();
        let ctx = eframe::egui::Context::default();
        let stamp = j.p.recipe(1).unwrap().stamp();
        draw_settings(&mut j.p, &ctx, id.0, vec![]);
        draw_settings(&mut j.p, &ctx, id.0, vec![]);
        assert!(crate::dev::places::get(&format!("box_setting:{}:0", id.0)).is_some());
        assert_eq!(j.p.recipe(1).unwrap().stamp(), stamp);
    }

    #[test]
    fn a_dragged_range_handle_sets_that_wires_low_alone_and_a_double_click_gives_auto_again() {
        use eframe::egui::{Event, PointerButton, pos2};
        use fsb_engine::graph::{Image, Part, Values};
        use fsb_engine::filters::PlaneData;
        let mut j = Joined::new();
        let id = add_mix(&mut j);
        // The small pictures of what the Mix reads: a ramp.
        let info = Arc::new(ImageInfo { w: 100, h: 100, ..Default::default() });
        let ramp = || Image { data: PlaneData::frame(Arc::new((0..10000).map(|v| v as f32 / 10000.0).collect()), 0, 10000), w: 100, h: 100, frames: 1, part: Part::whole(100, 100, 1), info: info.clone(), values: Values::counts() };
        let file = file_box(j.p.recipes.get(&1).unwrap()).unwrap();
        j.p.canvas.keep_small(1, vec![(OutRef::new(file, "HAADF"), 1, ramp()), (OutRef::new(file, "BF"), 1, ramp())]);
        crate::dev::places::start();
        let ctx = eframe::egui::Context::default();
        draw_settings(&mut j.p, &ctx, id, vec![]);
        let wire = |j: &Joined| j.p.recipe(1).unwrap().graph().wires_into(InRef { node: BoxId(id), input: fsb_engine::graph::Mix::IN })[0].v.clone();
        assert!(wire(&j)[2].num().is_nan() && wire(&j)[3].num().is_nan());
        let at = crate::dev::places::at(&format!("wire_setting:{id}:0:2"));
        let (y, x) = (at.top() + 20.0, |f: f32| at.left() + f * at.width());
        let button = |p, pressed| Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Default::default() };
        // Drag from near the Low handle to a third of the way.
        let from = pos2(x(0.03), y);
        draw_settings(&mut j.p, &ctx, id, vec![Event::PointerMoved(from)]);
        draw_settings(&mut j.p, &ctx, id, vec![button(from, true)]);
        draw_settings(&mut j.p, &ctx, id, vec![Event::PointerMoved(pos2(x(0.2), y))]);
        draw_settings(&mut j.p, &ctx, id, vec![Event::PointerMoved(pos2(x(0.3), y))]);
        draw_settings(&mut j.p, &ctx, id, vec![button(pos2(x(0.3), y), false)]);
        draw_settings(&mut j.p, &ctx, id, vec![]);
        let v = wire(&j);
        assert!((v[2].num() - 0.3).abs() < 0.06, "{:?}", v[2]);
        assert_eq!(v[3].num().to_bits(), f64::NAN.to_bits());
        // The other wire is as it was.
        let other = j.p.recipe(1).unwrap().graph().wires_into(InRef { node: BoxId(id), input: fsb_engine::graph::Mix::IN })[1].v.clone();
        assert!(other[2].num().is_nan());
        // A double-click on that handle gives Auto again.
        let on = pos2(x(v[2].num() as f32), y);
        for pressed in [true, false, true, false] {
            draw_settings(&mut j.p, &ctx, id, vec![Event::PointerMoved(on), button(on, pressed)]);
        }
        draw_settings(&mut j.p, &ctx, id, vec![]);
        assert_eq!(wire(&j)[2].num().to_bits(), f64::NAN.to_bits());
        // With Normalise off the handles are greyed and do nothing.
        j.p.set_box(1, id, vec![Value::Choice(0)]);
        draw_settings(&mut j.p, &ctx, id, vec![]);
        for e in [Event::PointerMoved(from), button(from, true), Event::PointerMoved(pos2(x(0.3), y)), Event::PointerMoved(pos2(x(0.4), y)), button(pos2(x(0.4), y), false)] {
            draw_settings(&mut j.p, &ctx, id, vec![e]);
        }
        assert!(wire(&j)[2].num().is_nan());
    }

    /// A file's filters as a filters file holds them: a Flatten with a ball radius of 1 nm, a Patch-PCA
    /// at its Auto patch size, and a Mix of the two channels, on a 64 by 48 file of 0.1 nm pixels.
    fn saved_filters(p: &mut LayerPanel) -> (String, ImageInfo) {
        use fsb_engine::graph::Mix;
        let info = two_channel_file(p, &["HAADF", "BF"]);
        let info = ImageInfo { w: 64, h: 48, ..info };
        p.begin_list((1, 0));
        let mut flatten = Layer::new(p.reg.get("flatten").unwrap(), &info);
        flatten.params[0] = Value::Choice(3);
        flatten.params[3] = Value::Num(1.0);
        let patch = Layer::new(p.reg.get("patch_pca").unwrap(), &info);
        assert!(patch.params[0].num().is_nan(), "Auto");
        p.add_row((1, 0), flatten);
        p.add_row((1, 0), patch);
        let mix = Node::new(What::Box(Arc::new(Mix)), vec![Value::Choice(0)]);
        let mix_id = mix.id;
        p.recipes.get_mut(&1).unwrap().edit(|g| {
            let file = g.nodes().iter().find(|n| matches!(n.what, What::File(_))).unwrap().id;
            g.add(mix);
            for key in ["HAADF", "BF"] {
                g.connect(OutRef::new(file, key), DataKind::Image, InRef { node: mix_id, input: Mix::IN }).unwrap();
            }
        });
        let file = FileId { key: 1, path: PathBuf::from("a.emd"), version: 0 };
        let made = p.made_on(&file, "a.emd", &info, 1);
        assert!(made.is_some());
        (serde_json::to_string(&crate::filters::saved::filters_json(p.recipe(1).unwrap(), made.as_ref())).unwrap(), info)
    }

    fn radius(p: &LayerPanel, file: u64) -> f64 {
        let n = p.recipe(file).unwrap().graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.id() == "flatten"))).unwrap();
        n.v[3].num()
    }

    fn read_filters(text: &str, info: &ImageInfo) -> Recipe {
        crate::filters::saved::filters_from(text, info, "HAADF", (None, None)).unwrap()
    }

    #[test]
    fn loaded_filters_replace_what_the_file_has_and_find_their_channels_by_name_then_place_then_are_left_broken() {
        let mut p = panel();
        let (text, info) = saved_filters(&mut p);
        let to = |key: u64| FileId { key, path: PathBuf::from(format!("{key}.emd")), version: 0 };
        let finer = |channels: &[&str]| ImageInfo { w: 128, h: 96, scale: Some(0.05), channels: channels.iter().map(|c| c.to_string()).collect(), ..info.clone() };
        // A file with a Gaussian of its own and its channels the other way round.
        let two = finer(&["BF", "HAADF"]);
        p.know_channels(2, &two.channels);
        p.begin_list((2, 0));
        let had = p.add_row((2, 0), layer(&p, "gaussian"));
        let before = p.recipe(2).unwrap().clone();
        assert!(p.load_filters(read_filters(&text, &info), &to(2), &two, 1, &HashSet::new()).unwrap().is_empty());
        let r = p.recipe(2).unwrap();
        assert!(r.graph().node(BoxId(had)).is_none() && r.fingerprint() != before.fingerprint(), "replaced, not added to");
        assert!(p.is_graph(2));
        assert_eq!(mix_sources(&p, 2), ["HAADF", "BF"], "by name");
        // The same length in nm on pixels half the size; Auto is Auto.
        assert_eq!(radius(&p, 2), 1.0);
        let patch = r.graph().nodes().iter().find(|n| matches!(&n.what, What::Box(d) if d.as_filter().is_some_and(|f| f.id() == "patch_pca"))).unwrap();
        assert!(patch.v[0].num().is_nan());
        // What Undo does to bring back what was there.
        let loaded = r.clone();
        p.set_recipe(2, before.clone());
        assert_eq!(p.recipe(2).unwrap().fingerprint_of_work(), before.fingerprint_of_work());
        assert_ne!(loaded.fingerprint_of_work(), before.fingerprint_of_work());
        // Names that are not there: the channels in the same places.
        let other = finer(&["A", "B"]);
        p.know_channels(3, &other.channels);
        p.load_filters(read_filters(&text, &info), &to(3), &other, 1, &HashSet::new()).unwrap();
        assert_eq!(mix_sources(&p, 3), ["A", "B"], "by place");
        // A file with one channel: the wire from the second is left broken, named by its channel.
        let one = finer(&["HAADF"]);
        p.know_channels(4, &one.channels);
        p.load_filters(read_filters(&text, &info), &to(4), &one, 1, &HashSet::new()).unwrap();
        assert_eq!(mix_sources(&p, 4), ["HAADF", "BF"]);
    }

    #[test]
    fn loaded_filters_with_no_file_they_were_made_on_are_brought_into_range() {
        let mut p = panel();
        let (text, info) = saved_filters(&mut p);
        let mut j: serde_json::Value = serde_json::from_str(&text).unwrap();
        j.as_object_mut().unwrap().remove("made_on");
        let at = j["boxes"].as_array().unwrap().iter().position(|b| b["id"] == serde_json::json!("flatten")).unwrap();
        j["boxes"][at]["settings"]["ball_radius"] = serde_json::json!(100.0);
        let to = FileId { key: 2, path: PathBuf::from("2.emd"), version: 0 };
        p.know_channels(2, &info.channels);
        p.load_filters(read_filters(&j.to_string(), &info), &to, &info, 1, &HashSet::new()).unwrap();
        // The most a 64 by 48 file of 0.1 nm pixels takes: half its short side.
        assert!((radius(&p, 2) - 2.4).abs() < 1e-9, "{}", radius(&p, 2));
        assert_eq!(mix_sources(&p, 2), ["HAADF", "BF"]);
    }

    #[test]
    fn filters_made_on_another_kind_of_file_or_with_no_filters_are_refused_and_the_file_stays_as_it_was() {
        let mut p = panel();
        let (text, info) = saved_filters(&mut p);
        let to = FileId { key: 2, path: PathBuf::from("2.emd"), version: 0 };
        p.know_channels(2, &info.channels);
        p.begin_list((2, 0));
        p.add_row((2, 0), layer(&p, "gaussian"));
        let before = p.recipe(2).unwrap().fingerprint();
        let mut j: serde_json::Value = serde_json::from_str(&text).unwrap();
        j["made_on"]["kind"] = serde_json::json!("4d");
        let refused = p.load_filters(read_filters(&j.to_string(), &info), &to, &info, 1, &HashSet::new());
        assert_eq!(refused.err().as_deref(), Some("Made for a 4D file"));
        assert_eq!(p.recipe(2).unwrap().fingerprint(), before);
        // No filters in it.
        let empty = Recipe::new(Graph::of_file(FileSpec::Follow).0).to_filters_json(&fsb_engine::graph::Hooks::plain(), "x", None);
        let refused = p.load_filters(read_filters(&empty.to_string(), &info), &to, &info, 1, &HashSet::new());
        assert_eq!(refused.err().as_deref(), Some("No filters in this file"));
        assert_eq!(p.recipe(2).unwrap().fingerprint(), before);
        // Newer, and not filters: refused as it is read.
        j["graph_version"] = serde_json::json!(99);
        assert_eq!(crate::filters::saved::filters_from(&j.to_string(), &info, "HAADF", (None, None)).err().unwrap().to_string(), "Saved by a newer version");
        assert_eq!(crate::filters::saved::filters_from("[1, 2", &info, "HAADF", (None, None)).err().unwrap().to_string(), "Not a filters file");
        assert_eq!(crate::filters::saved::filters_from("{\"a\": 1}", &info, "HAADF", (None, None)).err().unwrap().to_string(), "Not a filters file");
    }

    fn filters_of(p: &LayerPanel, k: (u64, usize)) -> Vec<&'static str> {
        p.as_layers(k).iter().map(|l| l.filter.id()).collect()
    }

    #[test]
    fn filters_carried_to_another_file_go_to_every_channel_whose_name_matches() {
        let mut p = panel();
        let on = |names: &[&str]| ImageInfo { w: 64, h: 48, scale: Some(0.1), unit: "nm".into(), channels: names.iter().map(|c| c.to_string()).collect(), ..Default::default() };
        let one = on(&["HAADF", "BF"]);
        p.know_channels(1, &one.channels);
        p.begin_list((1, 0));
        p.add_row((1, 0), layer(&p, "gaussian"));
        p.begin_list((1, 1));
        p.add_row((1, 1), layer(&p, "median"));
        assert!(!p.is_graph(1));
        let to = |key: u64| FileId { key, path: PathBuf::from(format!("{key}.emd")), version: 0 };
        // Its channels in another order, and one more: each gets the line of the channel of its name.
        let two = on(&["BF", "HAADF", "DF"]);
        p.know_channels(2, &two.channels);
        assert!(p.carry_graph(1, &one, &to(2), &two, 1, &HashSet::new()).is_some());
        assert_eq!(filters_of(&p, (2, 0)), ["median"]);
        assert_eq!(filters_of(&p, (2, 1)), ["gaussian"]);
        assert!(filters_of(&p, (2, 2)).is_empty());
        // A file with fewer channels gets the line of the one it has.
        let three = on(&["HAADF"]);
        p.know_channels(3, &three.channels);
        assert!(p.carry_graph(1, &one, &to(3), &three, 1, &HashSet::new()).is_some());
        assert_eq!(filters_of(&p, (3, 0)), ["gaussian"]);
        // The file left is as it was.
        assert_eq!(filters_of(&p, (1, 0)), ["gaussian"]);
        assert_eq!(filters_of(&p, (1, 1)), ["median"]);
    }

    #[test]
    fn changing_channel_inside_a_file_copies_the_line_until_the_copy_is_changed_or_run() {
        let mut p = panel();
        let info = ImageInfo { w: 64, h: 48, channels: vec!["A".into(), "B".into()], ..Default::default() };
        p.know_channels(1, &info.channels);
        p.begin_list((1, 0));
        let first = p.add_row((1, 0), layer(&p, "gaussian"));
        let slow = p.add_row((1, 0), layer(&p, "patch_pca"));
        let copy = |p: &mut LayerPanel| {
            let (line, slow) = p.copy_line((1, 0), (1, 1))?;
            p.follow.took_line((1, 1), line, 0, 0, &slow);
            Some(slow)
        };
        let waiting = copy(&mut p).unwrap();
        assert_eq!(filters_of(&p, (1, 1)), ["gaussian", "patch_pca"]);
        let ids = |p: &LayerPanel, k| p.as_layers(k).iter().map(|l| l.id).collect::<Vec<u64>>();
        assert!(ids(&p, (1, 1)).iter().all(|id| ![first, slow].contains(id)), "boxes of its own");
        assert_eq!(waiting.len(), 1, "the slow box waits");
        assert_eq!(filters_of(&p, (1, 0)), ["gaussian", "patch_pca"], "the channel left is as it was");
        // A copy left as it was takes the next setting.
        let mut v = p.recipe(1).unwrap().graph().node(BoxId(first)).unwrap().v.clone();
        v[0] = Value::Num(4.0);
        p.set_box(1, first, v);
        assert!(copy(&mut p).is_some());
        let sigma = |p: &LayerPanel| p.as_layers((1, 1))[0].params[0].clone();
        assert_eq!(sigma(&p), Value::Num(4.0));
        // Changed by hand, it is the channel's own.
        let mine = ids(&p, (1, 1))[0];
        let mut v = p.recipe(1).unwrap().graph().node(BoxId(mine)).unwrap().v.clone();
        v[0] = Value::Num(9.0);
        p.set_box(1, mine, v);
        assert!(copy(&mut p).is_none());
        assert_eq!(sigma(&p), Value::Num(9.0));
        // A channel with a line of its own, never copied onto, keeps it.
        let mut q = panel();
        q.know_channels(2, &info.channels);
        q.begin_list((2, 0));
        q.add_row((2, 0), layer(&q, "gaussian"));
        q.begin_list((2, 1));
        let own = q.add_row((2, 1), layer(&q, "median"));
        assert!(q.copy_line((2, 0), (2, 1)).is_none());
        assert_eq!(ids(&q, (2, 1)), [own]);
    }
}
