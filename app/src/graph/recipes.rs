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

    /// The files a graph is worked out on as the window knows them: this file with its channels
    /// (`info`, `frames`) and what else it holds, and each second file the graph reads.
    fn disk_for(&self, file: &FileId, info: &ImageInfo, frames: usize, graph: &Graph) -> OnDisk {
        let mut disk = OnDisk::new();
        disk.tell_like(file, self.channel_keys(file.key), info, frames);
        disk.tell_also(file, self.book.seconds.extras(file.key));
        self.tell_scan(&mut disk, file, self.book.seconds.extras(file.key));
        for (f, outs) in self.book.seconds.told(graph) {
            disk.tell(&f, outs);
        }
        disk
    }

    /// Whether the file has any filters: a box that is not the file's.
    pub(crate) fn has_filters(&self, file: u64) -> bool {
        self.book.recipes.get(&file).is_some_and(|r| r.graph().nodes().iter().any(|n| matches!(n.what, What::Box(_))))
    }

    /// The file's filters with the file they are on (`name`, and its outputs), as a filters file keeps it.
    pub(crate) fn made_on(&self, file: &FileId, name: &str, info: &ImageInfo, frames: usize) -> Option<MadeOn> {
        let r = self.book.recipes.get(&file.key)?;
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
        self.book.recipes.insert(to.key, carried.recipe);
        self.know_channels(to.key, &info.channels);
        if let Some(r) = self.book.recipes.get(&to.key) {
            if self.pick.selection().iter().any(|id| *id != super::ORIGINAL && r.graph().node(BoxId(*id)).is_none()) {
                self.deselect();
            }
        }
        self.pick.canvas.fit(to.key);
        self.link.dirty = true;
        Ok(carried.parked)
    }

    /// A channel's output of its file's box, from the channel's number. The one place a number
    /// becomes a key. None if the file has no recipe, or the channel no key yet: it has no list.
    pub(super) fn channel_out(&self, k: (u64, usize)) -> Option<OutRef> {
        let key = self.book.keys.get(&k.0)?.get(k.1)?;
        Some(OutRef::new(file_box(self.book.recipes.get(&k.0)?)?, key))
    }

    /// What a save of a file's channel works on: the file's graph and the end of the list on
    /// screen (with no list, a graph of the file alone and the channel itself), and the keys of
    /// the file's channels. `names` are the file's channel names, for a file with no keys yet.
    pub(crate) fn for_saving(&self, k: (u64, usize), names: &[String]) -> (Arc<Graph>, OutRef, Vec<String>) {
        let known = self.channel_keys(k.0);
        let keys = if known.len() > k.1 { known.to_vec() } else { fsb_engine::graph::keys_for(names, k.1 + 1) };
        // A scan or a spectrum image shown by itself is saved as the view's own picture of it.
        if let Some(a) = self.source.as_ref().filter(|s| (s.id.0, s.id.1) == k).and_then(|s| self.asking(s)) {
            if let Some(out) = &a.view_out {
                return (a.graph.clone(), out.clone(), keys);
            }
        }
        if let Some((r, channel)) = self.book.recipes.get(&k.0).zip(self.channel_out(k)) {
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
        let mut boxes: Vec<BoxId> = self.pick.selection().into_iter().filter(|id| *id != ORIGINAL).map(BoxId).filter(|id| g.node(*id).is_some_and(|n| matches!(n.what, What::Box(_)))).collect();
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
        let pair = self.pick.second.as_ref().and_then(|_| self.source.as_ref().filter(|s| (s.id.0, s.id.1) == k)).and_then(|s| self.asking(s)).and_then(|a| self.pair_in(&a).map(|p| (p.clone(), a.same_size(&p.0, &p.1))));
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
        let Some(r) = self.book.recipes.get_mut(&k.0) else { return };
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
        let chosen = match self.pick.selection().as_slice() {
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
        let r = self.book.recipes.get_mut(&k.0)?;
        let mut feeds = vec![Vec::new(); def.inputs().len()];
        if let Some(input) = takes_in(&def) {
            let shape = r.graph().nearest(&end, input.kind, shapes).and_then(|o| shapes.iter().find(|s| s.0 == o)).map(|s| s.2.clone());
            if let Some(at) = def.inputs().iter().position(|i| i.key == input.key) {
                feeds[at] = shape.into_iter().map(|shape| Feed { shape, v: Vec::new() }).collect();
            }
        }
        let mut v: Vec<_> = def.params(&feeds).into_iter().map(|d| d.default).collect();
        // A virtual detector starts as the live detector set on the scan by itself.
        if let Some(set) = self.book.view_dets.get(&k.0).filter(|s| def.image_of() == Some(DataKind::FourD) && s.len() == v.len()) {
            v = set.clone();
        }
        let mut node = Node::new(What::Box(def.clone()), v);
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
        let Some(r) = self.book.recipes.get_mut(&k.0) else { return false };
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
        self.pick.before = false;
        self.link.dirty = true;
    }

    /// Whether the box is a row of the list on screen.
    pub(crate) fn on_list(&self, k: (u64, usize), id: BoxId) -> bool {
        self.place_of(k, id.0).is_some()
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
        row_at(self.book.recipes.get(&file)?.graph(), BoxId(id))
    }

    /// The boxes of the list on screen, for choosing at a fork which way the list goes.
    fn line_boxes(&self, file: u64) -> Vec<BoxId> {
        let Some(src) = self.source.as_ref().filter(|s| s.id.0 == file) else { return Vec::new() };
        self.end((file, src.id.1)).map_or_else(Vec::new, |(r, end)| r.graph().route(end).rows.iter().map(|row| row.node).collect())
    }

    /// Changes the settings of a box anywhere in the file's graph, on the list on screen or not.
    /// A changed Output moves the wire the box leaves by.
    pub(crate) fn set_box(&mut self, file: u64, id: u64, params: Params) {
        // The live detector of the scan by itself is the window's, not the graph's.
        if self.view_detector().is_some_and(|d| d.0 == file && d.1 == BoxId(id)) {
            self.book.view_dets.insert(file, params);
            self.book.view_set += 1;
            self.link.dirty = true;
            return;
        }
        let prefer = self.line_boxes(file);
        let Some(r) = self.book.recipes.get_mut(&file) else { return };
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
        let Some(r) = self.book.recipes.get_mut(&file) else { return };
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
        self.link.dirty = true;
    }

    /// Gives a box anywhere in the file's graph a label (`Node::label`).
    pub(crate) fn set_box_label(&mut self, file: u64, id: u64, label: String) {
        let Some(r) = self.book.recipes.get_mut(&file) else { return };
        if r.graph().node(BoxId(id)).is_some_and(|n| n.label != label) {
            r.edit(|g| g.set_label(BoxId(id), label));
        }
    }

    /// Switches a box anywhere in the file's graph on or off.
    pub(crate) fn switch_box(&mut self, file: u64, id: u64, on: bool) {
        let Some(r) = self.book.recipes.get_mut(&file) else { return };
        if r.graph().node(BoxId(id)).is_some() {
            r.edit(|g| g.set_on(BoxId(id), on));
        }
    }

    /// Removes a box anywhere in the file's graph, as a row's × does for the list on screen: a
    /// "With", "Apply to" or "Patches from" that read it goes with it, and each channel's end
    /// settles where its branch now ends. Nothing is done for the file's box.
    pub(crate) fn remove_box(&mut self, file: u64, id: u64) {
        let Some(r) = self.book.recipes.get_mut(&file) else { return };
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
        if let Some(r) = self.book.recipes.get_mut(&file) {
            r.arrange(|g| g.set_pos(BoxId(id), pos));
        }
    }

    /// Puts boxes of the file's graph at their places together, as a drag of several does. Not a
    /// change to the filters.
    pub(crate) fn move_boxes(&mut self, file: u64, to: &[(u64, [f32; 2])]) {
        if let Some(r) = self.book.recipes.get_mut(&file) {
            r.arrange(|g| to.iter().for_each(|(id, pos)| g.set_pos(BoxId(*id), *pos)));
        }
    }

    /// Copies boxes of the file's graph, with the wires between them, for pasting in this file or
    /// another. Nothing is copied from none.
    pub(crate) fn copy_boxes(&mut self, file: u64, ids: &[BoxId]) {
        let Some(clip) = self.book.recipes.get(&file).map(|r| r.graph().copy_of(ids)).filter(|c| !c.is_empty()) else { return };
        self.pick.clip = Some(clip);
    }

    /// Pastes boxes copied ([`Recipe::paste`]) in the file's graph, where each channel's end
    /// settles as it does for any wire made on the canvas. Gives the new boxes.
    pub(crate) fn paste_boxes(&mut self, file: u64, clip: &fsb_engine::graph::Clip, at: [f32; 2]) -> Vec<BoxId> {
        let keys = self.book.keys.get(&file).cloned().unwrap_or_default();
        let Some(r) = self.book.recipes.get_mut(&file) else { return Vec::new() };
        let made = r.paste(clip, at, &keys);
        if !made.is_empty() {
            r.settle_ends();
            r.keep_arranged();
            self.link.dirty = true;
        }
        made
    }

    /// Sets how much of a box is drawn on the canvas (`Node::size`). Not a change to the filters.
    pub(crate) fn set_box_size(&mut self, file: u64, id: u64, size: u8) {
        if let Some(r) = self.book.recipes.get_mut(&file) {
            r.arrange(|g| g.set_size(BoxId(id), size));
        }
    }

    /// The boxes under a box in its column move down by `by` (up if negative), as one opened out
    /// grows. Not a change to the filters, and not a move by hand.
    pub(crate) fn shift_below(&mut self, file: u64, id: u64, by: f32) {
        let Some(r) = self.book.recipes.get_mut(&file) else { return };
        let Some(top) = r.graph().node(BoxId(id)).map(|n| n.pos) else { return };
        let below: Vec<BoxId> = r.graph().nodes().iter().filter(|n| n.id != BoxId(id) && n.pos[1] > top[1] && (n.pos[0] - top[0]).abs() < super::canvas::BOX_W).map(|n| n.id).collect();
        r.arrange(|g| {
            for b in below {
                if let Some(p) = g.node(b).map(|n| n.pos) {
                    g.set_pos(b, [p[0], p[1] + by]);
                }
            }
        });
        self.pick.shifted = true;
    }

    /// Lays the file's boxes out on the canvas ([`Recipe::tidy`]); `size` gives a box's width and
    /// height.
    pub(crate) fn tidy_boxes(&mut self, file: u64, size: &dyn Fn(&Node) -> [f32; 2]) {
        if let Some(r) = self.book.recipes.get_mut(&file) {
            // The window lays boxes out by itself only while none has been placed by hand.
            self.pick.tidied |= r.arranged();
            r.tidy(size);
        }
    }

    /// The boxes were tidied since this was last asked, after one was placed by hand.
    pub(crate) fn take_tidied(&mut self) -> bool {
        std::mem::take(&mut self.pick.tidied)
    }

    /// Where every box of the file sits on the canvas, by number: what undo keeps, since a move
    /// is a step.
    pub(crate) fn places(&self, file: u64) -> Vec<(u64, [f32; 2])> {
        self.book.recipes.get(&file).map_or_else(Vec::new, |r| r.graph().nodes().iter().map(|n| (n.id.0, n.pos)).collect())
    }

    /// Whether a box has been placed by hand in the file's graph. Until then the window lays the
    /// boxes out itself.
    pub(crate) fn arranged(&self, file: u64) -> bool {
        self.book.recipes.get(&file).is_some_and(|r| r.arranged())
    }


    /// The canvas is on screen, in the Filters section or in its own window.
    pub(crate) fn graph_on_screen(&self) -> bool {
        self.pick.window_open && self.source.is_some() || self.graph_in_panel()
    }

    /// The Graph face is the one drawn in the Filters section for the image on screen.
    pub(crate) fn graph_in_panel(&self) -> bool {
        self.source.as_ref().is_some_and(|s| self.graph_shown(s.id.0))
    }

    /// Ctrl+E: the switch at the top of the Filters section goes to the other side.
    pub(crate) fn toggle_graph_face(&mut self) {
        self.pick.graph_face = !self.pick.graph_face;
    }

    /// The Graph face is the one drawn in the Filters section for a file: the switch says Graph,
    /// or its filters are a graph. With the canvas in a window of its own the section holds the
    /// list.
    pub(crate) fn graph_shown(&self, file: u64) -> bool {
        !self.pick.window_open && (self.pick.graph_face || self.is_graph(file))
    }

    /// The keys of the files whose filters are a graph this session, for the mark on their tiles.
    /// Made again only when a recipe has changed.
    pub(crate) fn graph_files(&self) -> HashSet<u64> {
        let mut stamps: Vec<(u64, u64)> = self.book.recipes.iter().map(|(file, r)| (*file, r.stamp())).collect();
        stamps.sort_unstable();
        let mut cache = self.book.graph_marks.borrow_mut();
        if cache.0 != stamps {
            cache.1 = self.book.recipes.iter().filter(|(_, r)| r.is_graph()).map(|(file, _)| *file).collect();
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
        let (Some(channel), Some(r)) = (self.channel_out(k), self.book.recipes.get(&file)) else { return };
        let own = r.end_of(&channel).cloned();
        let prefer = self.line_boxes(file);
        let shown = out.as_ref().map(|o| r.graph().end_from(o, &prefer)).filter(|end| Some(end) != own.as_ref());
        let Some(r) = self.book.recipes.get_mut(&file) else { return };
        if r.shown() != shown.as_ref() {
            r.show(shown);
        }
        self.book.looked.insert(file, k.1);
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
                self.pick.opens = Some(ViewMode::SplitImage);
            }
        }
    }

    /// A channel was picked: the picture is that channel's own end, and nothing is selected.
    pub(crate) fn picked_channel(&mut self, file: u64) {
        if let Some(r) = self.book.recipes.get_mut(&file).filter(|r| r.shown().is_some()) {
            r.show(None);
        }
        self.book.looked.remove(&file);
        self.deselect();
    }

    /// An image has come on screen: what the file's recipe shows goes if it was looked at on
    /// another channel.
    pub(crate) fn arrived_at(&mut self, k: (u64, usize)) {
        if self.book.looked.get(&k.0).is_some_and(|c| *c != k.1) {
            self.book.looked.remove(&k.0);
            if let Some(r) = self.book.recipes.get_mut(&k.0).filter(|r| r.shown().is_some()) {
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
        let scan = || self.scan_channel(file).and_then(|c| self.channel_keys(file).get(c)) == Some(&o.output);
        self.book.recipes.get(&file).and_then(file_box) == Some(o.node) && (self.book.seconds.extras(file).iter().any(|e| e.0.key == o.output) || scan())
    }

    /// What the file gives besides its images, each with its name: the 4D scan and the spectrum
    /// images, listed after the channels.
    pub(crate) fn extra_outputs(&self, file: u64) -> Vec<(String, String)> {
        self.book.seconds.extras(file).iter().map(|e| (e.0.key.clone(), e.0.name.clone())).collect()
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
        // Until the file has said what it holds, its scan goes by its key.
        Some(self.extra_outputs(k.0).into_iter().find(|e| e.0 == key).map_or(key, |e| e.1))
    }

    /// The view the picture area is in, from what the picture shows.
    pub(crate) fn viewer(&self) -> Viewer {
        self.source.as_ref().and_then(|s| self.asking(s)).map_or(Viewer::Image, |a| a.viewer())
    }

    /// A scan or spectrum image of the file was picked in the channel list: the picture goes to
    /// its line, which is the scan or spectrum image by itself until something reads it. Nothing
    /// is added to the file's graph and nothing is selected. Gives whether the picture went.
    pub(crate) fn pick_output(&mut self, k: (u64, usize), key: &str, names: &[String]) -> bool {
        if !self.book.seconds.extras(k.0).iter().any(|e| e.0.key == key) {
            return false;
        }
        self.know_channels(k.0, names);
        if self.open_list(k).is_none() {
            return false;
        }
        let Some(file) = self.book.recipes.get(&k.0).and_then(file_box) else { return false };
        let out = OutRef::new(file, key);
        // The picture goes to the end of the line from it.
        let prefer = self.line_boxes(k.0);
        let own = self.channel_out(k);
        let Some(r) = self.book.recipes.get_mut(&k.0) else { return false };
        let end = r.graph().end_from(&out, &prefer);
        // The channel on screen's own line needs nothing shown in its place.
        let shown = (Some(&end) != own.as_ref().and_then(|c| r.end_of(c))).then_some(end);
        if r.shown() != shown.as_ref() {
            r.show(shown);
        }
        self.book.looked.insert(k.0, k.1);
        self.deselect();
        self.link.dirty = true;
        true
    }


    /// Puts back a file's whole recipe, as undo had it. What the picture shows stays unless its
    /// box is gone: it goes to what that box read, and so does the selection. A box whose
    /// settings go back is shown by the output it was shown by then (Rebuild undone shows the
    /// maps again, not the rebuilt data).
    pub(crate) fn set_recipe(&mut self, file: u64, mut recipe: Recipe) {
        let Some(now) = self.book.recipes.get(&file) else { return };
        let mut shown = survivor(now, &recipe, now.shown().cloned());
        if let (Some(s), Some(then)) = (shown.as_ref(), recipe.shown()) {
            let changed = now.graph().node(s.node).map(|n| &n.v) != recipe.graph().node(s.node).map(|n| &n.v);
            if then.node == s.node && then.output != s.output && changed {
                shown = Some(then.clone());
            }
        }
        recipe.show(shown);
        let selected = self.pick.selected.filter(|id| *id != super::ORIGINAL).filter(|id| recipe.graph().node(BoxId(*id)).is_none());
        let then = selected.and_then(|id| {
            let node = now.graph().node(BoxId(id))?;
            let What::Box(def) = &node.what else { return None };
            let first = def.outputs(&node.v, &[]).first()?.key.clone();
            survivor(now, &recipe, Some(OutRef { node: BoxId(id), output: first }))
        });
        let gone = self.pick.selection().iter().any(|id| *id != super::ORIGINAL && recipe.graph().node(BoxId(*id)).is_none());
        self.book.recipes.insert(file, recipe);
        if gone {
            match then {
                Some(o) if self.book.recipes[&file].graph().node(o.node).is_some_and(|n| matches!(n.what, What::Box(_))) => self.set_selection(vec![o.node.0]),
                Some(_) => self.set_selection(vec![super::ORIGINAL]),
                None => self.deselect(),
            }
        }
        self.link.dirty = true;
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
#[path = "recipes_tests.rs"]
mod tests;
