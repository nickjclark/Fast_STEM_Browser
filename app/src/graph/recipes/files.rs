//! A file's recipe on disk: loading it, and what is saved with the file's pictures.

use super::*;

impl LayerPanel {
    /// The files a graph is worked out on as the window knows them: this file with its channels
    /// (`info`, `frames`) and what else it holds, and each second file the graph reads.
    pub(super) fn disk_for(&self, file: &FileId, info: &ImageInfo, frames: usize, graph: &Graph) -> OnDisk {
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
    pub(super) fn kind_of_file(&self, file: &FileId, info: &ImageInfo, frames: usize) -> FileKind {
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
            if self.pick.selection().iter().any(|id| *id != super::super::ORIGINAL && r.graph().node(BoxId(*id)).is_none()) {
                self.deselect();
            }
        }
        self.pick.canvas.fit(to.key);
        self.link.dirty = true;
        Ok(carried.parked)
    }

    /// A channel's output of its file's box, from the channel's number. The one place a number
    /// becomes a key. None if the file has no recipe, or the channel no key yet: it has no list.
    pub(in super::super::super) fn channel_out(&self, k: (u64, usize)) -> Option<OutRef> {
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
}
