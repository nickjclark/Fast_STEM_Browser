//! A file's recipe: its graph, its ends and the rows of its list.

use super::*;

impl Recipe {
    /// A graph with nothing looked at in it yet.
    pub fn new(graph: Graph) -> Recipe {
        let mut r = Recipe { graph, ..Default::default() };
        r.touch();
        r
    }
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    /// A number that every change to the recipe replaces with one no recipe has had. Two recipes
    /// with the same number are the same, one a `clone` of the other, so what was read from a
    /// recipe (a channel's list) stands for as long as the number does.
    pub fn stamp(&self) -> u64 {
        self.stamp
    }
    pub(in super::super) fn touch(&mut self) {
        self.stamp = NEXT_STAMP.fetch_add(1, Ordering::Relaxed);
    }
    /// Every other change to the graph goes through here.
    pub fn edit<R>(&mut self, change: impl FnOnce(&mut Graph) -> R) -> R {
        self.touch();
        change(&mut self.graph)
    }
    /// Gives a box another definition, as one change ([`Graph::set_def`]).
    pub fn set_def(&mut self, node: BoxId, def: Arc<dyn BoxDef>) {
        self.edit(|g| g.set_def(node, def));
    }
    /// A change to where boxes are or how much of them is drawn. It leaves the stamp alone: a
    /// place on the canvas changes no list and no result. A box moved makes the recipe
    /// [`arranged`](Recipe::arranged).
    pub fn arrange(&mut self, change: impl FnOnce(&mut Graph)) {
        let before: Vec<[f32; 2]> = self.graph.nodes.iter().map(|n| n.pos).collect();
        change(&mut self.graph);
        let after: Vec<[f32; 2]> = self.graph.nodes.iter().map(|n| n.pos).collect();
        self.arranged |= before != after;
    }
    /// Lays the boxes out ([`Graph::tidy`]) without making the recipe arranged, for the window's
    /// own tidying.
    pub fn tidy(&mut self, size: &dyn Fn(&Node) -> [f32; 2]) {
        self.graph.tidy(size);
    }
    /// Whether a box has been moved by hand.
    pub fn arranged(&self) -> bool {
        self.arranged
    }
    /// Makes the recipe arranged: the boxes stay where they are, as when one has been moved.
    pub fn keep_arranged(&mut self) {
        self.arranged = true;
    }

    /// After a change made on the canvas: a channel's end is where the branch it was on now ends,
    /// so a box wired after the last one becomes the end, as a row added in the list does; an end
    /// whose list no longer starts at its channel goes back to where the channel's branch ends.
    /// The picture follows an end that moves.
    pub fn settle_ends(&mut self) {
        let g = &self.graph;
        let mut moved: Vec<(OutRef, OutRef)> = Vec::new();
        // A channel of the file that has a box wired from it and no end yet gets one where its branch ends.
        let mut fresh: Vec<End> = Vec::new();
        for w in g.wires() {
            let from_file = g.node(w.from.node).is_some_and(|n| matches!(n.what, What::File(FileSpec::Follow)));
            if from_file && !self.ends.iter().chain(&fresh).any(|e| e.channel == w.from) {
                fresh.push(End { channel: w.from.clone(), out: g.end_from(&w.from, &[]) });
            }
        }
        let mut ends: Vec<End> = self
            .ends
            .iter()
            .map(|e| {
                let route = g.route(&e.out);
                let prefer: Vec<BoxId> = route.rows.iter().map(|r| r.node).collect();
                let out = if route.start.as_ref() == Some(&e.channel) { g.end_from(&e.out, &prefer) } else { g.end_from(&e.channel, &prefer) };
                if out != e.out {
                    moved.push((e.out.clone(), out.clone()));
                }
                End { channel: e.channel.clone(), out }
            })
            .collect();
        if moved.is_empty() && fresh.is_empty() {
            return;
        }
        self.touch();
        ends.extend(fresh);
        self.ends = ends;
        if let Some(shown) = &self.shown {
            if let Some((_, new)) = moved.iter().find(|(old, _)| old == shown) {
                self.shown = Some(new.clone());
            }
        }
    }

    /// Whether the recipe is more than lines: lines are what the Filters list can hold, one line
    /// from each channel of the following file, through boxes that each have an input a list
    /// follows. A branch, a box that joins, a second file, a wire from another channel or a box
    /// with nothing wired in makes it a graph.
    pub fn is_graph(&self) -> bool {
        let g = &self.graph;
        if g.nodes.iter().filter(|n| matches!(n.what, What::File(_))).count() > 1 {
            return true;
        }
        for n in &g.nodes {
            match &n.what {
                What::File(FileSpec::Follow) => {}
                What::File(FileSpec::Fixed(_)) => return true,
                What::Box(_) => {
                    let Some((main, _)) = g.main_of(n.id) else { return true };
                    if g.places(main).is_empty() {
                        return true;
                    }
                }
            }
        }
        let mut read = HashSet::new();
        for (i, w) in g.wires.iter().enumerate() {
            let Some(to) = g.node(w.to.node) else { return true };
            if g.is_main_wire(i) {
                // A box is read by main inputs once; so is each channel of a file.
                let from_file = matches!(g.node(w.from.node).map(|n| &n.what), Some(What::File(_)));
                if !read.insert(if from_file { (w.from.node, w.from.output.clone()) } else { (w.from.node, String::new()) }) {
                    return true;
                }
            } else {
                // A side wire comes from the line its box is on, or from where that line starts.
                let route = g.route(&OutRef { node: to.id, output: String::new() });
                let above = route.rows.iter().any(|r| r.node == w.from.node && r.node != to.id);
                if !above && route.start.as_ref() != Some(&w.from) {
                    return true;
                }
            }
        }
        false
    }

    /// Adds a box that reads a line, by the Add menu's rule. `src` is the nearest output on the
    /// line, back from its end, of the kind the box's followed input takes.
    /// After the line's end: wired after it, and the new end. Else, if the box's first output is
    /// the kind of `src`: put on the wire that leaves `src` along the line. Else wired to `src`
    /// as a second reader, and shown. With no `src` the box is added with no wire. A box with no
    /// main input (Mix, Maths) is wired by its first input from the nearest output of that
    /// input's kind, as a second reader, and shown.
    pub fn add_reading(&mut self, line_end: &OutRef, node: Node, shapes: &[(OutRef, OutputDef, Shape)]) -> Added {
        let g = &self.graph;
        let id = node.id;
        let What::Box(def) = &node.what else { return Added::Unwired };
        let inputs = def.inputs();
        let joins = def.follows().is_none();
        let follows = def.follows().and_then(|f| inputs.get(f)).or_else(|| inputs.first());
        let first = def.outputs(&node.v, &vec![Vec::new(); inputs.len()]).into_iter().next();
        let src = follows.and_then(|f| g.nearest(line_end, f.kind, shapes).map(|s| (s, f.clone())));
        let Some((src, follows)) = src else {
            self.edit(|g| g.add(node));
            return Added::Unwired;
        };
        let to = InRef { node: id, input: follows.key };
        if src == *line_end && !joins {
            let ok = self.edit(|g| {
                g.add(node);
                g.connect(src.clone(), follows.kind, to).is_ok()
            });
            if ok {
                if let Some(first) = first {
                    let new_end = OutRef { node: id, output: first.key };
                    for e in self.ends.iter_mut().filter(|e| e.out == *line_end) {
                        e.out = new_end.clone();
                    }
                    if self.shown.as_ref() == Some(line_end) {
                        self.shown = Some(new_end);
                    }
                }
            }
            return Added::After;
        }
        if !joins && first.as_ref().is_some_and(|f| f.kind == follows.kind) {
            // The row that reads `src` along the line, by the input its list follows.
            let route = g.route(line_end);
            let after = if route.start.as_ref() == Some(&src) { Some(0) } else { route.rows.iter().position(|r| r.node == src.node && r.leaves_by == src.output).map(|k| k + 1) };
            if let Some((into, _)) = after.and_then(|k| route.rows.get(k)).and_then(|r| g.main_of(r.node)) {
                if self.edit(|g| g.insert_on(into, 0, node.clone())).is_ok() {
                    return Added::Between;
                }
            }
        }
        let shown = first.map(|f| OutRef { node: id, output: f.key });
        self.edit(|g| {
            g.add(node);
            let _ = g.connect(src, follows.kind, to);
        });
        if shown.is_some() {
            self.show(shown);
        }
        Added::Reader
    }

    pub fn ends(&self) -> &[End] {
        &self.ends
    }
    /// Where a channel's list ends, if it has one.
    pub fn end_of(&self, channel: &OutRef) -> Option<&OutRef> {
        self.ends.iter().find(|e| e.channel == *channel).map(|e| &e.out)
    }
    /// Sets where a channel's list ends.
    pub fn set_end(&mut self, channel: OutRef, out: OutRef) {
        self.touch();
        match self.ends.iter_mut().find(|e| e.channel == channel) {
            Some(e) => e.out = out,
            None => self.ends.push(End { channel, out }),
        }
    }
    pub fn shown(&self) -> Option<&OutRef> {
        self.shown.as_ref()
    }
    /// What the picture shows when that is not a channel's end, or None for a channel's end.
    pub fn show(&mut self, shown: Option<OutRef>) {
        self.touch();
        self.shown = shown;
    }

    /// Moves a row of a list to another place in it ([`Graph::move_row`]). When the last row
    /// changes, the channel's end and the picture move to the new last row with it.
    pub fn move_row(&mut self, end: &OutRef, row: usize, to: usize) -> Vec<Wire> {
        self.touch();
        let before = self.graph.route(end);
        let removed = self.graph.move_row(end, row, to);
        let n = before.rows.len();
        if row < n {
            let mut order: Vec<&Row> = before.rows.iter().collect();
            let moved = order.remove(row);
            order.insert(to.min(n - 1), moved);
            let new_end = OutRef { node: order[n - 1].node, output: order[n - 1].leaves_by.clone() };
            // The rows are in the new order only if the move was made.
            let made = self.graph.route(&new_end).rows.iter().map(|r| r.node).eq(order.iter().map(|r| r.node));
            if made && new_end != *end {
                for e in self.ends.iter_mut().filter(|e| e.out == *end) {
                    e.out = new_end.clone();
                }
                if self.shown.as_ref() == Some(end) {
                    self.shown = Some(new_end);
                }
            }
        }
        removed
    }

    /// Removes a box. An end or a picture on it moves to what the box read, or is dropped.
    pub fn remove(&mut self, node: BoxId) {
        self.touch();
        let g = &self.graph;
        self.ends = self.ends.iter().filter_map(|e| Some(End { channel: g.without(node, &e.channel)?, out: g.without(node, &e.out)? })).collect();
        self.shown = self.shown.take().and_then(|o| g.without(node, &o));
        self.fitted.retain(|f| f.0 != node);
        self.graph.remove(node);
    }

    /// A copy with new numbers for its boxes (for the next file), ends and picture included.
    pub fn copied(&self) -> Recipe {
        self.copied_by().0
    }

    /// [`Recipe::copied`], with the new number of each box by its old one.
    pub(in super::super) fn copied_by(&self) -> (Recipe, HashMap<BoxId, BoxId>) {
        let ids: HashMap<BoxId, BoxId> = self.graph.nodes.iter().map(|n| (n.id, BoxId::fresh())).collect();
        let id = |old: BoxId| ids.get(&old).copied().unwrap_or(old);
        let out = |o: &OutRef| OutRef { node: id(o.node), output: o.output.clone() };
        let copy = Recipe {
            graph: Graph {
                nodes: self.graph.nodes.iter().map(|n| Node { id: id(n.id), ..n.clone() }).collect(),
                wires: self.graph.wires.iter().map(|w| Wire { from: out(&w.from), to: InRef { node: id(w.to.node), input: w.to.input }, v: w.v.clone() }).collect(),
            },
            ends: self.ends.iter().map(|e| End { channel: out(&e.channel), out: out(&e.out) }).collect(),
            shown: self.shown.as_ref().map(out),
            fitted: self.fitted.iter().map(|f| (id(f.0), f.1.clone())).collect(),
            arranged: self.arranged,
            made_on: None,
            stamp: NEXT_STAMP.fetch_add(1, Ordering::Relaxed),
        };
        (copy, ids)
    }

    /// A number that is the same for two recipes with the same boxes, settings, wires, ends and
    /// picture, whatever their boxes' numbers and places on the canvas: for undo and Keep filters
    /// to know whether anything changed.
    pub fn fingerprint(&self) -> u64 {
        self.print(true)
    }

    /// [`Recipe::fingerprint`] with what the picture shows left out: looking at another box
    /// changes no filter, so it is no step of undo.
    pub fn fingerprint_of_work(&self) -> u64 {
        self.print(false)
    }

    pub(in super::super) fn print(&self, with_shown: bool) -> u64 {
        let g = &self.graph;
        let mut memo = HashMap::new();
        // Each node with everything behind it, which takes in every wire; then the ends.
        let mut nodes: Vec<u64> = g.nodes.iter().map(|n| g.fp_node(n.id, &mut memo)).collect();
        nodes.sort_unstable();
        let mut ends: Vec<(u64, u64)> = self.ends.iter().map(|e| (g.fp_out(&e.channel, &mut memo), g.fp_out(&e.out, &mut memo))).collect();
        ends.sort_unstable();
        let shown = self.shown.as_ref().filter(|_| with_shown).map(|o| g.fp_out(o, &mut memo));
        let mut s = DefaultHasher::new();
        (nodes, ends, shown).hash(&mut s);
        s.finish()
    }

    /// One list copied onto another output (a change of channel that keeps the filters), and
    /// made that channel's end. A side wire from a row of the list, or from what the list started
    /// from, goes to the copy; one from anywhere else stays on what it read.
    pub fn copy_route(&mut self, end: &OutRef, onto: OutRef) -> OutRef {
        let g = &self.graph;
        let route = g.route(end);
        let ids: HashMap<BoxId, BoxId> = route.rows.iter().map(|r| (r.node, BoxId::fresh())).collect();
        let out = |o: &OutRef| match ids.get(&o.node) {
            Some(id) => OutRef { node: *id, output: o.output.clone() },
            None if route.start.as_ref() == Some(o) => onto.clone(),
            None => o.clone(),
        };
        let mut nodes = Vec::new();
        let mut wires = Vec::new();
        for r in &route.rows {
            let Some(n) = g.node(r.node) else { continue };
            nodes.push(Node { id: ids[&r.node], pos: [n.pos[0], n.pos[1] + COPY_STEP], ..n.clone() });
            wires.extend(g.wires.iter().filter(|w| w.to.node == r.node).map(|w| Wire { from: out(&w.from), to: InRef { node: ids[&r.node], input: w.to.input }, v: w.v.clone() }));
        }
        // A list that started from nothing starts from the output all the same.
        if let (None, Some((main, _))) = (&route.start, route.rows.first().and_then(|r| g.main_of(r.node))) {
            let v = g.input_of(main).map_or_else(Vec::new, |i| defaults(&i.per_wire));
            wires.push(Wire { from: onto.clone(), to: InRef { node: ids[&main.node], input: main.input }, v });
        }
        let new_end = route.rows.last().map_or_else(|| onto.clone(), |r| OutRef { node: ids[&r.node], output: r.leaves_by.clone() });
        self.graph.nodes.extend(nodes);
        self.graph.wires.extend(wires);
        self.set_end(onto, new_end.clone());
        new_end
    }

    /// Pastes boxes copied with [`Graph::copy_of`], new numbers for each, the top left of them at
    /// `at` on the canvas. A wire between two of them is remade between the new two. A wire that
    /// came in from outside is remade if what it read is in this graph (the same box, or the same
    /// file box), or, if it read a channel of a file, from the channel of that name (one of
    /// `channels`) of this graph's following file; otherwise it is dropped. Gives the new
    /// numbers, in the order the boxes were copied.
    pub fn paste(&mut self, clip: &Clip, at: [f32; 2], channels: &[String]) -> Vec<BoxId> {
        if clip.nodes.is_empty() {
            return Vec::new();
        }
        self.touch();
        let corner = clip.corner();
        let ids: HashMap<BoxId, BoxId> = clip.nodes.iter().map(|n| (n.id, BoxId::fresh())).collect();
        let follow = self.graph.nodes.iter().find(|n| matches!(n.what, What::File(FileSpec::Follow))).map(|n| n.id);
        for n in &clip.nodes {
            self.graph.nodes.push(Node { id: ids[&n.id], pos: [n.pos[0] - corner[0] + at[0], n.pos[1] - corner[1] + at[1]], size: n.size.min(1), ..n.clone() });
        }
        for w in &clip.inside {
            self.graph.wires.push(Wire { from: OutRef { node: ids[&w.from.node], output: w.from.output.clone() }, to: InRef { node: ids[&w.to.node], input: w.to.input }, v: w.v.clone() });
        }
        for i in &clip.incoming {
            let from = if self.graph.node(i.wire.from.node).is_some() {
                Some(i.wire.from.clone())
            } else if i.from_file && channels.contains(&i.wire.from.output) {
                follow.map(|f| OutRef { node: f, output: i.wire.from.output.clone() })
            } else {
                None
            };
            if let Some(from) = from {
                self.graph.wires.push(Wire { from, to: InRef { node: ids[&i.wire.to.node], input: i.wire.to.input }, v: i.wire.v.clone() });
            }
        }
        clip.nodes.iter().map(|n| ids[&n.id]).collect()
    }

    /// On a new file. A wire or an end on a channel the new file has under the same name stays;
    /// otherwise it goes to the channel in the same place; if there is none it is left broken
    /// (a wire) or dropped (an end). Gives the wires left broken. Nothing that changes nothing
    /// is a change to the recipe.
    ///
    /// A channel's place is its place in the file the recipe was fitted to before, so a recipe
    /// is fitted to its first file too. Two ends brought to one channel: the one there by name
    /// stays. A file whose outputs aren't known yet changes nothing.
    pub fn refit(&mut self, files: &dyn Files, following: Option<&FileId>) -> Vec<Wire> {
        let state = |r: &Recipe| (r.graph.wires.iter().map(|w| w.from.clone()).collect::<Vec<_>>(), r.ends.iter().map(|e| (e.channel.clone(), e.out.clone())).collect::<Vec<_>>(), r.shown.clone(), r.fitted.clone());
        let before = state(self);
        let mut broken = Vec::new();
        let boxes: Vec<(BoxId, FileSpec)> = self.graph.nodes.iter().filter_map(|n| if let What::File(f) = &n.what { Some((n.id, f.clone())) } else { None }).collect();
        for (id, spec) in boxes {
            let file = match &spec {
                FileSpec::Follow => following,
                FileSpec::Fixed(f) => Some(f),
            };
            let new: Vec<String> = file.map_or_else(Vec::new, |f| files.outputs(f).into_iter().map(|o| o.0.key).collect());
            if new.is_empty() {
                continue;
            }
            let old = self.fitted.iter().find(|f| f.0 == id).map_or_else(Vec::new, |f| f.1.clone());
            let named = |o: &OutRef| o.node != id || new.contains(&o.output);
            let fit = |o: &OutRef| -> Option<OutRef> {
                if named(o) {
                    return Some(o.clone());
                }
                let place = old.iter().position(|k| *k == o.output)?;
                Some(OutRef { node: id, output: new.get(place)?.clone() })
            };
            for w in self.graph.wires.iter_mut().filter(|w| w.from.node == id) {
                match fit(&w.from) {
                    Some(from) => w.from = from,
                    None => broken.push(w.clone()),
                }
            }
            let mut taken: HashSet<OutRef> = self.ends.iter().filter(|e| named(&e.channel)).map(|e| e.channel.clone()).collect();
            let mut ends = Vec::new();
            for e in &self.ends {
                let (Some(channel), Some(out)) = (fit(&e.channel), fit(&e.out)) else { continue };
                if named(&e.channel) || taken.insert(channel.clone()) {
                    ends.push(End { channel, out });
                }
            }
            self.ends = ends;
            self.shown = self.shown.take().and_then(|o| fit(&o));
            self.fitted.retain(|f| f.0 != id);
            self.fitted.push((id, new));
        }
        if state(self) != before {
            self.touch();
        }
        broken
    }
}
