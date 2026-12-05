//! Changes to a channel's list of filters, made to its line of boxes in the graph.

use super::*;

impl LayerPanel {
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
    pub(super) fn change_list(&mut self, k: (u64, usize), change: impl FnOnce(&mut Recipe, &OutRef, &OutRef)) {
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
    pub(in super::super::super) fn add_end(&self, k: (u64, usize)) -> Option<OutRef> {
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
    pub(super) fn select_new(&mut self, k: (u64, usize), id: BoxId, leaves: Option<String>, wired: bool) {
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
}
