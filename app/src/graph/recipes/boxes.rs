//! Changes to boxes made on the canvas: settings, moving, copying, pasting and tidying.

use super::*;

impl LayerPanel {
    /// A filter's box anywhere in the file's graph, as a row.
    pub(crate) fn box_row(&self, file: u64, id: u64) -> Option<Row> {
        row_at(self.book.recipes.get(&file)?.graph(), BoxId(id))
    }

    /// The boxes of the list on screen, for choosing at a fork which way the list goes.
    pub(super) fn line_boxes(&self, file: u64) -> Vec<BoxId> {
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
        let below: Vec<BoxId> = r.graph().nodes().iter().filter(|n| n.id != BoxId(id) && n.pos[1] > top[1] && (n.pos[0] - top[0]).abs() < super::super::canvas::BOX_W).map(|n| n.id).collect();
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
}
