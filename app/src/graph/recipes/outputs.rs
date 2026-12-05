//! Which output the viewer shows, and switching between the canvas and the list.

use super::*;

impl LayerPanel {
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
            self.set_selection(vec![super::super::ORIGINAL]);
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
    pub(in super::super::super) fn is_extra(&self, file: u64, o: &OutRef) -> bool {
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
        let selected = self.pick.selected.filter(|id| *id != super::super::ORIGINAL).filter(|id| recipe.graph().node(BoxId(*id)).is_none());
        let then = selected.and_then(|id| {
            let node = now.graph().node(BoxId(id))?;
            let What::Box(def) = &node.what else { return None };
            let first = def.outputs(&node.v, &[]).first()?.key.clone();
            survivor(now, &recipe, Some(OutRef { node: BoxId(id), output: first }))
        });
        let gone = self.pick.selection().iter().any(|id| *id != super::super::ORIGINAL && recipe.graph().node(BoxId(*id)).is_none());
        self.book.recipes.insert(file, recipe);
        if gone {
            match then {
                Some(o) if self.book.recipes[&file].graph().node(o.node).is_some_and(|n| matches!(n.what, What::Box(_))) => self.set_selection(vec![o.node.0]),
                Some(_) => self.set_selection(vec![super::super::ORIGINAL]),
                None => self.deselect(),
            }
        }
        self.link.dirty = true;
    }
}
