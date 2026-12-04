//! The Graph face of the Filters section: the canvas for the image on screen, what it is shown of
//! the file's graph, and what was done on it made to that graph.

use std::collections::HashMap;
use std::sync::Arc;

use fsb_engine::graph::{BoxDef, BoxId, Feed, FileSpec, Graph, InRef, OutRef, OutputDef, REMOVED, Runs, Shape, What};
use fsb_engine::filters::Params;
use eframe::egui::{self, Rect};

use super::canvas::{BoxLook, CanvasEvent, CanvasInput, box_size, port_counts};
use super::{OPEN, ORIGINAL};

/// How far right and down a duplicate is put from the boxes it is a copy of.
const DUPLICATE_STEP: f32 = 40.0;
use crate::routing::ArrowsOn;
use crate::App;

/// The output of a box that clicking the box shows: the one the line it is on leaves by (the one a
/// main input reads), else its first.
pub(super) fn leaves_by(g: &Graph, shapes: &[(OutRef, OutputDef, Shape)], id: BoxId) -> Option<OutRef> {
    let outs: Vec<&OutRef> = shapes.iter().map(|s| &s.0).filter(|o| o.node == id && o.output != REMOVED).collect();
    outs.iter().find(|o| g.readers(o).iter().any(|r| g.main_in(r.node) == Some(*r))).or(outs.first()).map(|o| (*o).clone())
}

/// What each input of a box has wired in: the shape of each wire's output (unknown if the output is
/// not among `shapes`) and the wire's own settings.
pub(super) fn feeds_of(g: &Graph, shapes: &[(OutRef, OutputDef, Shape)], id: BoxId, def: &Arc<dyn BoxDef>) -> Vec<Vec<Feed>> {
    def.inputs()
        .iter()
        .map(|i| g.wires_into(InRef { node: id, input: i.key }).iter().map(|w| Feed { shape: shapes.iter().find(|s| s.0 == w.from).map_or(Shape::Unknown(i.kind), |s| s.2.clone()), v: w.v.clone() }).collect())
        .collect()
}

/// Whether two lists of settings are the same by their bits (Auto is NaN, which equals nothing).
fn same_bits(a: &Params, b: &Params) -> bool {
    use fsb_engine::filters::Value;
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| match (x, y) {
            (Value::Num(x), Value::Num(y)) => x.to_bits() == y.to_bits(),
            (Value::Weights(x), Value::Weights(y)) => x.len() == y.len() && x.iter().zip(y).all(|(x, y)| x.to_bits() == y.to_bits()),
            (x, y) => x == y,
        })
}

/// The settings a box placed loose gets when it is first wired: the defaults for what is wired in
/// now (`now`), if its settings `v` are still the defaults for nothing wired in. None if it was
/// wired before (`was` has a wire), its settings were changed, or the defaults are the same.
pub(super) fn settings_on_first_wire(def: &dyn BoxDef, v: &Params, was: &[Vec<Feed>], now: &[Vec<Feed>]) -> Option<Params> {
    if was.iter().any(|w| !w.is_empty()) {
        return None;
    }
    let defaults = |feeds: &[Vec<Feed>]| -> Params { def.params(feeds).into_iter().map(|d| d.default).collect() };
    let loose = defaults(&vec![Vec::new(); was.len()]);
    let fitted = defaults(now);
    (same_bits(&loose, v) && !same_bits(&fitted, v)).then_some(fitted)
}

/// The channel's number if `out` is an output of the file's own box: where its key is among the
/// file's `keys`.
pub(super) fn channel_clicked(g: &Graph, keys: &[String], out: &OutRef) -> Option<usize> {
    g.node(out.node).filter(|n| matches!(n.what, What::File(FileSpec::Follow)))?;
    keys.iter().position(|k| *k == out.output)
}

impl super::LayerPanel {
    /// The image on screen: its file's key and channel, and the file's name.
    pub(crate) fn image_on_screen(&self) -> Option<((u64, usize), String)> {
        let s = self.source.as_ref()?;
        Some(((s.id.0, s.id.1), s.path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())))
    }

    /// The canvas goes to a window of its own, or comes back to the panel. What was being dragged on
    /// it is dropped, and a setting being dragged ends where it is.
    pub(crate) fn set_window(&mut self, open: bool) {
        if self.window_open == open {
            return;
        }
        self.window_open = open;
        self.window_embedded = false;
        self.canvas.drop_drag();
        self.released = true;
    }

    /// A wire is in hand on the canvas: Esc drops it.
    pub(crate) fn wire_in_hand(&self) -> bool {
        self.canvas.wire_in_hand()
    }

    /// Every box selected on the canvas: those selected together, or the one (the file's box when
    /// the Original row is).
    pub(crate) fn boxes_selected(&self) -> Vec<BoxId> {
        if !self.group.is_empty() {
            return self.group.iter().map(|x| BoxId(*x)).collect();
        }
        let mut boxes: Vec<BoxId> = self.selection().into_iter().filter(|x| *x != ORIGINAL).map(BoxId).collect();
        if self.original_selected() {
            if let Some(a) = self.source.as_ref().and_then(|s| self.asking(s)).filter(|a| a.starts_at_own() || a.start_apart) {
                boxes.extend(a.points.first().map(|o| o.node));
            }
        }
        boxes
    }
}

impl App {
    /// Draws the canvas for the image `k` on screen in `rect`, and makes what was done on it to
    /// the file's graph.
    pub(crate) fn layer_graph(&mut self, ui: &mut egui::Ui, k: (u64, usize), rect: Rect) {
        let file = k.0;
        let Some(src) = self.layers.source.clone() else { return };
        let Some(a) = self.layers.asking(&src) else { return };
        let shapes = a.shapes();
        self.lay_out(file, &shapes);
        // What is selected, and the output the picture shows.
        let selection = self.layers.selection();
        let mut selected: Vec<BoxId> = selection.iter().filter(|id| **id != ORIGINAL).map(|id| BoxId(*id)).collect();
        if self.layers.original_selected() && (a.starts_at_own() || a.start_apart) {
            selected.extend(a.points.first().map(|o| o.node));
        }
        let shown = match selection.as_slice() {
            [ORIGINAL] => a.points.first().cloned(),
            [one] => a.points.iter().find(|o| o.node == BoxId(*one)).cloned(),
            _ => None,
        }
        .unwrap_or_else(|| a.lead().clone());
        let also: Vec<BoxId> = self.layers.group().iter().map(|x| BoxId(*x)).filter(|b| !selected.contains(b)).collect();
        let second = self.layers.second.clone();
        let more = self.layers.more.clone();
        let name = src.path.file_name().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        self.layers.canvas_seen = super::frame_nr(ui.ctx());
        // The small pictures the canvas wants: asked for again when they change.
        let wanted = self.layers.small_wanted(&a);
        if wanted != self.layers.small_seen {
            self.layers.small_seen = wanted.clone();
            self.layers.dirty = true;
        }
        let looks = self.box_looks(file, &src, &a, &wanted);
        let map = self.pic.disp.shown(crate::picture::display::Slot::Image);
        let mut canvas = std::mem::take(&mut self.layers.canvas);
        let out = {
            let Some(r) = self.layers.recipes.get(&file) else {
                self.layers.canvas = canvas;
                return;
            };
            // A file box says how its scan is binned.
            let bins = self.layers.scan_bins(&shapes);
            let summary = |id: BoxId| match bins.iter().find(|b| b.0 == id) {
                Some((_, b)) => format!("binned {b} × {b}"),
                None => self.box_summary(file, id, &shapes),
            };
            let input = CanvasInput { pal: &self.pal, file, file_name: &name, graph: r.graph(), shapes: &shapes, selected: &selected, also: &also, second: second.as_ref(), more: &more, shown: Some(&shown), errors: &self.layers.errors, summary: &summary, looks: &looks, map, window: cfg!(target_os = "windows").then_some(self.layers.window_open) };
            canvas.show(ui, &input, rect)
        };
        self.layers.canvas = canvas;
        self.arrow_area(rect, ArrowsOn::Canvas);
        // The settings of the boxes opened out, as their rows in the list have them.
        for o in &out.opened {
            let mut cui = ui.new_child(egui::UiBuilder::new().layer_id(o.layer).max_rect(o.space).id_salt(("settings on box", file, o.id.0)).layout(egui::Layout::top_down(egui::Align::Min)));
            cui.set_clip_rect(o.clip.intersect(o.space));
            if self.open_row(&mut cui, file, o.id.0, 0).is_some() {
                let h = cui.min_rect().height() + 4.0;
                if self.layers.canvas.note_height(file, o.id, h) {
                    ui.ctx().request_repaint();
                }
            }
        }
        if let Some(add) = out.add {
            self.strip_menu(&add, &shapes);
        }
        self.canvas_menu(ui, k, &shapes);
        for event in out.events {
            self.canvas_event(k, &shapes, event);
        }
    }

    /// What the canvas is told of each box's picture: its output and that output's name now, whether
    /// the box is being worked out, and whether it runs on Run and hasn't been.
    fn box_looks(&self, file: u64, src: &std::sync::Arc<super::asking::Source>, a: &super::asking::Asking, wanted: &[(OutRef, usize, u32)]) -> HashMap<BoxId, BoxLook> {
        let Some(g) = self.layers.recipes.get(&file).map(|r| r.graph()) else { return HashMap::new() };
        let picks: Vec<(BoxId, OutRef)> = g
            .nodes()
            .iter()
            .filter(|n| n.size != 0)
            .filter_map(|n| {
                let mine = wanted.iter().map(|w| &w.0).filter(|o| o.node == n.id);
                let out = if matches!(n.what, What::File(_)) { mine.clone().find(|o| a.is_own(o)).or(mine.clone().next()) } else { mine.clone().next() };
                Some((n.id, out?.clone()))
            })
            .collect();
        let outs: Vec<OutRef> = picks.iter().map(|p| p.1.clone()).collect();
        let names = self.layers.names_now(src, &outs);
        let engine = &self.layers.engine;
        let progress = engine.progress();
        picks
            .into_iter()
            .zip(names)
            .map(|((id, out), name)| {
                let node = g.node(id);
                let slow = node.is_some_and(|n| matches!(&n.what, What::Box(def) if def.runs(&n.v) == Runs::OnRun));
                let status = engine.run_status(id);
                let current = self.layers.canvas.name_of(&out) == Some(name);
                let working = if status.is_some_and(|s| s.running) { Some(0.0) } else if !current { progress } else { None };
                (id, BoxLook { out, name, working, not_run: slow && status.is_none(), waiting: status.is_some_and(|s| s.queued) })
            })
            .collect()
    }

    /// A box's settings in a few words, for the tooltip of its title.
    pub(crate) fn box_summary(&self, file: u64, id: BoxId, shapes: &[(OutRef, OutputDef, Shape)]) -> String {
        let Some(g) = self.layers.recipes.get(&file).map(|r| r.graph()) else { return String::new() };
        let Some((node, What::Box(def))) = g.node(id).map(|n| (n, &n.what)) else { return String::new() };
        def.summary(&node.v, &feeds_of(g, shapes, id, def))
    }

    /// Lays the boxes out when nobody has placed one by hand, and what they were laid out for has
    /// changed: the graph, how much of each box is drawn, or what the file's outputs are.
    fn lay_out(&mut self, file: u64, shapes: &[(OutRef, OutputDef, Shape)]) {
        let Some(r) = self.layers.recipes.get(&file).filter(|r| !r.arranged()) else { return };
        let key = (r.stamp(), r.graph().nodes().iter().map(|n| n.size as usize).sum::<usize>(), shapes.len());
        if self.layers.canvas.laid_for(file, key) {
            self.tidy(file, shapes);
        }
    }

    /// Tidy: the boxes in columns, each right of what feeds it.
    fn tidy(&mut self, file: u64, shapes: &[(OutRef, OutputDef, Shape)]) {
        let Some(r) = self.layers.recipes.get(&file) else { return };
        let counts = port_counts(r.graph(), shapes);
        let heights = self.layers.canvas.heights(file);
        self.layers.tidy_boxes(file, &|n| {
            let (inputs, outputs) = counts.get(&n.id).copied().unwrap_or((0, 0));
            let mut size = box_size(n.size.min(1), inputs, outputs);
            if n.size == OPEN {
                size[1] += heights.get(&n.id).copied().unwrap_or(0.0);
            }
            size
        });
    }

    /// Makes what was done on the canvas to the file's graph.
    fn canvas_event(&mut self, k: (u64, usize), shapes: &[(OutRef, OutputDef, Shape)], event: CanvasEvent) {
        let file = k.0;
        // A change to the wires or the boxes leaves the boxes where they are.
        if matches!(event, CanvasEvent::Connect { .. } | CanvasEvent::Disconnect(..) | CanvasEvent::DisconnectOutput(_) | CanvasEvent::Reorder(..) | CanvasEvent::PutOn(..) | CanvasEvent::Delete(_) | CanvasEvent::Paste(_) | CanvasEvent::Duplicate) {
            if let Some(r) = self.layers.recipes.get_mut(&file) {
                r.keep_arranged();
            }
        }
        match event {
            CanvasEvent::Box(id) => {
                self.layers.unpick();
                let out = self.box_output(k, shapes, id);
                self.look_at_output(file, out);
            }
            CanvasEvent::SecondBox(id) => {
                if let Some(out) = self.box_output(k, shapes, id) {
                    self.layers.pick_second(out);
                }
            }
            CanvasEvent::SecondOutput(out) => self.layers.pick_second(out),
            CanvasEvent::AddCompare => self.layers.add_compare(k),
            CanvasEvent::FindFile(id) => {
                let is_file = self.layers.recipes.get(&file).and_then(|r| r.graph().node(id)).is_some_and(|n| matches!(n.what, What::File(_)));
                if is_file {
                    let ctx = self.ctx.clone();
                    self.layers.find_file_from_dialog(&ctx, file, id);
                } else {
                    self.n2v.boxes.ask_for_file(file, id.0);
                }
            }
            CanvasEvent::Output(out) => {
                self.layers.unpick();
                let g = self.layers.recipes.get(&file).map(|r| r.graph());
                match g.and_then(|g| channel_clicked(g, self.layers.channel_keys(file), &out)) {
                    // A channel of the file's box: the same as picking it in the channel picker.
                    Some(ch) => {
                        self.set_channel(ch);
                        self.layers.dirty = true;
                    }
                    None => self.look_at_output(file, Some(out)),
                }
            }
            CanvasEvent::Moved(id, pos) => self.layers.move_box(file, id.0, pos),
            CanvasEvent::MovedAll(to) => self.layers.move_boxes(file, &to.iter().map(|(id, pos)| (id.0, *pos)).collect::<Vec<_>>()),
            CanvasEvent::AddBox(id) => {
                let mut all = self.layers.boxes_selected();
                let added = match all.iter().position(|b| *b == id) {
                    Some(i) => {
                        all.remove(i);
                        false
                    }
                    None => {
                        all.push(id);
                        true
                    }
                };
                let lead = if added { Some(id) } else { all.last().copied() };
                self.select_together(k, shapes, all, lead);
            }
            CanvasEvent::Boxes(all) => {
                let is_file = |b: &BoxId| self.layers.recipes.get(&file).and_then(|r| r.graph().node(*b)).is_some_and(|n| matches!(n.what, What::File(_)));
                let lead = all.iter().rev().find(|b| !is_file(b)).or(all.last()).copied();
                self.select_together(k, shapes, all, lead);
            }
            CanvasEvent::Copy => {
                let ids = self.layers.boxes_selected();
                self.layers.copy_boxes(file, &ids);
            }
            CanvasEvent::Paste(at) => {
                if let Some(clip) = self.layers.clip.clone() {
                    let at = at.unwrap_or_else(|| [clip.corner()[0] + DUPLICATE_STEP, clip.corner()[1] + DUPLICATE_STEP]);
                    self.paste_boxes(file, &clip, at);
                }
            }
            CanvasEvent::Duplicate => {
                let ids = self.layers.boxes_selected();
                if let Some(clip) = self.layers.recipes.get(&file).map(|r| r.graph().copy_of(&ids)).filter(|c| !c.is_empty()) {
                    let corner = clip.corner();
                    self.paste_boxes(file, &clip, [corner[0] + DUPLICATE_STEP, corner[1] + DUPLICATE_STEP]);
                }
            }
            CanvasEvent::Size(id, size) => self.layers.set_box_size(file, id.0, size),
            // Boxes the user has placed stay in their columns; boxes the window placed are laid out again.
            CanvasEvent::Grew(id, by) => {
                if self.layers.arranged(file) {
                    self.layers.shift_below(file, id.0, by);
                } else {
                    self.tidy(file, shapes);
                }
            }
            CanvasEvent::Switch(id, on) => {
                self.layers.switch_box(file, id.0, on);
                self.layers.dirty = true;
            }
            CanvasEvent::Delete(id) => {
                self.layers.unpick_node(id.0);
                self.layers.remove_box(file, id.0);
                let left: Vec<u64> = self.layers.selection().into_iter().filter(|x| *x != id.0).collect();
                self.layers.set_selection(left);
                self.layers.dirty = true;
            }
            CanvasEvent::Window => {
                if self.layers.window_open {
                    self.dock_canvas();
                } else {
                    self.apply_layout(crate::layout::Layout::GraphWindow);
                }
            }
            CanvasEvent::Tidy => {
                self.tidy(file, shapes);
                self.layers.canvas.fit(file);
            }
            CanvasEvent::Connect { from, kind, to, was } => {
                let before = self.feeds_before(file, to.node, shapes);
                self.edit_wires(file, |g| {
                    // The wire is made only if the graph takes it, so that a wire moved is never just cut.
                    if g.can_connect(&from, kind, to).is_ok() {
                        if let Some((old, place)) = was {
                            g.disconnect(old, place);
                        }
                        let _ = g.connect(from, kind, to);
                    }
                });
                self.fit_first_wire(file, to.node, before, shapes);
            }
            CanvasEvent::PutOn(id, to, place) => {
                let before = self.feeds_before(file, id, shapes);
                self.edit_wires(file, |g| drop(g.put_on(to, place, id)));
                self.fit_first_wire(file, id, before, shapes);
                let shows = self.layers.recipes.get(&file).and_then(|r| r.graph().node(id)).and_then(|n| match &n.what {
                    What::Box(def) => Some(OutRef { node: id, output: def.leaves_by(&n.v) }),
                    What::File(_) => None,
                });
                self.look_at_output(file, shows);
            }
            CanvasEvent::Disconnect(to, place) => self.edit_wires(file, |g| g.disconnect(to, place)),
            CanvasEvent::DisconnectOutput(from) => self.edit_wires(file, |g| g.disconnect_from(&from)),
            CanvasEvent::Reorder(to, place, new) => self.edit_wires(file, |g| g.reorder(to, place, new)),
        }
    }

    /// These boxes are selected together, the picture on `lead`, the one clicked last. One alone is
    /// a plain click on it, none leave nothing selected.
    fn select_together(&mut self, k: (u64, usize), shapes: &[(OutRef, OutputDef, Shape)], all: Vec<BoxId>, lead: Option<BoxId>) {
        self.layers.unpick();
        match (all.as_slice(), lead) {
            ([], _) | (_, None) => self.layers.deselect(),
            ([one], _) => {
                let out = self.box_output(k, shapes, *one);
                self.look_at_output(k.0, out);
            }
            (_, Some(lead)) => {
                let out = self.box_output(k, shapes, lead);
                self.look_at_output(k.0, out);
                self.layers.set_group(all.iter().map(|b| b.0).collect());
            }
        }
    }

    /// Pastes boxes in the file's graph with their top left at `at`, selects them (the picture on
    /// the last) and works the file out again.
    fn paste_boxes(&mut self, file: u64, clip: &fsb_engine::graph::Clip, at: [f32; 2]) {
        let made = self.layers.paste_boxes(file, clip, at);
        let Some(g) = self.layers.recipes.get(&file).map(|r| r.graph()) else { return };
        let Some(lead) = made.last().and_then(|id| g.node(*id).map(|n| (id, n))).and_then(|(id, n)| match &n.what {
            What::Box(def) => Some(OutRef { node: *id, output: def.leaves_by(&n.v) }),
            What::File(_) => None,
        }) else {
            return;
        };
        self.layers.unpick();
        self.look_at_output(file, Some(lead));
        self.layers.set_group(made.iter().map(|b| b.0).collect());
    }

    /// The output a click on a box shows: its file's channel on screen, or the output its line
    /// leaves by.
    fn box_output(&self, k: (u64, usize), shapes: &[(OutRef, OutputDef, Shape)], id: BoxId) -> Option<OutRef> {
        let file = k.0;
        match self.layers.recipes.get(&file).and_then(|r| r.graph().node(id)).map(|n| matches!(n.what, What::File(_))) {
            Some(true) => self.layers.channel_out(k),
            Some(false) => self.layers.recipes.get(&file).and_then(|r| leaves_by(r.graph(), shapes, id)),
            None => None,
        }
    }

    /// What is wired into each input of a box before a change, if it has no wire at all.
    fn feeds_before(&self, file: u64, id: BoxId, shapes: &[(OutRef, OutputDef, Shape)]) -> Option<Vec<Vec<Feed>>> {
        let g = self.layers.recipes.get(&file)?.graph();
        let Some(What::Box(def)) = g.node(id).map(|n| &n.what) else { return None };
        Some(feeds_of(g, shapes, id, def)).filter(|f| f.iter().all(|w| w.is_empty()))
    }

    /// A box that had no wire and has one now, if its settings are still those of a box placed
    /// loose, gets the defaults for what is wired in ([`settings_on_first_wire`]).
    fn fit_first_wire(&mut self, file: u64, id: BoxId, before: Option<Vec<Vec<Feed>>>, shapes: &[(OutRef, OutputDef, Shape)]) {
        let Some(was) = before else { return };
        let Some(g) = self.layers.recipes.get(&file).map(|r| r.graph()) else { return };
        let Some((node, What::Box(def))) = g.node(id).map(|n| (n, &n.what)) else { return };
        let now = feeds_of(g, shapes, id, def);
        if let Some(fitted) = settings_on_first_wire(def.as_ref(), &node.v, &was, &now) {
            self.layers.set_box(file, id.0, fitted);
            self.layers.dirty = true;
        }
    }

    /// Makes a change to the wires of the file's graph: the channels' ends settle where their
    /// branches now end, and the filters are worked out again.
    fn edit_wires(&mut self, file: u64, change: impl FnOnce(&mut Graph)) {
        let Some(r) = self.layers.recipes.get_mut(&file) else { return };
        r.edit(change);
        r.settle_ends();
        self.layers.dirty = true;
    }

    /// The picture shows what `out` leads to, and its box is selected.
    fn look_at_output(&mut self, file: u64, out: Option<OutRef>) {
        let Some(out) = out else { return };
        self.layers.look_at(file, Some(out));
        self.layers.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::super::canvas::sample::{sample, shapes_of};
    use super::*;
    use fsb_engine::graph::FilterBox;
    use fsb_engine::filters::{ImageInfo, Layer, Registry};

    #[test]
    fn a_box_placed_loose_gets_the_defaults_for_its_image_when_first_wired_if_its_settings_are_still_the_loose_ones() {
        let info = ImageInfo { w: 512, h: 384, scale: Some(0.05), unit: "nm".into(), ..Default::default() };
        let image = Shape::Image { info: info.clone(), frames: 1, values: fsb_engine::graph::Values::counts() };
        let wired = vec![vec![Feed { shape: image, v: Vec::new() }]];
        let loose = vec![Vec::new()];
        // A filter whose defaults depend on the image (a size in nanometres, say).
        let mut tried = 0;
        for f in Registry::builtin().filters {
            let def = FilterBox(f);
            let defaults = |feeds: &[Vec<Feed>]| -> Params { def.params(feeds).into_iter().map(|d| d.default).collect() };
            let (nothing, fitted) = (defaults(&loose), defaults(&wired));
            if format!("{nothing:?}") == format!("{fitted:?}") {
                continue;
            }
            tried += 1;
            // Still the loose defaults: the image's.
            assert_eq!(settings_on_first_wire(&def, &nothing, &loose, &wired).map(|p| format!("{p:?}")), Some(format!("{fitted:?}")), "{}", def.id());
            // Changed since: left alone. Already the image's: nothing to do. Wired before: left alone.
            let mut changed = nothing.clone();
            changed[0] = if let fsb_engine::filters::Value::Choice(c) = changed[0] { fsb_engine::filters::Value::Choice(c + 1) } else { fsb_engine::filters::Value::Num(changed[0].num() + 1.0) };
            assert!(settings_on_first_wire(&def, &changed, &loose, &wired).is_none() || format!("{changed:?}") == format!("{fitted:?}"), "{}", def.id());
            assert!(settings_on_first_wire(&def, &fitted, &loose, &wired).is_none(), "{}", def.id());
            assert!(settings_on_first_wire(&def, &nothing, &wired, &wired).is_none(), "{}", def.id());
        }
        assert!(tried > 0, "some filter has defaults that depend on the image");
    }

    #[test]
    fn clicking_a_channel_on_the_file_s_box_picks_that_channel_and_a_filter_s_output_does_not() {
        let s = sample();
        let keys: Vec<String> = ["HAADF", "BF"].iter().map(|k| k.to_string()).collect();
        assert_eq!(channel_clicked(&s.graph, &keys, &OutRef::new(s.file, "HAADF")), Some(0));
        assert_eq!(channel_clicked(&s.graph, &keys, &OutRef::new(s.file, "BF")), Some(1));
        assert_eq!(channel_clicked(&s.graph, &keys, &OutRef::new(s.file, "DF")), None);
        assert_eq!(channel_clicked(&s.graph, &keys, &OutRef::new(s.gaussian, "result")), None);
    }

    #[test]
    fn clicking_a_box_shows_the_output_its_line_leaves_by() {
        let mut s = sample();
        let info = ImageInfo { w: 64, h: 48, scale: Some(0.5), unit: "nm".into(), ..Default::default() };
        let reg = Registry::builtin();
        // The FFT filter has Low, Band and High as well as its result; a Gaussian reads High.
        let (fft, gaussian) = (Layer::new(reg.get("fft").unwrap(), &info), Layer::new(reg.get("gaussian").unwrap(), &info));
        let (fft_id, gaussian_id) = (BoxId(fft.id), BoxId(gaussian.id));
        s.graph.add_chain(OutRef::new(s.file, "BF"), &[fft]);
        s.graph.add_chain(OutRef::new(fft_id, "high"), &[gaussian]);
        let shapes = shapes_of(&s.graph);
        let at = |id: BoxId| leaves_by(&s.graph, &shapes, id);
        // A box read by the next one in its line: the output that one reads.
        assert_eq!(at(fft_id), Some(OutRef::new(fft_id, "high")));
        assert_eq!(at(s.gaussian), Some(OutRef::new(s.gaussian, "result")));
        // A box nothing reads, its first output; one that isn't there, none.
        assert_eq!(at(gaussian_id), Some(OutRef::new(gaussian_id, "result")));
        assert_eq!(at(s.wiener), Some(OutRef::new(s.wiener, "result")));
        assert_eq!(at(BoxId(0)), None);
        // The Removed output a box has is never the one.
        assert!(shapes.iter().any(|x| x.0.node == s.wiener && x.0.output == REMOVED) || at(s.wiener).is_some_and(|o| o.output != REMOVED));
    }
}
