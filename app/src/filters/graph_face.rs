//! The Graph face of the Filters section: the canvas for the image on screen, what it is shown of
//! the file's graph, and what was done on it made to that graph.

use std::collections::HashMap;

use fsb_engine::graph::{BoxId, Feed, Graph, InRef, OutRef, OutputDef, REMOVED, Runs, Shape, What};
use eframe::egui::{self, Rect};

use super::canvas::{BoxLook, CanvasEvent, CanvasInput, box_size, port_counts};
use super::ORIGINAL;
use crate::routing::ArrowsOn;
use crate::App;

/// The output of a box that clicking the box shows: the one the line it is on leaves by (the one a
/// main input reads), else its first.
pub(super) fn leaves_by(g: &Graph, shapes: &[(OutRef, OutputDef, Shape)], id: BoxId) -> Option<OutRef> {
    let outs: Vec<&OutRef> = shapes.iter().map(|s| &s.0).filter(|o| o.node == id && o.output != REMOVED).collect();
    outs.iter().find(|o| g.readers(o).iter().any(|r| g.main_in(r.node) == Some(*r))).or(outs.first()).map(|o| (*o).clone())
}

impl super::LayerPanel {
    /// A wire is in hand on the canvas: Esc drops it.
    pub(crate) fn wire_in_hand(&self) -> bool {
        self.canvas.wire_in_hand()
    }
}

impl App {
    /// Draws the canvas for the image `k` on screen in `rect`, and makes what was done on it to
    /// the file's graph.
    pub(super) fn layer_graph(&mut self, ui: &mut egui::Ui, k: (u64, usize), rect: Rect) {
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
        let name = src.path.file_name().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        self.layers.canvas_seen = ui.ctx().cumulative_frame_nr();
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
            let summary = |id: BoxId| self.box_summary(file, id, &shapes);
            let input = CanvasInput { pal: &self.pal, file, file_name: &name, graph: r.graph(), shapes: &shapes, selected: &selected, shown: Some(&shown), errors: &self.layers.errors, summary: &summary, looks: &looks, map };
            canvas.show(ui, &input, rect)
        };
        self.layers.canvas = canvas;
        self.arrow_area(rect, ArrowsOn::Canvas);
        if let Some(add) = out.add {
            egui::Popup::menu(&add).show(|ui| self.filter_list(ui));
        }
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
    fn box_summary(&self, file: u64, id: BoxId, shapes: &[(OutRef, OutputDef, Shape)]) -> String {
        let Some(g) = self.layers.recipes.get(&file).map(|r| r.graph()) else { return String::new() };
        let Some((node, What::Box(def))) = g.node(id).map(|n| (n, &n.what)) else { return String::new() };
        let feeds: Vec<Vec<Feed>> = def
            .inputs()
            .iter()
            .map(|i| g.wires_into(InRef { node: id, input: i.key }).iter().map(|w| Feed { shape: shapes.iter().find(|s| s.0 == w.from).map_or(Shape::Unknown(i.kind), |s| s.2.clone()), v: w.v.clone() }).collect())
            .collect();
        def.summary(&node.v, &feeds)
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
        self.layers.tidy_boxes(file, &|n| {
            let (inputs, outputs) = counts.get(&n.id).copied().unwrap_or((0, 0));
            box_size(n.size.min(1), inputs, outputs)
        });
    }

    /// Makes what was done on the canvas to the file's graph.
    fn canvas_event(&mut self, k: (u64, usize), shapes: &[(OutRef, OutputDef, Shape)], event: CanvasEvent) {
        let file = k.0;
        match event {
            CanvasEvent::Box(id) => {
                let out = match self.layers.recipes.get(&file).and_then(|r| r.graph().node(id)).map(|n| matches!(n.what, What::File(_))) {
                    Some(true) => self.layers.channel_out(k),
                    Some(false) => self.layers.recipes.get(&file).and_then(|r| leaves_by(r.graph(), shapes, id)),
                    None => None,
                };
                self.look_at_output(file, out);
            }
            CanvasEvent::Output(out) => self.look_at_output(file, Some(out)),
            CanvasEvent::Moved(id, pos) => self.layers.move_box(file, id.0, pos),
            CanvasEvent::Size(id, size) => self.layers.set_box_size(file, id.0, size),
            CanvasEvent::Switch(id, on) => {
                self.layers.switch_box(file, id.0, on);
                self.layers.dirty = true;
            }
            CanvasEvent::Delete(id) => {
                self.layers.remove_box(file, id.0);
                let left: Vec<u64> = self.layers.selection().into_iter().filter(|x| *x != id.0).collect();
                self.layers.set_selection(left);
                self.layers.dirty = true;
            }
            CanvasEvent::Tidy => {
                self.tidy(file, shapes);
                self.layers.canvas.fit(file);
            }
            CanvasEvent::Connect { from, kind, to, was } => self.edit_wires(file, |g| {
                // The wire is made only if the graph takes it, so that a wire moved is never just cut.
                if g.can_connect(&from, kind, to).is_ok() {
                    if let Some((old, place)) = was {
                        g.disconnect(old, place);
                    }
                    let _ = g.connect(from, kind, to);
                }
            }),
            CanvasEvent::Disconnect(to, place) => self.edit_wires(file, |g| g.disconnect(to, place)),
            CanvasEvent::DisconnectOutput(from) => self.edit_wires(file, |g| g.disconnect_from(&from)),
            CanvasEvent::Reorder(to, place, new) => self.edit_wires(file, |g| g.reorder(to, place, new)),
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
    use fsb_engine::layers::{ImageInfo, Layer, Registry};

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
