//! The Filters section of the right column, and adding filters to the list: from the Filters menu,
//! a model's filter, and a second pass above a filter.

use std::sync::Arc;

use fsb_engine::graph::{BoxDef, BoxId, FilterBox};
use fsb_engine::filters::{Filter, Layer, Value};
use eframe::egui::{self, RichText, Sense, Stroke, Vec2};

use crate::picture::compare::ViewMode;
use crate::routing::ArrowsOn;
use super::around::{Around, Event};
use super::LayerPanel;

use super::{CANVAS_MIN, add_label, filter_ui};

impl LayerPanel {
    pub(crate) fn layers_section(&mut self, env: &Around, ui: &mut egui::Ui) {
        let p = env.pal;
        let info = self.source.as_ref().map(|s| s.info.clone());
        let key = self.source.as_ref().map(|s| (s.id.0, s.id.1));
        // Behind the rows: a click on empty space deselects.
        let area = ui.max_rect();
        let empty = ui.interact(area, ui.scope_id().with("layers background"), Sense::click());
        if matches!(env.arrows, ArrowsOn::Layers | ArrowsOn::Slider(..) | ArrowsOn::Canvas) {
            // The arrow keys are on the layers.
            ui.painter().line_segment([area.left_top() - Vec2::new(4.0, 0.0), area.left_bottom() - Vec2::new(4.0, 0.0)], Stroke::new(2.0, p.accent));
        }
        // On the canvas, empty space is the canvas's: a click there leaves the selection alone.
        let on_canvas = self.graph_in_panel();
        if empty.clicked() && !on_canvas {
            let inside = empty.interact_pointer_pos().is_some_and(|q| self.pick.open_areas.iter().any(|r| r.contains(q)));
            if !inside {
                self.deselect();
            }
        }
        // Noted again as the open rows are drawn.
        self.pick.open_areas.clear();
        ui.add_space(6.0);
        let (Some(k), Some(info)) = (key, info) else { return };
        // The filters as a list, or as a graph of boxes. A file whose filters are a graph can only
        // be shown as one.
        let graph = self.graph_shown(k.0);
        let forced = self.is_graph(k.0);
        // With the canvas in a window of its own the section holds the list, and has no switch.
        if !self.pick.window_open {
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.selectable_label(graph, RichText::new("Graph").size(11.0)).clicked() {
                        self.pick.graph_face = true;
                    }
                    let list = ui.add_enabled_ui(!forced, |ui| ui.selectable_label(!graph, RichText::new("List").size(11.0))).inner;
                    if list.clicked() {
                        self.pick.graph_face = false;
                    }
                    self.note_rect("graph_switch", list.rect);
                });
            });
        }
        if graph {
            // The canvas has the room the lines under it leave.
            let lines = [self.runs.video_key.and_then(|_| self.runs.video.status()).is_some(), self.engine.progress().is_some() && self.link.waiting_full];
            let below = 3.0 + if lines[0] { 16.0 } else { 0.0 } + if lines[1] { 16.0 } else { 0.0 };
            let free = ui.available_rect_before_wrap();
            let rect = egui::Rect::from_min_size(free.min, egui::vec2(free.width(), (free.height() - below).max(CANVAS_MIN)));
            self.layer_graph(env, ui, k, rect);
        } else {
            self.layer_rows(env, ui, k, &info);
        }
        // What the engine is doing.
        ui.add_space(3.0);
        if let Some(st) = self.runs.video_key.and_then(|_| self.runs.video.status()) {
            let mb = st.bytes as f64 / (1u64 << 20) as f64;
            let t = match (st.limit, st.finished) {
                (Some(n), _) => format!("Video: {n} of {} frames kept  ·  limit {:.1} GB", st.total, st.budget as f64 / (1u64 << 30) as f64),
                (None, true) => format!("Video: {} frames  ·  {mb:.0} MB", st.total),
                (None, false) => format!("Video: {} of {} frames", st.done, st.total),
            };
            ui.label(RichText::new(t).size(11.0).color(p.text3));
            if let Some(e) = st.error {
                ui.label(RichText::new(e).size(11.0).color(p.warn));
            }
        }
        if let Some(fr) = self.engine.progress().filter(|_| self.link.waiting_full) {
            ui.horizontal(|ui| {
                if ui.small_button("Stop").clicked() {
                    self.engine.stop_current();
                    self.link.waiting_full = false;
                }
                ui.add(egui::ProgressBar::new(fr).desired_height(10.0).desired_width(ui.available_width()).text(RichText::new("Full resolution").size(10.0)));
            });
        }
    }

    /// Show view `m` of the picture. It wins over a view a layer selected earlier asked to open,
    /// which would otherwise replace it at the next update.
    pub(crate) fn show_view(&mut self, m: ViewMode) {
        self.pick.opens = None;
        self.tell(Event::ShowView(m));
    }

    /// Add this filter at the end of the selected box's line, or of the list on screen, and
    /// select it. False if there is no image to add it to.
    pub(crate) fn add_layer(&mut self, f: Arc<dyn Filter>) -> bool {
        self.add_box(Arc::new(FilterBox(f)))
    }

    /// Add this box as [`App::add_layer`] does a filter: a box that joins is wired from the end
    /// of the line by its first input. A slow filter starts by itself only if it is on the list
    /// on screen.
    pub(crate) fn add_box(&mut self, def: Arc<dyn BoxDef>) -> bool {
        let Some(src) = self.source.clone() else { return false };
        let k = (src.id.0, src.id.1);
        self.begin_list(k);
        let Some(a) = self.asking(&src) else { return false };
        let shapes = a.shapes();
        let slow = def.as_filter().is_some_and(|f| f.slow());
        let Some((id, _)) = self.add_box_on_line(k, def, &shapes) else { return false };
        if slow && self.on_list(k, id) {
            // One click gives a fully automatic result, on the current frame.
            self.runs.slow_want.insert(id);
        }
        true
    }

    /// Put a model's filter (Noise2Void) in the image's stack with settings `set` (setting,
    /// value): in the place of one of the same filter already there, which would denoise the
    /// image a second time, else at the bottom, on the image as the model learnt it. Select it and
    /// run it. False if there is no image.
    pub(crate) fn use_model_filter(&mut self, f: Arc<dyn Filter>, set: &[(usize, Value)]) -> bool {
        let Some(src) = self.source.clone() else { return false };
        let k = (src.id.0, src.id.1);
        let mut layer = Layer::new(f, &src.info);
        for (i, v) in set {
            if let Some(p) = layer.params.get_mut(*i) {
                *p = v.clone();
            }
        }
        let id = layer.id;
        // Its place among every box on the list: the first filter's when it is a new one.
        let line = self.line(k);
        let same = line.iter().position(|b| b.def.as_filter().is_some_and(|f| f.id() == layer.filter.id()));
        let at = same.or_else(|| line.iter().position(|b| b.def.as_filter().is_some())).unwrap_or(line.len());
        if let Some(i) = same {
            self.remove_row(k, line[i].id);
        }
        self.insert_row(k, layer, at);
        self.set_selection(vec![id]);
        self.pick.before = false;
        self.link.dirty = true;
        self.runs.slow_want.insert(BoxId(id));
        true
    }

    /// Add a new layer of the same filter just above layer `below`, select it, and open its first
    /// view of its own (Patch-PCA's Peaks), if it has one.
    pub(crate) fn add_layer_above(&mut self, below: u64) {
        let Some(src) = self.source.clone() else { return };
        let k = (src.id.0, src.id.1);
        let Some((i, f)) = self.place_of(k, below).zip(self.row(k, below).map(|l| l.filter)) else { return };
        // It reads what the layer below it makes.
        let input = self.asking(&src).and_then(|a| a.info_of(a.first_of(&[below])?)).unwrap_or_else(|| src.info.clone());
        let id = self.insert_row(k, Layer::new(f.clone(), &input), i + 1);
        self.set_selection(vec![id]);
        self.pick.before = false;
        self.link.dirty = true;
        if let Some(v) = f.views().first() {
            self.show_view(ViewMode::Layer(v.kind));
        }
        if f.slow() {
            self.runs.slow_want.insert(BoxId(id));
        }
    }

    /// Every filter under its heading; clicking one adds it as a layer. Used by the Filters menu
    /// and by the tools bar when there is no room for a menu per group.
    pub(crate) fn filter_list(&mut self, env: &Around, ui: &mut egui::Ui) {
        let p = env.pal;
        ui.set_min_width(200.0);
        let Some(src) = self.source.clone() else { return };
        let (mut add, mut view) = (None, None::<&'static str>);
        for (k, (group, filters)) in self.reg.grouped().into_iter().enumerate() {
            if k > 0 {
                ui.add_space(3.0);
            }
            ui.label(RichText::new(group).size(11.0).color(p.text3));
            for f in filters {
                // A filter added from a view of its own opens that view, as in the tools bar
                // (Noise2Void, trained there: added here it had no model and failed).
                let item = ui.add_enabled(f.available(&src.info), egui::Button::new(add_label(f.as_ref())));
                self.note_rect(format_args!("add_{}", f.id()), item.rect);
                if item.clicked() {
                    match filter_ui::of(f.as_ref()).filter(|x| x.open_view.is_some() && f.added_from_view()).map(|x| x.id) {
                        Some(id) => view = Some(id),
                        None => add = Some(f),
                    }
                    ui.close();
                }
            }
        }
        // The boxes that are not filters, each group under its heading.
        let others: Vec<Arc<dyn BoxDef>> = self.boxes.defs.iter().filter(|d| d.as_filter().is_none()).cloned().collect();
        let mut add_box = None;
        let mut groups: Vec<&str> = Vec::new();
        for d in &others {
            if !groups.contains(&d.group()) {
                groups.push(d.group());
            }
        }
        for group in groups {
            ui.add_space(3.0);
            ui.label(RichText::new(group).size(11.0).color(p.text3));
            for d in others.iter().filter(|d| d.group() == group) {
                let item = ui.add(egui::Button::new(d.name()));
                self.note_rect(format_args!("add_{}", d.id()), item.rect);
                if item.clicked() {
                    add_box = Some(d.clone());
                    ui.close();
                }
            }
        }
        if let Some(id) = view {
            self.tell(Event::OpenView(id));
        } else if let Some(f) = add {
            self.add_layer(f);
        } else if let Some(d) = add_box {
            self.add_box(d);
        }
    }
}
