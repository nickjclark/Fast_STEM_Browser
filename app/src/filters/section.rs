//! The Filters section of the right column, and adding filters to the list: from the Filters menu,
//! a model's filter, and a second pass above a filter.

use std::sync::Arc;

use fsb_engine::graph::{BoxDef, BoxId, FilterBox};
use fsb_engine::filters::{Filter, Layer, Value};
use eframe::egui::{self, RichText, Sense, Stroke, Vec2};

use crate::picture::compare::ViewMode;
use crate::routing::ArrowsOn;
use crate::App;

use super::{CANVAS_MIN, add_label, filter_ui};

impl App {
    pub(crate) fn layers_section(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        let info = self.layers.source.as_ref().map(|s| s.info.clone());
        let key = self.layers.source.as_ref().map(|s| (s.id.0, s.id.1));
        // Behind the rows: a click on empty space deselects.
        let area = ui.max_rect();
        let empty = ui.interact(area, ui.scope_id().with("layers background"), Sense::click());
        if matches!(self.arrows_now(), ArrowsOn::Layers | ArrowsOn::Slider(..) | ArrowsOn::Canvas) {
            // The arrow keys are on the layers.
            ui.painter().line_segment([area.left_top() - Vec2::new(4.0, 0.0), area.left_bottom() - Vec2::new(4.0, 0.0)], Stroke::new(2.0, p.accent));
        }
        // On the canvas, empty space is the canvas's: a click there leaves the selection alone.
        let on_canvas = self.layers.graph_in_panel();
        if empty.clicked() && !on_canvas {
            let inside = empty.interact_pointer_pos().is_some_and(|q| self.layers.open_areas.iter().any(|r| r.contains(q)));
            if !inside {
                self.layers.deselect();
            }
        }
        // Noted again as the open rows are drawn.
        self.layers.open_areas.clear();
        ui.add_space(6.0);
        let (Some(k), Some(info)) = (key, info) else { return };
        // The filters as a list, or as a graph of boxes. A file whose filters are a graph can only
        // be shown as one.
        let graph = self.layers.graph_shown(k.0);
        let forced = self.layers.is_graph(k.0);
        // With the canvas in a window of its own the section holds the list, and has no switch.
        if !self.layers.window_open {
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.selectable_label(graph, RichText::new("Graph").size(11.0)).clicked() {
                        self.layers.graph_face = true;
                    }
                    let list = ui.add_enabled_ui(!forced, |ui| ui.selectable_label(!graph, RichText::new("List").size(11.0))).inner;
                    if list.clicked() {
                        self.layers.graph_face = false;
                    }
                    self.layers.note_rect("graph_switch", list.rect);
                });
            });
        }
        if graph {
            // The canvas has the room the lines under it leave.
            let lines = [self.layers.video_key.and_then(|_| self.layers.video.status()).is_some(), self.layers.engine.progress().is_some() && self.layers.waiting_full];
            let below = 3.0 + if lines[0] { 16.0 } else { 0.0 } + if lines[1] { 16.0 } else { 0.0 };
            let free = ui.available_rect_before_wrap();
            let rect = egui::Rect::from_min_size(free.min, egui::vec2(free.width(), (free.height() - below).max(CANVAS_MIN)));
            self.layer_graph(ui, k, rect);
        } else {
            self.layer_rows(ui, k, &info);
        }
        // What the engine is doing.
        ui.add_space(3.0);
        if let Some(st) = self.layers.video_key.and_then(|_| self.layers.video.status()) {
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
        if let Some(fr) = self.layers.engine.progress().filter(|_| self.layers.waiting_full) {
            ui.horizontal(|ui| {
                if ui.small_button("Stop").clicked() {
                    self.layers.engine.stop_current();
                    self.layers.waiting_full = false;
                }
                ui.add(egui::ProgressBar::new(fr).desired_height(10.0).desired_width(ui.available_width()).text(RichText::new("Full resolution").size(10.0)));
            });
        }
    }

    /// Show view `m` of the picture. It wins over a view a layer selected earlier asked to open,
    /// which would otherwise replace it at the next update.
    pub(crate) fn show_view(&mut self, m: ViewMode) {
        self.layers.opens = None;
        self.pic.cmp.mode = m;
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
        let Some(src) = self.layers.source.clone() else { return false };
        let k = (src.id.0, src.id.1);
        self.layers.begin_list(k);
        let Some(a) = self.layers.asking(&src) else { return false };
        let shapes = a.shapes();
        let slow = def.as_filter().is_some_and(|f| f.slow());
        let Some((id, _)) = self.layers.add_box_on_line(k, def, &shapes) else { return false };
        if slow && self.layers.on_list(k, id) {
            // One click gives a fully automatic result, on the current frame.
            self.layers.slow_want.insert(id);
        }
        true
    }

    /// Put a model's filter (Noise2Void) in the image's stack with settings `set` (setting,
    /// value): in the place of one of the same filter already there, which would denoise the
    /// image a second time, else at the bottom, on the image as the model learnt it. Select it and
    /// run it. False if there is no image.
    pub(crate) fn use_model_filter(&mut self, f: Arc<dyn Filter>, set: &[(usize, Value)]) -> bool {
        let Some(src) = self.layers.source.clone() else { return false };
        let k = (src.id.0, src.id.1);
        let mut layer = Layer::new(f, &src.info);
        for (i, v) in set {
            if let Some(p) = layer.params.get_mut(*i) {
                *p = v.clone();
            }
        }
        let id = layer.id;
        let rows = self.layers.rows(k);
        let same = rows.iter().position(|l| l.filter.id() == layer.filter.id());
        if let Some(i) = same {
            self.layers.remove_row(k, rows[i].id);
        }
        self.layers.insert_row(k, layer, same.unwrap_or(0));
        self.layers.set_selection(vec![id]);
        self.layers.before = false;
        self.layers.dirty = true;
        self.layers.slow_want.insert(BoxId(id));
        true
    }

    /// Add a new layer of the same filter just above layer `below`, select it, and open its first
    /// view of its own (Patch-PCA's Peaks), if it has one.
    pub(crate) fn add_layer_above(&mut self, below: u64) {
        let Some(src) = self.layers.source.clone() else { return };
        let k = (src.id.0, src.id.1);
        let rows = self.layers.rows(k);
        let Some(i) = rows.iter().position(|l| l.id == below) else { return };
        let f = rows[i].filter.clone();
        let level = rows[..=i].iter().filter(|l| l.on).count();
        let input = self.layers.asking(&src).and_then(|a| a.info_of(a.point(level))).unwrap_or_else(|| src.info.clone());
        let id = self.layers.insert_row(k, Layer::new(f.clone(), &input), i + 1);
        self.layers.set_selection(vec![id]);
        self.layers.before = false;
        self.layers.dirty = true;
        if let Some(v) = f.views().first() {
            self.show_view(ViewMode::Layer(v.kind));
        }
        if f.slow() {
            self.layers.slow_want.insert(BoxId(id));
        }
    }

    /// Every filter under its heading; clicking one adds it as a layer. Used by the Filters menu
    /// and by the tools bar when there is no room for a menu per group.
    pub(crate) fn filter_list(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        ui.set_min_width(200.0);
        let Some(src) = self.layers.source.clone() else { return };
        let (mut add, mut view) = (None, None::<fn(&mut App)>);
        for (k, (group, filters)) in self.layers.reg.grouped().into_iter().enumerate() {
            if k > 0 {
                ui.add_space(3.0);
            }
            ui.label(RichText::new(group).size(11.0).color(p.text3));
            for f in filters {
                // A filter added from a view of its own opens that view, as in the tools bar
                // (Noise2Void, trained there: added here it had no model and failed).
                let item = ui.add_enabled(f.available(&src.info), egui::Button::new(add_label(f.as_ref())));
                self.layers.note_rect(format_args!("add_{}", f.id()), item.rect);
                if item.clicked() {
                    match filter_ui::of(f.as_ref()).and_then(|x| x.open_view).filter(|_| f.added_from_view()) {
                        Some(open) => view = Some(open),
                        None => add = Some(f),
                    }
                    ui.close();
                }
            }
        }
        // The boxes that are not filters, each group under its heading.
        let others: Vec<Arc<dyn BoxDef>> = self.layers.boxes.defs.iter().filter(|d| d.as_filter().is_none()).cloned().collect();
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
                self.layers.note_rect(format_args!("add_{}", d.id()), item.rect);
                if item.clicked() {
                    add_box = Some(d.clone());
                    ui.close();
                }
            }
        }
        if let Some(open) = view {
            open(self);
        } else if let Some(f) = add {
            self.add_layer(f);
        } else if let Some(d) = add_box {
            self.add_box(d);
        }
    }
}
