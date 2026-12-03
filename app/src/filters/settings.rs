//! A filter's settings as the window draws them: in its row, in the settings bar, or all at once,
//! each by its kind, with what only the window knows (the value Auto chose, what a "With" can
//! read, the arrow keys); and a slow filter's Run, progress and scree plot.

use std::sync::Arc;

use fsb_engine::graph::BoxId;
use fsb_engine::layers::{Filter, ImageInfo, Kind, ParamDef, Params, Value, pca_layer};
use eframe::egui::{self, Rect, RichText, Stroke, Vec2};

use crate::picture::compare::ViewMode;
use crate::routing::{ArrowsOn, nudged};
use crate::style::Pal;
use crate::App;

use super::{BAR_PLOT, LayerPanel, Show, Touched};
use super::controls::{auto_control, choice_control, flags_control, in_cell, level_control, num_control, range_control, response_plot, typed_control, weights_control};

impl App {
    /// A layer's settings. Returns whether they changed, are being dragged, or were released.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layer_controls(&mut self, ui: &mut egui::Ui, k: (u64, usize), info: &ImageInfo, id: u64, filter: &Arc<dyn Filter>, defs: &[ParamDef], vals: &mut Params, show: Show) -> Touched {
        let p = self.pal;
        let mut t = Touched::default();
        let bar = show == Show::Bar;
        // The plot, then the settings. In the bar they sit side by side. A filter with its plot in
        // its row (the FFT filter) has it there, over its settings.
        let in_row = filter.plot_in_row();
        let side = filter.plot(vals, info).is_some() && match show {
            Show::All => true,
            Show::Main => in_row,
            Show::Bar => !in_row,
        };
        // Which settings show now, for the pairs drawn as one slider with two handles.
        let showing: Vec<bool> = defs.iter().map(|d| d.show_if.is_none_or(|(c, allowed)| allowed.contains(&vals[c].choice()))).collect();
        if bar {
            ui.horizontal_top(|ui| {
                if side {
                    let w = (ui.available_width() * 0.5).min(BAR_PLOT);
                    ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                        ui.set_width(w);
                        t |= self.layer_plot(ui, info, id, filter, defs, vals, show);
                    });
                    ui.add_space(16.0);
                }
                ui.vertical(|ui| {
                    // Cells side by side, tops in line, wrapping onto a new row when full.
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::TOP).with_main_wrap(true), |ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(20.0, 10.0);
                        t |= self.layer_settings(ui, k, info, id, filter, defs, vals, show, &showing);
                    });
                });
            });
        } else {
            if side {
                t |= self.layer_plot(ui, info, id, filter, defs, vals, show);
            }
            t |= self.layer_settings(ui, k, info, id, filter, defs, vals, show, &showing);
        }
        // With no settings bar, its switch for the drawing over the FFT is in the row.
        if in_row && show != Show::Bar && filter.fft_overlay() {
            let mut on = !self.layers.extras.hide_mask;
            if ui.checkbox(&mut on, RichText::new("Show on FFT").size(12.0)).changed() {
                self.layers.extras.hide_mask = !on;
            }
        }
        if filter.slow() && show != Show::Main {
            let frames = self.shown.as_ref().map_or(1, |s| s.nframes);
            let frame = self.pic.frame.min(frames.saturating_sub(1));
            let runs = self.layers.on_list(k, BoxId(id));
            t |= self.layers.slow_controls(ui, &p, frames, frame, k, id, &filter.name().to_string(), vals, show == Show::All, runs);
        }
        if show != Show::Bar {
            if let Some(n) = self.layers.notes.get(&id).filter(|_| !self.layers.errors.contains_key(&id)) {
                ui.add_space(3.0);
                ui.label(RichText::new(n.as_str()).size(11.5).color(if filter.note_warns() { p.warn } else { p.text2 }));
            }
        }
        t
    }

    /// The plot of a filter that has one (`response_plot`), over the radial FFT of this layer's
    /// input, which the engine works out.
    #[allow(clippy::too_many_arguments)]
    fn layer_plot(&self, ui: &mut egui::Ui, info: &ImageInfo, id: u64, filter: &Arc<dyn Filter>, defs: &[ParamDef], vals: &mut Params, show: Show) -> Touched {
        let Some(plot) = filter.plot(vals, info) else { return Touched::default() };
        // Shorter in a row, where the settings follow under it.
        let h = if show == Show::Bar { 124.0 } else { 84.0 };
        let Some(src) = self.layers.source.clone() else { return Touched::default() };
        let profile = if self.layers.source_stale { self.layers.last_profile() } else { self.layers.profile_for(&src, id) };
        let named = self.layers.selected == Some(id);
        response_plot(ui, &self.pal, &plot, profile.as_deref(), id, info, defs, vals, h, &mut |pi, hit| {
            if named {
                self.layers.note_rect(format_args!("cut{pi}"), hit)
            }
        })
    }

    /// The settings `show` asks for, each drawn by its kind. `showing`: which settings show now.
    #[allow(clippy::too_many_arguments)]
    fn layer_settings(&mut self, ui: &mut egui::Ui, k: (u64, usize), info: &ImageInfo, id: u64, filter: &Arc<dyn Filter>, defs: &[ParamDef], vals: &mut Params, show: Show, showing: &[bool]) -> Touched {
        let p = self.pal;
        let mut t = Touched::default();
        let main = filter.main_settings();
        let bar = show == Show::Bar;
        let pairs = filter.range_pairs();
        // The scripted checks find the selected layer's controls by name.
        let named = self.layers.selected == Some(id);
        for (pi, d) in defs.iter().enumerate() {
            let wanted = match show {
                Show::All => true,
                Show::Main => main.contains(&pi),
                Show::Bar => !main.contains(&pi),
            };
            if !wanted {
                continue;
            }
            if let Some((c, allowed)) = d.show_if {
                if !allowed.contains(&vals[c].choice()) {
                    continue;
                }
            }
            // Two settings of a pair, both showing: one slider with two handles, drawn at the
            // first of them.
            if pairs.iter().any(|&(a, b)| b == pi && showing[a]) {
                continue;
            }
            if let Some(&(a, b)) = pairs.iter().find(|&&(a, b)| a == pi && showing[b]) {
                t |= in_cell(ui, bar, |ui| {
                    range_control(ui, &p, id, info, defs, vals, a, b, &mut |r| {
                        if named {
                            self.layers.note_rect(format_args!("range{a}"), r)
                        }
                    })
                });
                continue;
            }
            // In the bar each setting has a cell of its own, side by side.
            t |= in_cell(ui, bar, |ui| self.setting_control(ui, k, info, id, filter, pi, d, &mut vals[pi]));
        }
        t
    }

    /// One setting's control, by its kind, given what only the window knows: what happens to a
    /// slider once drawn, the value Auto chose, the levels under the layer.
    #[allow(clippy::too_many_arguments)]
    fn setting_control(&mut self, ui: &mut egui::Ui, k: (u64, usize), info: &ImageInfo, id: u64, filter: &Arc<dyn Filter>, pi: usize, d: &ParamDef, val: &mut Value) -> Touched {
        let p = self.pal;
        match &d.kind {
            Kind::Num { .. } => num_control(ui, &p, d, val, info, &mut |ui, r| self.slider_drawn(ui, r, id, filter, pi)),
            Kind::Auto { .. } => {
                // What Auto chose is known for the list on screen only.
                let on_list = self.layers.on_list(k, BoxId(id));
                let found = if on_list { self.layers.auto_found(id, pi) } else { None };
                auto_control(ui, &p, d, val, info, found, !on_list, &|v| filter.in_pixels(pi, v, info), &mut |ui, r| self.slider_drawn(ui, r, id, filter, pi))
            }
            Kind::Choice(_) => choice_control(ui, &p, d, val),
            Kind::Flags(_) => flags_control(ui, &p, d, val),
            Kind::Typed { .. } => typed_control(ui, &p, d, val),
            Kind::Points => Touched::default(),
            Kind::Level => {
                // What it reads is the wire into its second input, not the setting.
                let choices = self.layers.with_choices(k, id);
                let now = self.layers.row(k, id).and_then(|l| l.with);
                if let Some(pick) = level_control(ui, &p, d, &choices, now.as_ref(), ("level", id, pi)) {
                    self.layers.set_with(k, id, pick);
                    self.layers.dirty = true;
                }
                Touched::default()
            }
            Kind::Weights => weights_control(ui, &p, d, val, info),
        }
    }

    /// A setting's slider, just drawn: the arrow keys can belong to it, its place is noted for
    /// the scripted checks (the selected layer's), and starting to drag it opens the view that
    /// follows it.
    fn slider_drawn(&mut self, ui: &egui::Ui, r: &egui::Response, id: u64, filter: &Arc<dyn Filter>, pi: usize) {
        // On a box of the canvas the slider is in the canvas's own layer: the arrow keys stay with the list's.
        match ui.ctx().layer_transform_to_global(ui.layer_id()) {
            Some(to_global) => self.layers.note_rect(format_args!("box_slider:{id}:{pi}"), to_global * r.rect),
            None => self.slider_for_arrows(ui, r.rect, id, pi),
        }
        if self.layers.selected == Some(id) {
            self.layers.note_rect(format_args!("slider{pi}"), r.rect);
        }
        self.open_followed_view(id, filter, pi, r);
    }

    /// Starting to drag a setting one of the selected layer's own views follows puts that view on
    /// screen (Patch-PCA's peak settings open Peaks). It stays there after the drag.
    fn open_followed_view(&mut self, id: u64, filter: &Arc<dyn Filter>, pi: usize, r: &egui::Response) {
        if !r.drag_started() || self.layers.selected != Some(id) {
            return;
        }
        if let Some(v) = filter.views().iter().find(|v| v.follows.contains(&pi)) {
            self.show_view(ViewMode::Layer(v.kind));
        }
    }

    /// A slider the arrows can belong to: record where it is, and outline it while they do.
    fn slider_for_arrows(&mut self, ui: &egui::Ui, r: Rect, id: u64, pi: usize) {
        self.arrow_area(r, ArrowsOn::Slider(id, pi));
        if self.arrows_now() == ArrowsOn::Slider(id, pi) {
            ui.painter().rect_stroke(r.expand2(egui::vec2(3.0, 2.0)), 3.0, Stroke::new(1.0, self.pal.accent), egui::StrokeKind::Outside);
        }
    }

    /// Left or Right on a layer: one small step of one of its settings, the main one unless `pi`
    /// names another. The layer is `id` (a slider's, whose row may be open without being selected),
    /// or else the selected one. A setting on Auto starts from the value the program chose.
    pub(crate) fn nudge_setting(&mut self, id: Option<u64>, pi: Option<usize>, up: bool) {
        let Some(mut o) = (match id {
            Some(id) => self.layer_at(id),
            None => self.open_layer(),
        }) else {
            return;
        };
        let Some(pi) = pi.or_else(|| o.filter.main_settings().first().copied()) else { return };
        let Some(d) = o.defs.get(pi) else { return };
        o.vals[pi] = match &d.kind {
            Kind::Num { min, max, log, int, .. } | Kind::Auto { min, max, log, int, .. } => {
                let mut v = o.vals[pi].num();
                if v.is_nan() {
                    let found = self.layers.engine.run_detail(BoxId(o.id)).and_then(|x| x.0.values.iter().find(|q| q.0 == pi).map(|q| q.1));
                    let Some(f) = found else { return };
                    v = f;
                }
                Value::Num(nudged(v, *min, *max, *log, *int, up))
            }
            Kind::Choice(opts) if !opts.is_empty() => {
                let c = o.vals[pi].choice() as isize + if up { 1 } else { -1 };
                Value::Choice(c.clamp(0, opts.len() as isize - 1) as usize)
            }
            _ => return,
        };
        self.apply_settings(&o, Touched::SET);
    }
}

impl LayerPanel {
    /// What Auto chose for setting `pi` of layer `id`: worked out at once by the tool if it can
    /// (Patch-PCA's peak settings), otherwise reported by the last run.
    fn auto_found(&self, id: u64, pi: usize) -> Option<f64> {
        let source = self.source.as_ref().map(|x| x.id);
        let live = self.extras.shown_for(id, source).and_then(|d| d.data.values.iter().find(|q| q.0 == pi).map(|q| q.1));
        live.or_else(|| self.engine.run_detail(BoxId(id)).and_then(|x| x.0.values.iter().find(|q| q.0 == pi).map(|q| q.1)))
    }

    /// Run and Stop for a slow layer, its progress, the scree plot and the peaks overlay.
    /// `frames`: how many frames the image has; `frame`: the one on screen.
    #[allow(clippy::too_many_arguments)]
    /// `runs`: the box is on the list on screen, where its run is kept.
    pub(super) fn slow_controls(&mut self, ui: &mut egui::Ui, p: &Pal, frames: usize, frame: usize, k: (u64, usize), id: u64, name: &str, vals: &mut Params, with_run: bool, runs: bool) -> Touched {
        let (mut changed, mut released) = (false, false);
        let status = self.engine.run_status(BoxId(id));
        let detail = self.engine.run_detail(BoxId(id));
        let whole_key = self.whole_key(k);
        let whole = whole_key.is_some() && self.whole == whole_key;
        ui.add_space(3.0);
        let running = status.as_ref().is_some_and(|x| x.running && x.current);
        if !with_run {
            // The row itself has Run, Stop and the progress.
        } else if running {
            let fraction = detail.as_ref().map_or(0.0, |d| d.1);
            let label = if status.as_ref().is_some_and(|x| x.queued) { "Waiting" } else { name };
            ui.horizontal(|ui| {
                if ui.small_button("Stop").clicked() {
                    self.engine.stop_run(BoxId(id));
                }
                ui.add(egui::ProgressBar::new(fraction).desired_height(10.0).desired_width(ui.available_width()).text(RichText::new(label).size(10.0)));
            });
        } else if !whole {
            ui.horizontal(|ui| {
                let label = if frames > 1 { format!("Run on frame {}", frame + 1) } else { "Run".to_string() };
                if ui.add_enabled(runs, egui::Button::new(label).small()).on_disabled_hover_text("Select it to run").clicked() {
                    self.slow_issued.remove(&BoxId(id));
                    self.slow_want.insert(BoxId(id));
                }
            });
        }
        // In the settings bar the row has these (`rows.rs`): only where Run is drawn too.
        if frames > 1 && with_run {
            ui.horizontal(|ui| {
                if !whole {
                    if ui.add_enabled(runs, egui::Button::new(format!("Run on all {frames} frames")).small()).on_disabled_hover_text("Select it to run").clicked() {
                        self.engine.stop_run(BoxId(id));
                        self.whole = whole_key;
                        self.dirty = true;
                    }
                } else if self.video.status().is_some_and(|x| !x.finished) {
                    let paused = self.video.is_paused();
                    if ui.small_button(if paused { "Resume" } else { "Stop" }).clicked() {
                        self.video.set_paused(!paused);
                    }
                }
            });
        }
        if let Some(e) = detail.as_ref().and_then(|d| d.2.clone()) {
            ui.label(RichText::new(e).size(11.5).color(p.warn));
        }
        let current = status.as_ref().is_some_and(|x| x.current);
        if let Some((report, _, _)) = &detail {
            if current && !report.text.is_empty() {
                ui.label(RichText::new(&report.text).size(11.5).color(p.text2));
            }
            // In the settings bar (no Run here) it goes beside the components instead.
            if !report.scree.is_empty() && with_run {
                if let Some(n) = crate::components::scree_plot(ui, p, &report.scree, report.used, report.suggested, Vec2::new(ui.available_width(), 84.0)) {
                    vals[pca_layer::COMPONENTS_PARAM] = Value::Num(n as f64);
                    changed = true;
                    released = true;
                }
            }
        }
        Touched { changed, dragging: false, released }
    }
}
