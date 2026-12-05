//! A box that is not a filter and does its work apart from the picture: its Run and Stop, how far
//! it has got, what it reports, a button that asks it for something (SSB's Guess), and the
//! components of a PCA or NMF box as the 4D view shows them.

use std::sync::Arc;

use eframe::egui::{self, RichText};
use fsb_engine::graph::{BoxDef, BoxId, Curves, Image, Runs, What};
use fsb_engine::filters::{Kind, Params, Value};

use super::asking::{Asking, CompNow};
use super::{LayerPanel, Touched};
use crate::style::Pal;

/// A part of a set of components is the same pixels as the one before, or both are missing.
fn same_image(a: &Option<Image>, b: &Option<Image>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.data.same(&b.data),
        (None, None) => true,
        _ => false,
    }
}

/// The components ticked (from 1), in order.
fn ticked_list(v: &Value) -> Vec<usize> {
    let mut t = v.numbers();
    t.sort_unstable();
    t.dedup();
    t
}

/// Settings with the ticks of the strip of components (from 0) written into their list at
/// `at.0`, and the old tick at `at.1` cleared.
pub(crate) fn with_ticks(v: &Params, at: (usize, usize), ticks: &[bool]) -> Params {
    let mut new = v.clone();
    if let Some(x) = new.get_mut(at.0) {
        *x = Value::Weights(ticks.iter().enumerate().filter(|t| *t.1).map(|t| (t.0 + 1) as f64).collect());
    }
    if let Some(x) = new.get_mut(at.1) {
        *x = Value::Choice(0);
    }
    new
}

/// How many times a button has been pressed: the count its setting holds.
pub(crate) fn presses(v: &Value) -> u64 {
    match v {
        Value::Weights(w) => w.first().copied().filter(|c| c.is_finite() && *c > 0.0).map_or(0, |c| c as u64),
        _ => 0,
    }
}

impl LayerPanel {
    /// The components of the box that is the 4D view's tool, once the engine has sent them.
    pub(crate) fn comp_now(&self) -> Option<&CompNow> {
        let file = self.source.as_ref()?.id.0;
        self.link.comp_now.as_ref().filter(|c| c.file == file)
    }

    /// Shows component `k` of the box `tool` finds: the picture and the pattern are asked for again.
    pub(crate) fn set_comp(&mut self, tool: BoxId, k: usize) {
        if self.pick.comp != (tool, k) {
            self.pick.comp = (tool, k);
            self.link.dirty = true;
            self.link.released = true;
        }
    }

    /// Takes in the components a result carries (`parts`: the pattern of the one shown, then each
    /// map, by the picture they came with). A finished result with none has none to show.
    pub(super) fn take_comps(&mut self, file: u64, parts: &[(usize, Image)], curves: Option<&Arc<Curves>>, full: bool, a: Option<&Asking>) {
        let Some(c) = a.and_then(|a| a.comps()) else {
            self.link.comp_now = None;
            return;
        };
        if parts.is_empty() && curves.is_none() {
            if full {
                self.link.comp_now = None;
            }
            return;
        }
        let pattern = parts.iter().find(|p| p.0 == 2).map(|p| p.1.clone());
        let mut maps: Vec<Option<Image>> = vec![None; c.count];
        for (picture, image) in parts.iter().filter(|p| p.0 >= 3) {
            if let Some(m) = maps.get_mut(picture - 3) {
                *m = Some(image.clone());
            }
        }
        let same = self.link.comp_now.as_ref().is_some_and(|o| o.file == file && o.tool == c.tool && o.frame == c.frame && o.maps.len() == maps.len() && o.maps.iter().zip(&maps).all(|(x, y)| same_image(x, y)) && same_image(&o.pattern, &pattern) && o.curves.as_ref().map(Arc::as_ptr) == curves.map(Arc::as_ptr));
        if !same {
            let seq = self.link.comp_now.as_ref().map_or(0, |o| o.seq) + 1;
            self.link.comp_now = Some(CompNow { file, tool: c.tool, frame: c.frame, pattern, curves: curves.cloned(), maps, seq });
        }
    }

    /// Rebuild, Keep or Remove, and what is ticked, for a box that finds components. Rebuild is
    /// on or off; with it on the rebuilt data follows the ticks.
    fn rebuild_controls(&mut self, ui: &mut egui::Ui, p: &Pal, id: u64, def: &Arc<dyn BoxDef>, vals: &mut Params) -> Touched {
        let mut t = Touched::default();
        let Some((on_at, way_at, list_at, old_at)) = def.rebuild_settings().filter(|s| vals.len() > s.0.max(s.1).max(s.2).max(s.3)) else { return t };
        let ticked = ticked_list(&vals[list_at]);
        let (on, remove) = (vals[on_at].choice() & 1 == 1, vals[way_at].choice() == 1);
        let to_global = ui.ctx().layer_transform_to_global(ui.layer_id());
        let place = |r: egui::Rect| to_global.map_or(r, |g| g * r);
        ui.horizontal(|ui| {
            let b = ui.add_enabled(!ticked.is_empty(), egui::Button::new("Rebuild").selected(on && !ticked.is_empty()).small());
            self.note_rect(format_args!("box_rebuild:{id}"), place(b.rect));
            if b.clicked() {
                vals[on_at] = Value::Choice(!on as usize);
                vals[old_at] = Value::Choice(0);
                t |= Touched::SET;
            }
            for (k, name) in fsb_engine::fourd::boxes::WAYS.iter().enumerate() {
                let w = ui.selectable_label(remove == (k == 1), RichText::new(*name).size(11.5));
                self.note_rect(format_args!("box_way:{id}:{k}"), place(w.rect));
                if w.clicked() && remove != (k == 1) {
                    vals[way_at] = Value::Choice(k);
                    vals[old_at] = Value::Choice(0);
                    t |= Touched::SET;
                }
            }
            if !ticked.is_empty() {
                ui.label(RichText::new(fsb_engine::fourd::boxes::rebuild_text(remove, &ticked)).size(11.5).color(p.text2));
            }
        });
        t
    }

    /// For the strip of components of `tool` (`count` of them): its file, settings, the places of
    /// its list of ticks and of the old tick, and which are ticked; None for a box that does not
    /// rebuild.
    pub(crate) fn strip_ticks(&self, tool: BoxId, count: usize) -> Option<(u64, Params, (usize, usize), Vec<bool>)> {
        let file = self.source.as_ref()?.id.0;
        let What::Box(def) = &self.book.recipes.get(&file)?.graph().node(tool)?.what else { return None };
        let (_, _, at, old) = def.rebuild_settings()?;
        let v = self.box_params(file, tool)?;
        let t = ticked_list(v.get(at)?);
        Some((file, v, (at, old), (1..=count).map(|c| t.contains(&c)).collect()))
    }

    /// Starts the boxes whose Run was pressed.
    pub(super) fn start_box_runs(&mut self) {
        for id in std::mem::take(&mut self.runs.box_run) {
            self.engine.run(id);
        }
    }

    /// What a box's last run found for a setting that was Auto.
    pub(super) fn found_by_run(&self, id: u64, pi: usize) -> Option<f64> {
        self.engine.run_detail(BoxId(id)).and_then(|x| x.0.values.iter().find(|q| q.0 == pi).map(|q| q.1))
    }

    /// What a guess found goes to the box's settings, in one step, once it has run.
    pub(super) fn apply_guesses(&mut self) {
        let asked: Vec<(BoxId, (u64, u64))> = self.runs.guessing.iter().map(|(id, w)| (*id, *w)).collect();
        for (id, (file, count)) in asked {
            let Some(node) = self.book.recipes.get(&file).and_then(|r| r.graph().node(id)) else {
                self.runs.guessing.remove(&id);
                continue;
            };
            let (What::Box(def), v) = (&node.what, node.v.clone()) else {
                self.runs.guessing.remove(&id);
                continue;
            };
            let Some((button, _)) = def.button() else {
                self.runs.guessing.remove(&id);
                continue;
            };
            let Some((report, _, _)) = self.engine.run_detail(id) else { continue };
            // The run that made the guess says so, by the count it was asked for.
            if !report.values.iter().any(|q| q.0 == button && q.1 == count as f64) {
                continue;
            }
            let defs = def.params(&vec![Vec::new(); def.inputs().len()]);
            let mut now = v;
            for (i, found) in &report.values {
                if *i != button && matches!(defs.get(*i).map(|d| &d.kind), Some(Kind::Num { .. })) && *i < now.len() {
                    now[*i] = Value::Num(*found);
                }
            }
            self.runs.guessing.remove(&id);
            self.set_box(file, id.0, now);
            self.link.dirty = true;
            self.link.released = true;
        }
    }

    /// Run and Stop for a box that runs on Run, how far a box that works apart has got, what it
    /// reports and an error, and its button. A press of the button is counted in its setting.
    pub(super) fn box_run_controls(&mut self, ui: &mut egui::Ui, p: &Pal, file: u64, id: u64, def: &Arc<dyn BoxDef>, vals: &mut Params) -> Touched {
        let mut t = Touched::default();
        let runs = def.runs(vals);
        if runs == Runs::WithRequest && def.button().is_none() {
            return t;
        }
        let node = BoxId(id);
        let detail = self.engine.run_detail(node);
        ui.add_space(3.0);
        match runs {
            Runs::OnRun => {
                let status = self.engine.run_status(node);
                if status.is_some_and(|x| x.running) {
                    let fraction = detail.as_ref().map_or(0.0, |d| d.1);
                    let label = if status.is_some_and(|x| x.queued) { "Waiting" } else { def.name() };
                    ui.horizontal(|ui| {
                        if ui.small_button("Stop").clicked() {
                            self.engine.stop_run(node);
                        }
                        ui.add(egui::ProgressBar::new(fraction).desired_height(10.0).desired_width(ui.available_width()).text(RichText::new(label).size(10.0)));
                    });
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
                } else {
                    let run = ui.small_button("Run");
                    let to_global = ui.ctx().layer_transform_to_global(ui.layer_id());
                    self.note_rect(format_args!("box_run:{id}"), to_global.map_or(run.rect, |t| t * run.rect));
                    if run.clicked() {
                        self.runs.box_run.insert(node);
                    }
                }
            }
            Runs::Background if self.engine.background_status(node).is_some_and(|s| s.0) => {
                let fraction = detail.as_ref().map_or(0.0, |d| d.1);
                ui.horizontal(|ui| {
                    if ui.small_button("Stop").clicked() {
                        self.engine.stop_run(node);
                    }
                    ui.add(egui::ProgressBar::new(fraction).desired_height(10.0).desired_width(ui.available_width()).text(RichText::new(def.name()).size(10.0)));
                });
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            }
            _ => {}
        }
        t |= self.rebuild_controls(ui, p, id, def, vals);
        if let Some((setting, label)) = def.button() {
            let button = ui.small_button(label);
            let to_global = ui.ctx().layer_transform_to_global(ui.layer_id());
            self.note_rect(format_args!("box_button:{id}"), to_global.map_or(button.rect, |t| t * button.rect));
            if setting < vals.len() && button.clicked() {
                let n = presses(&vals[setting]) + 1;
                vals[setting] = Value::Weights(vec![n as f64]);
                self.runs.guessing.insert(node, (file, n));
                t |= Touched::SET;
            }
        }
        if let Some((report, _, error)) = &detail {
            if let Some(e) = error {
                ui.label(RichText::new(e).size(11.5).color(p.warn));
            } else if !report.text.is_empty() {
                ui.label(RichText::new(&report.text).size(11.5).color(p.text2));
            }
        }
        t
    }
}
