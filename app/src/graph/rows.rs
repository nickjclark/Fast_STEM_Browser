//! The list of layers: one compact row each. The arrow on a row opens or closes its settings in
//! place, and any number of rows can be open; clicking a row selects it and opens it too. A row
//! open is its box opened out on the canvas, and what an opened box holds is drawn by the same
//! function ([`App::open_row`]). A filter
//! with a plot, measurements or tools of its own has its main settings in its row and the rest in
//! the settings bar under the main view while it is selected, also here; any other filter has all
//! its settings in its row.

use std::sync::Arc;

use fsb_engine::graph::BoxId;
use fsb_engine::filters::{Filter, ImageInfo, ParamDef, Params};
use eframe::egui::{self, Pos2, Rect, RichText, Sense, Stroke};

use super::box_settings::PlainBox;
use super::{ORIGINAL, Show, Touched, draw_eye};
use crate::column::{Dir, triangle};
use crate::routing::click_row;
use crate::App;

const ROW: f32 = 30.0;
/// Where a row's name starts, after the grip, the eye and the fold arrow.
const NAME_X: f32 = 56.0;

/// Whether a filter gets the settings bar under the main view: only for what a row has no room
/// for. That is a plot (not one drawn in its row), what its tool measured, the window's own rows
/// for it (Bragg's spot list, Strain's reference area), a mask over the FFT, a button for a second
/// pass, or a slow filter's run (Patch-PCA's components). Any other filter has all its settings in
/// its row.
pub(crate) fn wants_bar(f: &dyn Filter, vals: &Params, info: &ImageInfo) -> bool {
    let in_row = f.plot_in_row();
    f.details_tab().is_some()
        || f.slow()
        || f.repeat().is_some()
        || (f.fft_overlay() && !in_row)
        || (!in_row && f.plot(vals, info).is_some())
        || super::filter_ui::of(f).is_some_and(|x| x.rows.is_some())
}

/// What the button that brings a filter's tool beside the picture says, if it has a tool: what it
/// opens.
pub(crate) fn edit_label(f: &dyn Filter, vals: &Params, info: &ImageInfo) -> Option<&'static str> {
    if let Some(label) = super::filter_ui::of(f).and_then(|x| x.edit) {
        return Some(label);
    }
    if f.fft_overlay() {
        return Some("Edit circles");
    }
    wants_bar(f, vals, info).then_some("Plot")
}

/// A slow layer's row while it runs: what it is doing, how far, and the time left once that can
/// be told ("Fitting · 40 % · 12 s left").
fn run_text(queued: bool, stage: Option<&str>, fraction: f32, took: std::time::Duration) -> String {
    if queued {
        return "Waiting".to_string();
    }
    let mut t = stage.filter(|s| !s.is_empty()).map_or_else(|| "Running".to_string(), |s| s[..1].to_uppercase() + &s[1..]);
    t += &format!(" · {:.0} %", (fraction * 100.0).clamp(0.0, 100.0));
    if fraction >= 0.05 && fraction < 1.0 && took.as_secs_f32() >= 2.0 {
        let left = took.as_secs_f32() * (1.0 - fraction) / fraction;
        t += &if left >= 90.0 { format!(" · {:.0} min left", left / 60.0) } else { format!(" · {:.0} s left", left.max(1.0)) };
    }
    t
}

impl App {
    pub(super) fn layer_rows(&mut self, ui: &mut egui::Ui, k: (u64, usize), info: &ImageInfo) {
        let p = self.pal;
        let ids: Vec<u64> = self.layers.rows(k).iter().rev().map(|l| l.id).collect();
        ui.spacing_mut().item_spacing.y = 2.0;
        if ids.is_empty() {
            self.original_row(ui, k, info);
            return;
        }
        let selection = self.layers.selection();
        let mut rows: Vec<Rect> = Vec::with_capacity(ids.len());
        let (mut toggled, mut deleted, mut chosen, mut folded) = (None, None, None, None);
        for (d, id) in ids.iter().enumerate() {
            let Some(l) = self.layers.row(k, *id) else { continue };
            let (rect, row) = ui.allocate_exact_size(egui::vec2(ui.available_width(), ROW), Sense::click_and_drag());
            rows.push(rect);
            self.layers.note_rect(format_args!("row{d}"), rect);
            let selected = selection.contains(id);
            let painter = ui.painter();
            if self.layers.drag_row == Some(*id) {
                painter.rect_filled(rect, 4.0, p.hover);
            } else if selected {
                painter.rect_filled(rect, 4.0, p.accent_bg);
            } else if row.hovered() {
                painter.rect_filled(rect, 4.0, p.hover);
            }
            for a in 0..3 {
                for b in 0..2 {
                    painter.circle_filled(Pos2::new(rect.left() + 6.0 + b as f32 * 4.0, rect.center().y - 4.0 + a as f32 * 4.0), 1.0, p.text3);
                }
            }
            // Visibility.
            let eye = Rect::from_center_size(Pos2::new(rect.left() + 27.0, rect.center().y), egui::vec2(22.0, 22.0));
            let eye_r = ui.interact(eye, ui.scope_id().with(("eye", *id)), Sense::click()).on_hover_text(if l.on { "Hide" } else { "Show" });
            draw_eye(ui.painter(), eye.center(), l.on, if eye_r.hovered() { p.text } else if l.on { p.text2 } else { p.text3 });
            if eye_r.clicked() {
                toggled = Some((*id, !l.on));
            }
            self.layers.note_rect(format_args!("eye{d}"), eye);
            // Open or close its settings, without selecting it.
            let open = self.layers.is_open(k.0, *id);
            let fold = Rect::from_center_size(Pos2::new(rect.left() + 47.0, rect.center().y), egui::vec2(14.0, 22.0));
            let fold_r = ui.interact(fold, ui.scope_id().with(("fold", *id)), Sense::click());
            triangle(ui.painter(), fold.center(), if open { Dir::Down } else { Dir::Right }, 3.5, if fold_r.hovered() { p.text } else { p.text2 });
            if fold_r.clicked() {
                folded = Some(*id);
            }
            self.layers.note_rect(format_args!("fold{d}"), fold);
            // Delete.
            let del = Rect::from_center_size(Pos2::new(rect.right() - 12.0, rect.center().y), egui::vec2(20.0, 20.0));
            let del_r = ui.interact(del, ui.scope_id().with(("del", *id)), Sense::click()).on_hover_text("Delete");
            if del_r.hovered() {
                ui.painter().rect_filled(del, 3.0, p.line2);
            }
            ui.painter().text(del.center(), egui::Align2::CENTER_CENTER, "×", egui::FontId::proportional(15.0), if del_r.hovered() { p.text } else { p.text2 });
            if del_r.clicked() {
                deleted = Some(*id);
            }
            self.layers.note_rect(format_args!("del{d}"), del);
            // A slow layer's Run or Stop, and its progress.
            let mut right = del.left() - 3.0;
            if l.filter.slow() {
                let status = self.layers.engine.run_status(BoxId(*id));
                let running = status.is_some_and(|x| x.running && x.current);
                let b = Rect::from_min_max(Pos2::new(right - 40.0, rect.center().y - 10.0), Pos2::new(right, rect.center().y + 10.0));
                let button = egui::Button::new(RichText::new(if running { "Stop" } else { "Run" }).size(11.0));
                if ui.put(b, button).clicked() {
                    if running {
                        self.layers.engine.stop_run(BoxId(*id));
                    } else {
                        self.layers.slow_issued.remove(&BoxId(*id));
                        self.layers.slow_want.insert(BoxId(*id));
                    }
                }
                right = b.left() - 3.0;
                // On a series: the whole run, beside Run (Run is this frame).
                let frames = self.shown.as_ref().map_or(1, |s| s.nframes);
                if frames > 1 {
                    let whole_key = self.layers.whole_key(k);
                    let whole = whole_key.is_some() && self.layers.whole == whole_key;
                    let going = whole && self.layers.video.status().is_some_and(|x| !x.finished);
                    let text = if !whole { format!("All {frames}") } else if self.layers.video.is_paused() { "Resume".to_string() } else { "Pause".to_string() };
                    if !whole || going {
                        let w = if whole { 52.0 } else { 46.0 };
                        let b = Rect::from_min_max(Pos2::new(right - w, rect.center().y - 10.0), Pos2::new(right, rect.center().y + 10.0));
                        if ui.put(b, egui::Button::new(RichText::new(text).size(11.0))).clicked() {
                            if !whole {
                                self.layers.engine.stop_run(BoxId(*id));
                                self.layers.whole = whole_key;
                                self.layers.dirty = true;
                            } else {
                                let paused = self.layers.video.is_paused();
                                self.layers.video.set_paused(!paused);
                            }
                        }
                        right = b.left() - 3.0;
                    }
                }
                if running {
                    // Moving while it runs: it redrew only when the mouse moved.
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
                    let fraction = self.layers.engine.run_detail(BoxId(*id)).map_or(0.0, |x| x.1);
                    let y = rect.bottom() - 1.0;
                    ui.painter().line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], Stroke::new(2.0, p.line2));
                    ui.painter().line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.left() + rect.width() * fraction, y)], Stroke::new(2.0, p.accent));
                }
            }
            // Name and short summary.
            let x = rect.left() + NAME_X;
            let clip = ui.painter().with_clip_rect(Rect::from_min_max(Pos2::new(x, rect.top()), Pos2::new(right.max(x + 10.0), rect.bottom())));
            let name = clip.layout_no_wrap(l.filter.name().to_string(), egui::FontId::proportional(12.5), if l.on { p.text } else { p.text3 });
            let name_w = name.size().x;
            clip.galley(Pos2::new(x, rect.center().y - name.size().y / 2.0), name, p.text);
            let has_run = l.filter.slow() && self.layers.engine.run_status(BoxId(*id)).is_some();
            let arrival = self.layers.follow.row_note(l.id, l.on, l.filter.slow(), has_run, self.layers.slow_want.contains(&BoxId(*id)));
            let running = l.filter.slow().then(|| self.layers.engine.run_stage(BoxId(*id))).flatten();
            let queued = l.filter.slow() && self.layers.engine.run_status(BoxId(*id)).is_some_and(|x| x.queued);
            let (sub, col) = match (self.layers.errors.get(id), arrival, running) {
                (Some(e), _, _) => (e.clone(), p.warn),
                (None, Some(t), _) => (t.to_string(), p.warn),
                (None, None, Some((stage, f, took))) => (run_text(queued, stage.as_deref(), f, took), p.text2),
                (None, None, None) => {
                    let mut text = l.filter.summary(&l.params, &self.layers.layer_input(k, *id, info));
                    // Blend's With, Mask's Apply to, Patch-PCA's Patches from: the filter read.
                    if let Some(w) = &l.with {
                        if let Some((name, _)) = self.layers.with_choices(k, *id).into_iter().find(|c| &c.1 == w) {
                            let name = name.trim_start_matches("After ").trim_end_matches(" (this filter's input)");
                            text = if text.is_empty() { name.to_string() } else { format!("{text} · {name}") };
                        }
                    }
                    (text, p.text3)
                }
            };
            clip.text(Pos2::new(x + name_w + 8.0, rect.center().y), egui::Align2::LEFT_CENTER, sub, egui::FontId::proportional(11.0), col);
            if row.clicked() {
                let m = ui.input(|i| i.modifiers);
                chosen = Some((*id, m.command || m.ctrl, m.shift));
            }
            if row.drag_started() {
                self.layers.drag_row = Some(*id);
            }
            if open {
                if let Some(area) = self.open_row(ui, k.0, *id, 12) {
                    self.layers.open_areas.push(area);
                }
            }
        }
        self.original_row(ui, k, info);
        // Dragging a row: show where it would land, and move it on release.
        if let Some(id) = self.layers.drag_row {
            if let Some(pos) = ui.ctx().pointer_latest_pos() {
                let slot = rows.iter().position(|r| pos.y < r.center().y).unwrap_or(rows.len());
                let y = if slot < rows.len() { rows[slot].top() - 1.0 } else { rows[rows.len() - 1].bottom() + 1.0 };
                let r = ui.max_rect();
                ui.painter().line_segment([Pos2::new(r.left(), y), Pos2::new(r.right(), y)], Stroke::new(2.0, p.accent));
                if ui.input(|i| i.pointer.any_released()) {
                    let n = ids.len();
                    let cur = ids.iter().position(|x| *x == id).unwrap_or(0);
                    let to_disp = if slot > cur { slot - 1 } else { slot };
                    if to_disp != cur {
                        self.layers.move_row(k, id, n - 1 - to_disp);
                        self.layers.dirty = true;
                    }
                    self.layers.drag_row = None;
                }
            }
            if !ui.input(|i| i.pointer.any_down()) {
                self.layers.drag_row = None;
            }
        }
        if let Some((id, on)) = toggled {
            self.layers.switch_row(k, id, on);
            self.layers.dirty = true;
        }
        if let Some(id) = folded {
            let now = self.layers.is_open(k.0, id);
            self.layers.set_open(k.0, id, !now);
        }
        if let Some(id) = deleted {
            self.layers.unpick_node(id);
            self.layers.remove_row(k, id);
            let left: Vec<u64> = self.layers.selection().into_iter().filter(|x| *x != id).collect();
            self.layers.set_selection(left);
            self.layers.dirty = true;
        } else if let Some((id, ctrl, shift)) = chosen {
            if ctrl && !shift && self.layers.has_selection() {
                // The second of two compared, as on the canvas.
                if let Some(out) = self.layers.row_output(id) {
                    self.layers.pick_second(out);
                }
            } else {
                let (s, anchor) = click_row(&self.layers.selection(), self.layers.anchor, id, ctrl, shift, &ids);
                self.layers.unpick();
                self.layers.select_clicked(s);
                self.layers.anchor = anchor;
            }
        }
    }

    /// The Original row at the bottom: the file's own image, which every layer starts from. It
    /// can't be switched off, moved or deleted. Selecting it shows the image as it is in the file.
    /// For a line that starts at a box (a Mix) it is that box: its name and summary, its fold
    /// arrow, and its settings under it when open; selecting it shows the box's result.
    fn original_row(&mut self, ui: &mut egui::Ui, k: (u64, usize), info: &ImageInfo) {
        let p = self.pal;
        let start = self.layers.line_start(k).and_then(|id| Some((id, self.start_name(k.0, id)?)));
        // A line that starts at the file's scan or a spectrum image is named by it.
        let output = self.layers.start_output_name(k);
        let (rect, row) = ui.allocate_exact_size(egui::vec2(ui.available_width(), ROW), Sense::click());
        self.layers.note_rect("original", rect);
        let selected = self.layers.original_selected();
        let painter = ui.painter();
        if selected {
            painter.rect_filled(rect, 4.0, p.accent_bg);
        } else if row.hovered() {
            painter.rect_filled(rect, 4.0, p.hover);
        }
        // A small picture frame where other rows have their eye.
        let icon = Rect::from_center_size(Pos2::new(rect.left() + 27.0, rect.center().y), egui::vec2(14.0, 11.0));
        painter.rect_stroke(icon, 1.5, Stroke::new(1.2, p.text2), egui::StrokeKind::Inside);
        painter.line_segment([icon.left_bottom() + egui::vec2(2.0, -2.0), icon.center() + egui::vec2(0.0, 1.0)], Stroke::new(1.0, p.text2));
        painter.line_segment([icon.center() + egui::vec2(0.0, 1.0), icon.right_bottom() + egui::vec2(-2.0, -2.0)], Stroke::new(1.0, p.text2));
        let x = rect.left() + NAME_X;
        let clip = ui.painter().with_clip_rect(rect);
        let name = clip.layout_no_wrap(start.as_ref().map(|s| s.1.as_str()).or(output.as_deref()).unwrap_or("Original").to_string(), egui::FontId::proportional(12.5), p.text);
        let name_w = name.size().x;
        clip.galley(Pos2::new(x, rect.center().y - name.size().y / 2.0), name, p.text);
        let sub = match &start {
            Some((id, _)) => self.start_summary(k.0, *id),
            None if output.is_some() => String::new(),
            None => info.channels.get(info.channel).cloned().unwrap_or_default(),
        };
        if !sub.is_empty() {
            clip.text(Pos2::new(x + name_w + 8.0, rect.center().y), egui::Align2::LEFT_CENTER, sub, egui::FontId::proportional(11.0), p.text3);
        }
        // A box's row folds out to its settings.
        let mut folded = None;
        if let Some((id, _)) = &start {
            let open = self.layers.is_open(k.0, *id);
            let fold = Rect::from_center_size(Pos2::new(rect.left() + 47.0, rect.center().y), egui::vec2(14.0, 22.0));
            let fold_r = ui.interact(fold, ui.scope_id().with(("fold", *id)), Sense::click());
            triangle(ui.painter(), fold.center(), if open { Dir::Down } else { Dir::Right }, 3.5, if fold_r.hovered() { p.text } else { p.text2 });
            self.layers.note_rect("fold_original", fold);
            if fold_r.clicked() {
                folded = Some((*id, open));
            }
        }
        if let Some((id, open)) = folded {
            self.layers.set_open(k.0, id, !open);
        }
        if let Some((id, _)) = start.as_ref().filter(|s| self.layers.is_open(k.0, s.0)) {
            if let Some(area) = self.open_row(ui, k.0, *id, 12) {
                self.layers.open_areas.push(area);
            }
        }
        if row.clicked() && folded.is_none() {
            if ui.input(|i| i.modifiers.command) && self.layers.has_selection() && !selected {
                if let Some(out) = self.layers.row_output(ORIGINAL) {
                    self.layers.pick_second(out);
                }
            } else {
                let now = if selected { Vec::new() } else { vec![ORIGINAL] };
                self.layers.unpick();
                self.layers.set_selection(now);
            }
        }
    }

    /// What the start of the list on screen is called: the box the line starts at, the scan or
    /// spectrum image it starts at, or the file's own image.
    pub(crate) fn original_label(&self) -> String {
        let Some(k) = self.layers.source.as_ref().map(|s| (s.id.0, s.id.1)) else { return "Original".to_string() };
        let boxed = self.layers.line_start(k).and_then(|id| self.start_name(k.0, id));
        boxed.or_else(|| self.layers.start_output_name(k)).unwrap_or_else(|| "Original".to_string())
    }

    /// The name of the box a line starts at.
    fn start_name(&self, file: u64, id: u64) -> Option<String> {
        match &self.layers.recipe(file)?.graph().node(BoxId(id))?.what {
            fsb_engine::graph::What::Box(def) => Some(def.name().to_string()),
            fsb_engine::graph::What::File(_) => None,
        }
    }

    /// What the box a line starts at is set to, in a few words.
    fn start_summary(&self, file: u64, id: u64) -> String {
        let Some(a) = self.layers.source.clone().and_then(|s| self.layers.asking(&s)) else { return String::new() };
        self.box_summary(file, BoxId(id), &a.shapes())
    }

    /// A box's settings, drawn in its open row or on its opened box: its main settings if it has
    /// the settings bar, otherwise all of them. `left` is the space before them. Changing them
    /// changes that filter only: the selection and the views stay as they are. Gives the area
    /// they take, as the drawing's own coordinates have it.
    pub(super) fn open_row(&mut self, ui: &mut egui::Ui, file: u64, id: u64, left: i8) -> Option<Rect> {
        let Some(mut o) = self.layers.box_at(file, id) else { return self.open_plain_row(ui, file, id, left) };
        let show = if o.has_more() { Show::Main } else { Show::All };
        let on_box = ui.ctx().layer_transform_to_global(ui.layer_id()).is_some();
        let label = edit_label(o.filter.as_ref(), &o.vals, &o.info).filter(|_| self.layers.solo() != Some(id));
        let inner = egui::Frame::NONE.inner_margin(egui::Margin { left, right: 2, top: 2, bottom: 4 }).show(ui, |ui| {
            if let Some(label) = label {
                let on = self.layers.edit == Some(id);
                let b = ui.selectable_label(on, label);
                self.layers.note_rect(format_args!("edit{id}"), ui.ctx().layer_transform_to_global(ui.layer_id()).map_or(b.rect, |t| t * b.rect));
                if b.clicked() {
                    self.layers.set_edit(if on { None } else { Some(id) });
                }
            }
            let mut t = self.layer_controls(ui, o.k, &o.info, o.id, &o.filter, &o.defs, &mut o.vals, show);
            if let Some(buttons) = super::filter_ui::of(o.filter.as_ref()).and_then(|x| x.buttons) {
                buttons(self, ui, &o);
            }
            // A box on the canvas has no row to hold Run: its settings do.
            if on_box && show == Show::Main && o.filter.slow() {
                let frames = self.shown.as_ref().map_or(1, |s| s.nframes);
                let frame = self.pic.frame.min(frames.saturating_sub(1));
                let runs = self.layers.on_list(o.k, BoxId(id));
                let pal = self.pal;
                t |= self.layers.slow_controls(ui, &pal, frames, frame, o.k, id, &o.filter.name().to_string(), &mut o.vals, true, runs);
            }
            t
        });
        self.apply_settings(&o, inner.inner);
        Some(inner.response.rect)
    }

    /// A box that is not a filter, opened out: its settings, a line for each wire that has settings,
    /// and for a box that saves the ending of its file's name.
    fn open_plain_row(&mut self, ui: &mut egui::Ui, file: u64, id: u64, left: i8) -> Option<Rect> {
        let PlainBox { def, mut vals, feeds } = self.layers.plain_box(file, id)?;
        let p = self.pal;
        let label = def.edit_label().filter(|_| self.layers.solo() != Some(id));
        let inner = egui::Frame::NONE.inner_margin(egui::Margin { left, right: 2, top: 2, bottom: 4 }).show(ui, |ui| {
            if let Some(label) = label {
                let on = self.layers.edit == Some(id);
                let b = ui.selectable_label(on, label);
                self.layers.note_rect(format_args!("edit{id}"), ui.ctx().layer_transform_to_global(ui.layer_id()).map_or(b.rect, |t| t * b.rect));
                if b.clicked() {
                    self.layers.set_edit(if on { None } else { Some(id) });
                }
            }
            self.layers.box_controls(ui, &p, file, id, &def, &feeds, &mut vals)
        });
        Some(inner.response.rect)
    }

    /// The selected layer, with what drawing its settings needs.
    pub(crate) fn open_layer(&self) -> Option<OpenLayer> {
        self.layer_at(self.layers.in_hand()?)
    }

    /// Layer `id` of the image the panel works on, with what drawing its settings needs.
    pub(crate) fn layer_at(&self, id: u64) -> Option<OpenLayer> {
        // Its own input's size and pixel size: a crop, bin or rotate below it changes them.
        self.layers.box_at(self.layers.source.as_ref()?.id.0, id)
    }

    /// The selected layer has a plot, measurements or tools of its own, so the settings bar shows.
    pub(crate) fn settings_bar_wanted(&self) -> bool {
        self.open_layer().is_some_and(|o| o.has_more()) || self.layers.bar_box().is_some()
    }

    /// The settings bar under the main view: the selected layer's settings other than its main
    /// ones, its plot and explanation, side by side.
    pub(crate) fn settings_bar(&mut self, ui: &mut egui::Ui) {
        // A box that is not a filter draws its own bar: the virtual detector's choice, or its settings.
        if let Some((file, id)) = self.layers.bar_box() {
            if self.layers.bar_is_detector(file, id) {
                return self.detector_bar(ui, file, id);
            }
            let p = self.pal;
            egui::ScrollArea::vertical().id_salt("box bar").auto_shrink([false, false]).show(ui, |ui| self.layers.bar_controls(ui, &p, file, id.0));
            return;
        }
        let Some(mut o) = self.open_layer() else { return };
        let p = self.pal;
        let out = egui::ScrollArea::vertical().id_salt("settings bar").auto_shrink([false, false]).show(ui, |ui| {
            ui.label(RichText::new(o.filter.name()).size(12.5).strong().color(p.text));
            ui.add_space(4.0);
            // After a run, the components first: what is tuned most then.
            let mut t = self.component_row(ui, &mut o).unwrap_or_default();
            t |= self.layer_controls(ui, o.k, &o.info, o.id, &o.filter, &o.defs, &mut o.vals, Show::Bar);
            t |= self.layer_tool_extras(ui, &mut o);
            t
        });
        self.apply_settings(&o, out.inner);
    }

    /// Keep settings changed in the row or the bar.
    pub(crate) fn apply_settings(&mut self, o: &OpenLayer, t: Touched) {
        if t.changed && self.layers.box_row(o.k.0, o.id).is_some() {
            // A box on the list on screen is changed through the list; any other where it is.
            if self.layers.on_list(o.k, BoxId(o.id)) {
                self.layers.set_params(o.k, o.id, o.vals.clone());
            } else {
                self.layers.set_box(o.k.0, o.id, o.vals.clone());
            }
            self.layers.dirty = true;
        }
        self.layers.dragging_slider |= t.dragging;
        self.layers.released |= t.released;
    }
}

impl super::LayerPanel {
    /// A filter's box anywhere in the file's graph, on the list on screen or not, with what
    /// drawing its settings needs: its own input's size and pixel size come from the graph.
    pub(crate) fn box_at(&self, file: u64, id: u64) -> Option<OpenLayer> {
        let src = self.source.as_ref().filter(|s| s.id.0 == file)?;
        let k = (file, src.id.1);
        let l = self.box_row(file, id)?;
        let info = self.layer_input(k, id, &src.info);
        Some(OpenLayer { k, id, filter: l.filter.clone(), defs: l.filter.params(&info), vals: l.params.clone(), info })
    }
}

/// A layer and what drawing its settings needs.
#[derive(Clone)]
pub(crate) struct OpenLayer {
    pub k: (u64, usize),
    pub id: u64,
    pub filter: Arc<dyn Filter>,
    pub defs: Vec<ParamDef>,
    pub vals: Params,
    pub info: ImageInfo,
}

impl OpenLayer {
    /// It has the settings bar ([`wants_bar`]).
    pub fn has_more(&self) -> bool {
        wants_bar(self.filter.as_ref(), &self.vals, &self.info)
    }
}

#[cfg(test)]
mod tests {
    use super::{run_text, wants_bar};
    use fsb_engine::filters::{ImageInfo, Layer, Registry};
    use std::time::Duration;

    #[test]
    fn only_filters_with_a_plot_measurements_or_tools_of_their_own_get_the_settings_bar() {
        let info = ImageInfo { w: 256, h: 256, ..Default::default() };
        let reg = Registry::builtin();
        let barred: Vec<&str> = reg.filters.iter().filter(|f| wants_bar(f.as_ref(), &Layer::new((*f).clone(), &info).params, &info)).map(|f| f.id()).collect();
        assert_eq!(barred, ["patch_pca", "fourier_noise", "bragg", "gpa", "scanlines", "mains"]);
    }

    #[test]
    fn a_running_layer_says_what_it_is_doing_how_far_and_how_long_is_left() {
        assert_eq!(run_text(false, Some("measuring"), 0.4, Duration::from_secs(8)), "Measuring · 40 % · 12 s left");
        // Too early to tell the time left.
        assert_eq!(run_text(false, None, 0.02, Duration::from_secs(1)), "Running · 2 %");
        assert_eq!(run_text(false, Some("solving"), 0.1, Duration::from_secs(60)), "Solving · 10 % · 9 min left");
        // Waiting its turn: no stage, no figure.
        assert_eq!(run_text(true, None, 0.0, Duration::from_secs(0)), "Waiting");
        assert_eq!(run_text(true, Some("measuring"), 0.4, Duration::from_secs(8)), "Waiting");
    }
}
