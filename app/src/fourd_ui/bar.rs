//! Along the panes: the work going on, the components' strip, and each pane's own buttons.

use std::sync::atomic::Ordering;
use std::time::Duration;

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke};
use fsb_engine::fourd::reduce::Method;
use fsb_engine::fourd::session::{Bar, Source};

use super::PICKED;
use super::pattern::component_picture;
use crate::App;

impl App {
    /// Work going on in the background, at the bottom left of `rect`: how far it has got, with a
    /// Stop button each.
    pub(crate) fn fourd_jobs(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let f = &mut self.fourd;
        // Full-size results being made: no fraction to show.
        let full = f.full_job.iter().zip(["Making the image at full size", "Summing the patterns at full size"]).filter_map(|(j, what)| j.as_ref().map(|j| Bar { frac: -1.0, what: what.to_string(), stop: Some(j.task.flag()) }));
        let jobs = f.s.bars(full);
        let note = f.s.failures();
        if jobs.is_empty() && note.is_none() {
            return;
        }
        let busy = !jobs.is_empty();
        let h = 26.0 * jobs.len() as f32 + 8.0 + if note.is_some() { 34.0 } else { 0.0 };
        let area = Rect::from_min_size(Pos2::new(rect.left() + 8.0, rect.bottom() - h - 8.0), egui::vec2(360.0_f32.min(rect.width() - 16.0), h));
        ui.painter().rect_filled(area, 4.0, Color32::from_black_alpha(170));
        ui.scope_builder(egui::UiBuilder::new().max_rect(area.shrink(4.0)), |ui| {
            if let Some(n) = &note {
                ui.add(egui::Label::new(RichText::new(n).size(11.0).color(p.warn)).wrap());
            }
            for Bar { frac: fr, what, stop } in jobs {
                ui.horizontal(|ui| {
                    let bar = if fr < 0.0 {
                        egui::ProgressBar::new(0.0).animate(true).text(RichText::new(what).size(11.5))
                    } else {
                        egui::ProgressBar::new(fr).text(RichText::new(format!("{what}  {:.0} %", fr * 100.0)).size(11.5))
                    };
                    ui.add(bar.desired_width(ui.available_width() - 50.0));
                    if let Some(stop) = stop.filter(|s| !s.load(Ordering::Relaxed)) {
                        if ui.small_button("Stop").clicked() {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        if busy {
            ui.ctx().request_repaint_after(Duration::from_millis(150));
        }
    }

    /// The components as a strip in `rect`, scrolling left and right: each one's pattern, number
    /// and share. Clicking one shows its map and pattern.
    pub(crate) fn fourd_strip(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let f = &mut self.fourd;
        let Some(r) = f.s.comps.clone() else { return };
        ui.painter().rect_filled(rect, 0.0, p.bg2);
        if f.comp_tex.len() != r.patterns.len() {
            f.comp_tex = r.patterns.iter().enumerate().map(|(i, pat)| ui.ctx().load_texture(format!("4d comp {i}"), component_picture(pat, r.det, r.method == Method::Pca), egui::TextureOptions::LINEAR)).collect();
        }
        let side = (rect.height() - 22.0).max(24.0);
        ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink2(egui::vec2(8.0, 3.0))), |ui| {
            egui::ScrollArea::horizontal().id_salt("4d comps").auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (i, t) in f.comp_tex.iter().enumerate() {
                        let on = f.s.source == Source::Component(i);
                        ui.vertical(|ui| {
                            let (sq, resp) = ui.allocate_exact_size(egui::vec2(side, side), Sense::click());
                            ui.painter().image(t.id(), sq, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                            if on {
                                ui.painter().rect_stroke(sq, 0.0, Stroke::new(2.0, p.accent), egui::StrokeKind::Outside);
                            }
                            if resp.clicked() {
                                f.s.source = Source::Component(i);
                            }
                            ui.label(RichText::new(format!("{}  {:.1} %", i + 1, r.weight.get(i).copied().unwrap_or(0.0) * 100.0)).size(10.5).color(if on { p.text } else { p.text2 }));
                        });
                    }
                });
            });
        });
    }

    /// A pane's own Fit and 1:1 (and Log and Profiles, for the pattern), at its top right.
    pub(crate) fn fourd_corner(&mut self, ui: &mut egui::Ui, rect: Rect, pattern: bool) {
        // The scan pane's buttons sit left of Swap, which is drawn in the main area's top right
        // corner: under it, a click on 1:1 swapped in the FFT.
        let right = if pattern { rect.right() } else { rect.right() - 52.0 };
        let width = if pattern { 262.0 } else { 136.0 };
        let area = Rect::from_min_size(Pos2::new(right - width, rect.top() + 6.0), egui::vec2(width - 6.0, 22.0));
        let ppp = ui.ctx().pixels_per_point();
        ui.scope_builder(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
            if pattern {
                ui.toggle_value(&mut self.fourd.profiles, "Profiles").on_hover_text("Radial and angle profiles");
                ui.toggle_value(&mut self.disp.pattern.log, "Log");
            }
            if ui.small_button("1:1").clicked() {
                if pattern {
                    self.fourd.pz.actual_pixels(ppp);
                } else {
                    self.im.actual_pixels(ppp);
                }
            }
            if ui.small_button("Fit").clicked() {
                if pattern {
                    self.fourd.pz.fit = true;
                } else {
                    self.im.fit = true;
                }
            }
            // Back to the sum, when something picked on the other pane is shown.
            let f = &mut self.fourd;
            let sum = if pattern { f.pick.is_some() } else { f.s.held.is_some() && !f.shows_sum() };
            if sum && ui.small_button("Sum").on_hover_text(if pattern { "The sum of all the patterns" } else { "Each pattern's sum" }).clicked() {
                if pattern {
                    f.pick = None;
                } else {
                    (f.active, f.pat_pick, f.s.source) = (PICKED, None, Source::Detector);
                }
            }
        });
    }
}
