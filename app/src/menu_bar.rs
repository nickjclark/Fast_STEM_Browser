//! The menu bar at the top of the window, with the back and forward buttons.

use super::*;

impl App {
    pub(super) fn menu_bar(&mut self, ui: &mut egui::Ui) {
        use commands::Command as C;
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                self.item(ui, C::OpenFolder);
                self.item(ui, C::OpenFile);
                if self.prefs.remember {
                    ui.menu_button("Open recent", |ui| {
                        if self.prefs.recent.is_empty() {
                            ui.add_enabled(false, egui::Button::new("No recent folders"));
                        }
                        for d in self.prefs.recent.clone() {
                            if ui.button(d.to_string_lossy()).clicked() {
                                self.go(d);
                                ui.close();
                            }
                        }
                    });
                }
                self.item(ui, C::Refresh);
                ui.separator();
                self.item(ui, C::Save);
                self.item(ui, C::ExportTiff);
                self.item(ui, C::ExportPng);
                self.item(ui, C::ExportFigure);
                self.item(ui, C::ExportVideo);
                self.item(ui, C::Batch);
                ui.separator();
                self.item(ui, C::Settings);
                ui.separator();
                self.item(ui, C::Quit);
            });
            ui.menu_button("Edit", |ui| {
                self.item(ui, C::Undo);
                self.item(ui, C::Redo);
            });
            ui.menu_button("Image", |ui| {
                self.item(ui, C::Fit);
                self.item(ui, C::ActualPixels);
                self.item(ui, C::NextChannel);
                ui.separator();
                self.item(ui, C::Tick);
                self.item(ui, C::TickAllShown);
                self.item(ui, C::UntickAll);
            });
            ui.menu_button("View", |ui| {
                self.item(ui, C::LayoutBrowse);
                self.item(ui, C::LayoutGraph);
                if cfg!(target_os = "windows") {
                    self.item(ui, C::LayoutGraphWindow);
                }
            });
            ui.menu_button("Filters", |ui| {
                self.filter_list(ui);
                ui.separator();
                self.item(ui, C::KeepLayers);
                ui.separator();
                self.item(ui, C::SaveFilters);
                self.item(ui, C::LoadFilters);
                if self.prefs.remember {
                    ui.menu_button("Recent filters", |ui| {
                        let files: Vec<_> = self.prefs.recent_filters.iter().filter(|p| p.is_file()).cloned().collect();
                        if files.is_empty() {
                            ui.add_enabled(false, egui::Button::new("No recent filters"));
                        }
                        for f in files {
                            let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                            if ui.add_enabled(self.can_load_filters(), egui::Button::new(name)).on_hover_text(f.to_string_lossy()).clicked() {
                                self.filters_io.asked = Some(f);
                                ui.close();
                            }
                        }
                    });
                }
            });
            ui.menu_button("Help", |ui| {
                self.item(ui, C::KeyboardShortcuts);
                self.item(ui, C::CopyDiagnostics);
                self.item(ui, C::About);
            });
            // Undo and Redo, at the right end of the bar.
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                self.history_button(ui, C::Redo);
                self.history_button(ui, C::Undo);
            });
        });
    }

    /// An Undo or Redo button: a curved arrow, drawn (no font has one everywhere), greyed out
    /// when there is nothing to undo or redo.
    pub(super) fn history_button(&mut self, ui: &mut egui::Ui, c: commands::Command) {
        let p = self.pal;
        let enabled = self.can(c);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(32.0, 22.0), if enabled { egui::Sense::click() } else { egui::Sense::hover() });
        if enabled && resp.hovered() {
            ui.painter().rect_filled(rect, 3.0, p.hover);
        }
        let colour = if !enabled { p.text3 } else if resp.hovered() { p.text } else { p.text2 };
        let points = curved_arrow(rect.center(), 7.5, c == commands::Command::Undo);
        let stroke = egui::Stroke::new(2.0, colour);
        ui.painter().add(egui::Shape::line(points.0, stroke));
        ui.painter().add(egui::Shape::line(points.1.to_vec(), stroke));
        let label = if c == commands::Command::Undo { "Undo" } else { "Redo" };
        if resp.on_hover_text(label).clicked() {
            self.run(c, ui.ctx());
        }
    }
}

/// A curved arrow round `centre`: an arc over the top, its head at the left end for Undo
/// (`back`), at the right for Redo. The arc's points, and the head's three points.
pub(super) fn curved_arrow(centre: egui::Pos2, r: f32, back: bool) -> (Vec<egui::Pos2>, [egui::Pos2; 3]) {
    let side = if back { -1.0 } else { 1.0 };
    // From the far side's lower edge, over the top, ending a little below the middle on this side.
    let at = |deg: f32| {
        let t = deg.to_radians();
        egui::Pos2::new(centre.x - side * r * t.cos(), centre.y + 1.5 - r * t.sin())
    };
    let arc: Vec<egui::Pos2> = (0..=16).map(|i| at(-30.0 + 225.0 * i as f32 / 16.0)).collect();
    let tip = arc[arc.len() - 1];
    let dir = (tip - arc[arc.len() - 2]).normalized();
    let back_dir = -dir;
    let turn = |v: egui::Vec2, deg: f32| {
        let (s, c) = deg.to_radians().sin_cos();
        egui::Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
    };
    let head = [tip + turn(back_dir, 40.0) * 5.0, tip, tip + turn(back_dir, -40.0) * 5.0];
    (arc, head)
}
