//! The settings of a Save box: its format and the ending of its file's name. Boxes have no
//! settings of their own on the canvas yet, so a Save box selected alone shows them in a small
//! window.

use eframe::egui::{self, RichText};
use fsb_engine::graph::{BoxId, SaveAs, What};
use fsb_engine::layers::Value;

use crate::App;

impl App {
    /// A box that saves, selected alone: its format and the ending of its file's name.
    pub(crate) fn save_box_window(&mut self, ctx: &egui::Context) {
        let Some(file) = self.shown.as_ref().map(|s| s.key) else { return };
        let selection = self.layers.selection();
        let [one] = selection.as_slice() else { return };
        let id = BoxId(*one);
        let Some(g) = self.layers.recipe(file).map(|r| r.graph()) else { return };
        let Some(node) = g.node(id) else { return };
        let What::Box(def) = &node.what else { return };
        let Some(how) = def.saves_as(&node.v) else { return };
        let (names, default, mut label) = (def.params(&[]).first().and_then(|d| if let fsb_engine::layers::Kind::Choice(n) = &d.kind { Some(*n) } else { None }).unwrap_or(&[]), g.default_ending(id), node.label.clone());
        let mut format = node.v.first().map_or(0, |v| v.choice());
        let (was_format, was_label) = (format, label.clone());
        let p = self.pal;
        let ext = match how {
            SaveAs::Hspy => "hspy",
            SaveAs::Tiff => "tif",
            SaveAs::Png => "png",
        };
        egui::Window::new("Save box").collapsible(false).resizable(false).anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(-12.0, -40.0)).show(ctx, |ui| {
            egui::ComboBox::from_label("Format").selected_text(names.get(format).copied().unwrap_or("")).show_ui(ui, |ui| {
                for (i, n) in names.iter().enumerate() {
                    ui.selectable_value(&mut format, i, *n);
                }
            });
            ui.horizontal(|ui| {
                ui.label("Name");
                ui.label(RichText::new("name").color(p.text3));
                ui.add(egui::TextEdit::singleline(&mut label).hint_text(default.as_str()).desired_width(110.0));
                ui.label(RichText::new(format!(".{ext}")).color(p.text3));
            });
        });
        if format != was_format {
            self.layers.set_box(file, id.0, vec![Value::Choice(format)]);
        }
        if label != was_label {
            self.layers.set_box_label(file, id.0, label);
        }
    }
}
