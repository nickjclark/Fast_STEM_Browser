//! Along the panes: each pane's own buttons, which `picture/side_view.rs` lays out, and the
//! settings bar of a virtual detector.

use eframe::egui::{self, RichText};
use fsb_engine::fourd::boxes::VirtualDetector;
use fsb_engine::graph::BoxId;
use fsb_engine::filters::Value;

use super::NewDet;
use crate::App;

impl App {
    /// A pane's own buttons, right to left after the image's 1:1 and Fit: the pattern's Profiles,
    /// Log, 1:1 and Fit (`pattern`); then Sum, back to the sum of all the patterns when a position
    /// or rectangle picked on the scan image is shown.
    pub(crate) fn fourd_corner(&mut self, ui: &mut egui::Ui, pattern: bool) {
        if !pattern {
            return;
        }
        let ppp = ui.ctx().pixels_per_point();
        ui.toggle_value(&mut self.fourd.profiles, "Profiles").on_hover_text("Radial and angle profiles");
        ui.toggle_value(&mut self.pic.disp.pattern.log, "Log");
        if ui.small_button("1:1").clicked() {
            self.fourd.pz.actual_pixels(ppp);
        }
        if ui.small_button("Fit").clicked() {
            self.fourd.pz.fit = true;
        }
        if self.fourd.pick.is_some() && ui.small_button("Sum").on_hover_text("The sum of all the patterns").clicked() {
            self.fourd.pick = None;
        }
    }

    /// The settings bar of a virtual detector: the ready-made detectors, then the shapes to draw on
    /// the pattern. A ready-made one is set at once; a shape arms a tool and the box's settings are
    /// written as it is drawn.
    pub(crate) fn detector_bar(&mut self, ui: &mut egui::Ui, file: u64, id: BoxId) {
        let p = self.pal;
        let Some(mut params) = self.layers.box_params(file, id) else { return };
        let choice = VirtualDetector::choice(&params);
        ui.label(RichText::new("Virtual detector").size(12.5).strong().color(p.text));
        ui.add_space(4.0);
        let mut set = None;
        ui.horizontal(|ui| {
            for (i, name) in VirtualDetector::DETECTORS.iter().enumerate().take(5) {
                let b = ui.selectable_label(choice == i && self.fourd.tool.is_none(), *name);
                self.layers.note_rect(format_args!("4d_det_{name}"), b.rect);
                if b.clicked() {
                    set = Some(i);
                }
            }
        });
        let mut arm = None;
        ui.horizontal(|ui| {
            for t in NewDet::ALL {
                let current = self.fourd.tool.is_none() && choice == t.choice();
                if ui.selectable_label(self.fourd.tool == Some(t) || current, t.name()).clicked() {
                    arm = Some(t);
                }
            }
        });
        if let Some(i) = set {
            params[VirtualDetector::DETECTOR] = Value::Choice(i);
            params[VirtualDetector::SHAPE] = Value::Weights(Vec::new());
            self.fourd.tool = None;
            self.fourd.poly = None;
            self.layers.set_box(file, id.0, params);
            self.layers.pane_changed(false, true);
        } else if let Some(t) = arm {
            self.fourd.tool = if self.fourd.tool == Some(t) { None } else { Some(t) };
            self.fourd.poly = None;
        }
    }
}
