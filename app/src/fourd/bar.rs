//! Along the panes: each pane's own buttons, which `picture/side_view.rs` lays out, and the
//! settings bar of a virtual detector.

use eframe::egui::{self, RichText};
use fsb_engine::fourd::boxes::VirtualDetector;
use fsb_engine::graph::BoxId;

use super::around::{Around, Event};
use super::{FourDUi, NewDet};
use crate::picture::panel::Picture;

impl FourDUi {
    /// A pane's own buttons, right to left after the image's 1:1 and Fit: the pattern's Profiles,
    /// Log, 1:1 and Fit (`pattern`); then Sum, back to the sum of all the patterns when a position
    /// or rectangle picked on the scan image is shown.
    pub(super) fn corner(&mut self, pic: &mut Picture, ui: &mut egui::Ui, pattern: bool) {
        if !pattern {
            return;
        }
        let ppp = ui.ctx().pixels_per_point();
        ui.toggle_value(&mut self.profiles, "Profiles").on_hover_text("Radial and angle profiles");
        let mut show = !self.hide_mask;
        if ui.toggle_value(&mut show, "Mask").on_hover_text("Pixels left out").changed() {
            self.hide_mask = !show;
        }
        ui.toggle_value(&mut pic.disp.pattern.log, "Log");
        if ui.small_button("1:1").clicked() {
            self.pz.actual_pixels(ppp);
        }
        if ui.small_button("Fit").clicked() {
            self.pz.fit = true;
        }
        if self.pick.is_some() && ui.small_button("Sum").on_hover_text("The sum of all the patterns").clicked() {
            self.pick = None;
        }
    }

    /// The settings bar of a virtual detector: the ready-made detectors, then the shapes to draw on
    /// the pattern. A ready-made one is set at once; a shape arms a tool and the box's settings are
    /// written as it is drawn.
    pub(super) fn detector_bar(&mut self, env: &Around, ui: &mut egui::Ui, file: u64, id: BoxId) {
        let p = env.pal;
        let Some(mut params) = env.layers.box_params(file, id) else { return };
        let choice = VirtualDetector::choice(&params);
        ui.label(RichText::new("Virtual detector").size(12.5).strong().color(p.text));
        ui.add_space(4.0);
        let mut set = None;
        ui.horizontal(|ui| {
            for (i, name) in VirtualDetector::DETECTORS.iter().enumerate().take(5) {
                let b = ui.selectable_label(choice == i && self.tool.is_none(), *name);
                env.layers.note_rect(format_args!("4d_det_{name}"), b.rect);
                if b.clicked() {
                    set = Some(i);
                }
            }
        });
        let mut arm = None;
        ui.horizontal(|ui| {
            for t in NewDet::ALL {
                let current = self.tool.is_none() && choice == t.choice();
                if ui.selectable_label(self.tool == Some(t) || current, t.name()).clicked() {
                    arm = Some(t);
                }
            }
        });
        let live = env.layers.view_detector().is_some_and(|d| d.1 == id);
        // Upsample, for a detector inside the bright disc added as an image.
        let mut up = None;
        if !live && VirtualDetector::can_upsample(&params) {
            let now = params.get(VirtualDetector::UPSAMPLE).map_or(0, |v| v.choice());
            ui.horizontal(|ui| {
                ui.label("Upsample").on_hover_text("A grid finer than the scan, from the parallax shifts");
                for (i, name) in VirtualDetector::UPSAMPLE_CHOICES.iter().enumerate() {
                    if ui.selectable_label(now == i, *name).clicked() && now != i {
                        up = Some(i);
                    }
                }
            });
        }
        if live {
            ui.add_space(4.0);
            let b = ui.button("Add as image").on_hover_text("This detector's image as a row of the Filters list");
            env.layers.note_rect("4d_add_image", b.rect);
            if b.clicked() {
                self.tool = None;
                self.poly = None;
                self.tell(Event::AddDetector);
            }
        }
        if let Some(i) = up {
            VirtualDetector::set_upsample(&mut params, i);
            self.tell(Event::SetBox(file, id.0, params));
            self.tell(Event::PaneChanged { dragging: false, released: true });
        } else if let Some(i) = set {
            VirtualDetector::set_choice(&mut params, i);
            self.tool = None;
            self.poly = None;
            self.tell(Event::SetBox(file, id.0, params));
            self.tell(Event::PaneChanged { dragging: false, released: true });
        } else if let Some(t) = arm {
            self.tool = if self.tool == Some(t) { None } else { Some(t) };
            self.poly = None;
        }
    }
}
