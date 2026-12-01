//! Strain (GPA)'s reference area: the rectangle of the image whose typical lattice strain is
//! measured against, drawn on the image. Stored in the filter's hidden Reference setting as
//! fractions of the image (`fsb_engine::layers::gpa`); empty is the whole image.
//!
//! Area in the settings bar arms a drag on the image, which draws the rectangle; the drag after
//! that pans again. Whole image clears it.

use fsb_engine::layers::Value;
use fsb_engine::layers::gpa::REFERENCE;
use eframe::egui::{self, Color32, Pos2, Rect, RichText};

use super::filter_ui::FilterUi;
use super::rows::OpenLayer;
use super::Touched;
use crate::App;
use crate::picture::display::Slot;
use crate::tools::overlays::ImagePane;
use crate::tools::overlays::shapes::{self, ShapeKind};

#[derive(Default)]
pub(crate) struct GpaUi {
    /// The next drag on the image draws the reference area.
    armed: bool,
    /// The corners of the one being drawn, in image pixels.
    drawing: Option<([f64; 2], [f64; 2])>,
}

/// The reference area set, as fractions [left, top, right, bottom].
fn area_of(vals: &[Value]) -> Option<[f64; 4]> {
    let Some(Value::Weights(r)) = vals.get(REFERENCE) else { return None };
    let [a, b, c, d] = r[..] else { return None };
    Some([a, b, c, d])
}

/// Corners in image pixels to fractions of a `w` x `h` image, in order, inside it.
fn fractions(a: [f64; 2], b: [f64; 2], w: usize, h: usize) -> [f64; 4] {
    let (fw, fh) = (w.max(1) as f64, h.max(1) as f64);
    let f = |v: f64, n: f64| (v / n).clamp(0.0, 1.0);
    [f(a[0].min(b[0]), fw), f(a[1].min(b[1]), fh), f(a[0].max(b[0]), fw), f(a[1].max(b[1]), fh)]
}

/// The window's extras for Strain (GPA).
pub(super) const FILTER_UI: FilterUi = FilterUi { id: "gpa", rows: Some(App::gpa_rows), ..FilterUi::NONE };

impl App {
    fn gpa_open(&self) -> Option<OpenLayer> {
        self.open_layer().filter(|o| o.filter.id() == "gpa")
    }

    /// The settings bar's Reference row. Returns true if the setting changed.
    pub(crate) fn gpa_rows(&mut self, ui: &mut egui::Ui, o: &mut OpenLayer) -> bool {
        let p = self.pal;
        let small = |t: &str| RichText::new(t).size(12.0);
        let set = area_of(&o.vals);
        let mut edited = false;
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(small("Reference").color(p.text2));
            let g = &mut self.layers.extras.gpa;
            if ui.selectable_label(set.is_none() && !g.armed, small("Whole image")).clicked() {
                g.armed = false;
                g.drawing = None;
                if set.is_some() {
                    o.vals[REFERENCE] = Value::Weights(vec![]);
                    edited = true;
                }
            }
            if ui.selectable_label(set.is_some() || g.armed, small("Area")).clicked() {
                g.armed = true;
            }
            if g.armed {
                ui.label(small("Drag on the image").color(p.text3));
            } else if let Some(r) = set {
                ui.label(small(&format!("{:.0} × {:.0} px", (r[2] - r[0]) * o.info.w as f64, (r[3] - r[1]) * o.info.h as f64)).color(p.text2));
            }
        });
        edited
    }

    /// A drag on the image while Area is armed draws the reference area. True if it took the
    /// drag, so the image doesn't pan.
    pub(crate) fn gpa_reference_input(&mut self, ui: &egui::Ui, resp: &egui::Response, pane: &ImagePane) -> bool {
        if !pane.main || !self.layers.extras.gpa.armed {
            return false;
        }
        let Some(mut o) = self.gpa_open() else {
            self.layers.extras.gpa = GpaUi::default();
            return false;
        };
        let at = |q: Pos2| {
            let v = pane.view.to_image(pane.rect, q);
            [v.x as f64, v.y as f64]
        };
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(q) = ui.input(|i| i.pointer.press_origin()).filter(|q| pane.rect.contains(*q)) {
                self.layers.extras.gpa.drawing = Some((at(q), at(q)));
            }
        }
        let Some((a, _)) = self.layers.extras.gpa.drawing else {
            // Armed, not yet drawing: a press here is the start of the drag, not a pan.
            return resp.is_pointer_button_down_on();
        };
        if let Some(q) = resp.interact_pointer_pos() {
            self.layers.extras.gpa.drawing = Some((a, at(q)));
        }
        let ended = resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down());
        if ended {
            let g = &mut self.layers.extras.gpa;
            if let Some((a, b)) = g.drawing.take() {
                // At least a few pixels each way, or it was a click.
                if (a[0] - b[0]).abs() >= 4.0 && (a[1] - b[1]).abs() >= 4.0 {
                    g.armed = false;
                    o.vals[REFERENCE] = Value::Weights(fractions(a, b, pane.w, pane.h).to_vec());
                    self.apply_settings(&o, Touched::SET);
                }
            }
        }
        true
    }

    /// The reference area on the image while Strain (GPA) is selected, and the one being drawn.
    pub(crate) fn gpa_reference_draw(&self, ui: &egui::Ui, pane: &ImagePane) {
        if !pane.main {
            return;
        }
        let Some(o) = self.gpa_open() else { return };
        let (w, h) = (pane.w as f64, pane.h as f64);
        let corners = match (self.layers.extras.gpa.drawing, area_of(&o.vals)) {
            (Some((a, b)), _) => [a, b],
            (None, Some(r)) => [[r[0] * w, r[1] * h], [r[2] * w, r[3] * h]],
            (None, None) => return,
        };
        let painter = ui.painter_at(pane.rect);
        let colour = crate::filters::layer_views::contrast_colour(self.disp.shown(Slot::Image));
        let to_scr = |p: [f64; 2]| pane.view.to_screen(pane.rect, egui::vec2(p[0] as f32, p[1] as f32));
        shapes::draw(&painter, ShapeKind::Rect, &corners, &to_scr, colour, 1.4, false, false);
        let r = Rect::from_two_pos(to_scr(corners[0]), to_scr(corners[1]));
        let g = painter.layout_no_wrap("Reference".into(), egui::FontId::proportional(11.5), Color32::WHITE);
        let at = Pos2::new(r.left().max(pane.rect.left() + 2.0), (r.top() - g.size().y - 5.0).max(pane.rect.top() + 2.0));
        painter.rect_filled(Rect::from_min_size(at, g.size() + egui::vec2(6.0, 3.0)), 2.0, Color32::from_black_alpha(170));
        painter.galley(at + egui::vec2(3.0, 1.0), g, Color32::WHITE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drawn_area_is_stored_in_order_and_inside_the_image() {
        // Drawn from the bottom right to the top left, partly off the image.
        assert_eq!(fractions([150.0, 90.0], [-20.0, 10.0], 100, 100), [0.0, 0.1, 1.0, 0.9]);
        assert_eq!(fractions([25.0, 50.0], [75.0, 100.0], 100, 200), [0.25, 0.25, 0.75, 0.5]);
        let vals = vec![Value::Choice(2), Value::Num(0.1), Value::Weights(vec![]), Value::Num(0.0), Value::Weights(vec![0.1, 0.2, 0.3, 0.4])];
        assert_eq!(area_of(&vals), Some([0.1, 0.2, 0.3, 0.4]));
        let none = vec![Value::Choice(2), Value::Num(0.1), Value::Weights(vec![]), Value::Num(0.0), Value::Weights(vec![])];
        assert_eq!(area_of(&none), None);
    }
}
