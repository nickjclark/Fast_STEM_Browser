//! Crop's own window code: a drag on its input (Before, or the left half of Split image) draws
//! the rectangle it keeps.

use fsb_engine::filters::Value;
use fsb_engine::filters::geometry::{HEIGHT, LEFT, TOP, WIDTH};
use eframe::egui::{self, Pos2};

use crate::graph::filter_ui::FilterUi;
use crate::graph::Touched;
use crate::graph::LayerPanel;
use crate::graph::around::Around;
use crate::tools::overlays::ImagePane;

pub(crate) const FILTER_UI: FilterUi = FilterUi { id: "crop", input: Some(LayerPanel::crop_input), edit: Some("Edit rectangle"), ..FilterUi::NONE };

/// The rectangle between two points of an image `w` x `h`, out to whole pixels and kept inside
/// it: left, top, width and height. `None` if it is less than two pixels either way.
pub(crate) fn drawn_rect(a: [f32; 2], b: [f32; 2], w: usize, h: usize) -> Option<[usize; 4]> {
    let cx = |v: f32| v.clamp(0.0, w as f32);
    let cy = |v: f32| v.clamp(0.0, h as f32);
    let (x0, x1) = (cx(a[0].min(b[0])).floor(), cx(a[0].max(b[0])).ceil());
    let (y0, y1) = (cy(a[1].min(b[1])).floor(), cy(a[1].max(b[1])).ceil());
    (x1 - x0 >= 2.0 && y1 - y0 >= 2.0).then_some([x0 as usize, y0 as usize, (x1 - x0) as usize, (y1 - y0) as usize])
}

impl LayerPanel {
    /// A left drag on the crop's input draws its rectangle; the other buttons still pan.
    fn crop_input(&mut self, _env: &Around, ui: &egui::Ui, resp: &egui::Response, pane: &ImagePane) -> bool {
        let Some(mut o) = self.open_layer() else { return false };
        if !pane.main || (pane.w, pane.h) != (o.info.w, o.info.h) {
            return false;
        }
        let id = egui::Id::unique("crop drawn from");
        let at = |q: Pos2| {
            let v = pane.view.to_image(pane.rect, q);
            [v.x, v.y]
        };
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(q) = ui.input(|i| i.pointer.press_origin()).filter(|q| pane.rect.contains(*q)) {
                ui.ctx().data_mut(|d| d.insert_temp(id, at(q)));
            }
        }
        let Some(a) = ui.ctx().data(|d| d.get_temp::<[f32; 2]>(id)) else { return false };
        let ended = resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down());
        if let Some(r) = resp.interact_pointer_pos().and_then(|q| drawn_rect(a, at(q), pane.w, pane.h)) {
            for (i, v) in [(LEFT, r[0]), (TOP, r[1]), (WIDTH, r[2]), (HEIGHT, r[3])] {
                o.vals[i] = Value::Num(v as f64);
            }
            // A quick preview while drawing, the full result once let go.
            self.apply_settings(&o, Touched { changed: true, dragging: !ended, released: ended });
        }
        if ended {
            ui.ctx().data_mut(|d| d.remove::<[f32; 2]>(id));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::drawn_rect;

    #[test]
    fn a_drawn_rectangle_is_whole_pixels_inside_the_image() {
        // Either way round, out to whole pixels.
        assert_eq!(drawn_rect([2.4, 3.6], [10.2, 8.1], 20, 10), Some([2, 3, 9, 6]));
        assert_eq!(drawn_rect([10.2, 8.1], [2.4, 3.6], 20, 10), Some([2, 3, 9, 6]));
        // Past the edge: up to it.
        assert_eq!(drawn_rect([-5.0, -5.0], [30.0, 4.0], 20, 10), Some([0, 0, 20, 4]));
        // A click is no rectangle.
        assert_eq!(drawn_rect([4.0, 4.0], [4.5, 4.2], 20, 10), None);
    }
}
