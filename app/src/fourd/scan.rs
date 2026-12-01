//! Picking on the scan image: a click picks a position, a drag a rectangle of them.

use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};

use crate::App;
use crate::picture::pane::PanZoom;

impl App {
    /// On the scan image (`rect`, pan and zoom `view`): a click picks that position, whose pattern
    /// the pattern pane shows; a drag a rectangle of positions, whose patterns it sums; a click off
    /// the image all of them. True while a drag is picking.
    pub(crate) fn fourd_scan_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, view: &PanZoom) -> bool {
        let f = &mut self.fourd;
        // From the file's own shape while the patterns are being read.
        let Some(scan) = f.s.held.as_ref().map(|h| h.scan).or(f.s.cube.as_ref().map(|c| c.scan)) else { return false };
        let at = |q: Pos2| view.to_image(rect, q);
        if resp.drag_started_by(egui::PointerButton::Primary) {
            f.scan_drag = ui.input(|i| i.pointer.press_origin()).filter(|q| rect.contains(*q)).map(at);
        }
        if let Some(a) = f.scan_drag {
            if let Some(q) = resp.interact_pointer_pos() {
                f.pick = Some(scan_cells(a, at(q), scan));
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.scan_drag = None;
            }
            return true;
        }
        if resp.clicked() {
            if let Some(v) = resp.interact_pointer_pos().map(at) {
                let on = v.x >= 0.0 && v.y >= 0.0 && v.x < scan[1] as f32 && v.y < scan[0] as f32;
                f.pick = on.then(|| scan_cells(v, v, scan));
            }
        }
        false
    }

    /// The scan positions picked, outlined on the scan image in `rect` (pan and zoom `pz`).
    pub(crate) fn fourd_scan_draw(&self, ui: &egui::Ui, rect: Rect, pz: &PanZoom) {
        let Some([y0, x0, y1, x1]) = self.fourd.pick else { return };
        let r = Rect::from_min_max(pz.to_screen(rect, Vec2::new(x0 as f32, y0 as f32)), pz.to_screen(rect, Vec2::new(x1 as f32, y1 as f32)));
        outline(&ui.painter_at(rect), r);
    }
}

/// The rectangle of scan positions between image points `a` and `b` (both included) on a scan of
/// `scan` positions: rows `[0]..[2]`, columns `[1]..[3]`.
pub(super) fn scan_cells(a: Vec2, b: Vec2, scan: [usize; 2]) -> [usize; 4] {
    let cell = |v: f32, n: usize| (v.floor().max(0.0) as usize).min(n.saturating_sub(1));
    let (x0, x1) = (cell(a.x.min(b.x), scan[1]), cell(a.x.max(b.x), scan[1]));
    let (y0, y1) = (cell(a.y.min(b.y), scan[0]), cell(a.y.max(b.y), scan[0]));
    [y0, x0, y1 + 1, x1 + 1]
}

/// A picked rectangle's outline, white on a dark edge, at least a few points across so that one
/// position or pixel shows when zoomed out.
pub(super) fn outline(painter: &egui::Painter, r: Rect) {
    let r = Rect::from_center_size(r.center(), r.size().max(Vec2::splat(5.0)));
    painter.rect_stroke(r, 0.0, Stroke::new(3.0, Color32::from_black_alpha(160)), egui::StrokeKind::Middle);
    painter.rect_stroke(r, 0.0, Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Middle);
}
