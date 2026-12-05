//! Picking on the scan image: a click picks a position, a drag a rectangle of them.

use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};

use super::{Around, FourDUi};
use crate::picture::pane::PanZoom;

impl FourDUi {
    /// On the scan image (`rect`, pan and zoom `view`): a click picks that position, whose pattern
    /// the pattern pane shows; a drag a rectangle of positions, whose patterns it sums; a click off
    /// the image all of them. True while a drag is picking.
    pub(super) fn scan_input(&mut self, env: &Around, ui: &egui::Ui, resp: &egui::Response, rect: Rect, view: &PanZoom) -> bool {
        // From the file's own shape while the patterns are being read.
        let Some(scan) = FourDUi::scan_dims(env) else { return false };
        let f = self;
        let at = |q: Pos2| view.to_image(rect, q);
        if let Some([dx, dy]) = f.scan_nudge.take() {
            if let Some(r) = f.pick {
                f.pick = Some(moved_cells(r, dx, dy, scan));
            }
        }
        let inside = |v: egui::Vec2| f.pick.is_some_and(|r| v.y >= r[0] as f32 && v.x >= r[1] as f32 && v.y < r[2] as f32 && v.x < r[3] as f32);
        // A press inside the rectangle picked moves it; elsewhere it draws a new one.
        if resp.drag_started_by(egui::PointerButton::Primary) {
            let start = ui.input(|i| i.pointer.press_origin()).filter(|q| rect.contains(*q)).map(at);
            match (start, f.pick) {
                (Some(v), Some(r)) if inside(v) => f.scan_move = Some((r, v)),
                _ => f.scan_drag = start,
            }
        }
        if let Some((r, a)) = f.scan_move {
            if let Some(q) = resp.interact_pointer_pos() {
                let d = at(q) - a;
                f.pick = Some(moved_cells(r, d.x.round() as i64, d.y.round() as i64, scan));
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.scan_move = None;
            }
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            return true;
        }
        if resp.hover_pos().map(at).is_some_and(inside) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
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

    /// The scan image's pan and zoom in scan positions, for an image `img_w` pixels across: one
    /// upsampled has several pixels a position. Kept for drawing the picks.
    pub(super) fn on_scan(&mut self, env: &Around, view: &PanZoom, img_w: usize) -> PanZoom {
        let k = match FourDUi::scan_dims(env) {
            Some(s) if s[1] > 0 && img_w > s[1] && img_w % s[1] == 0 => (img_w / s[1]) as f32,
            _ => 1.0,
        };
        self.scan_scale = k;
        scaled(view, k)
    }

    /// The scan positions picked, outlined on the scan image in `rect` (pan and zoom `pz`).
    pub(super) fn scan_draw(&self, ui: &egui::Ui, rect: Rect, pz: &PanZoom) {
        let Some([y0, x0, y1, x1]) = self.pick else { return };
        let pz = &scaled(pz, self.scan_scale);
        let r = Rect::from_min_max(pz.to_screen(rect, Vec2::new(x0 as f32, y0 as f32)), pz.to_screen(rect, Vec2::new(x1 as f32, y1 as f32)));
        outline(&ui.painter_at(rect), r);
    }
}

/// Pan and zoom `view` of an image `k` pixels a scan position, in scan positions.
fn scaled(view: &PanZoom, k: f32) -> PanZoom {
    if k > 1.0 { PanZoom { zoom: view.zoom * k, center: view.center / k, fit: view.fit } } else { *view }
}

/// The rectangle of scan positions between image points `a` and `b` (both included) on a scan of
/// `scan` positions: rows `[0]..[2]`, columns `[1]..[3]`.
pub(super) fn scan_cells(a: Vec2, b: Vec2, scan: [usize; 2]) -> [usize; 4] {
    let cell = |v: f32, n: usize| (v.floor().max(0.0) as usize).min(n.saturating_sub(1));
    let (x0, x1) = (cell(a.x.min(b.x), scan[1]), cell(a.x.max(b.x), scan[1]));
    let (y0, y1) = (cell(a.y.min(b.y), scan[0]), cell(a.y.max(b.y), scan[0]));
    [y0, x0, y1 + 1, x1 + 1]
}

/// Rectangle `r` of scan positions moved `dx` across and `dy` down, kept whole inside a scan of
/// `scan` positions.
pub(super) fn moved_cells(r: [usize; 4], dx: i64, dy: i64, scan: [usize; 2]) -> [usize; 4] {
    let (h, w) = (r[2] - r[0], r[3] - r[1]);
    let y = (r[0] as i64 + dy).clamp(0, scan[0].saturating_sub(h) as i64) as usize;
    let x = (r[1] as i64 + dx).clamp(0, scan[1].saturating_sub(w) as i64) as usize;
    [y, x, y + h, x + w]
}

/// A picked rectangle's outline, white on a dark edge, at least a few points across so that one
/// position or pixel shows when zoomed out.
pub(super) fn outline(painter: &egui::Painter, r: Rect) {
    let r = Rect::from_center_size(r.center(), r.size().max(Vec2::splat(5.0)));
    painter.rect_stroke(r, 0.0, Stroke::new(3.0, Color32::from_black_alpha(160)), egui::StrokeKind::Middle);
    painter.rect_stroke(r, 0.0, Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Middle);
}
