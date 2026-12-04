//! The FFT region: a square on the image that the FFT is taken from, or the disc inside that
//! square (`round`), taken through a round window. It can be slid and resized on the image, and
//! carries over between files. It lasts for the session, in memory only. It is drawn with the
//! shapes every region tool uses (`overlays/shapes.rs`). A polygon isn't offered: its sharp edge
//! would put streaks across the FFT.

use fsb_engine::fmt_len;
use fsb_engine::filters::fft_view::Area;
use eframe::egui::{self, Color32, CursorIcon, Pos2, Rect};

use crate::tools::around::Around;
use crate::tools::overlays::scene::{self, LabelBox, Mark, Marks, Place};
use crate::tools::overlays::shapes::ShapeKind;
use crate::picture::pane::PanZoom;

/// Smallest side of the region, in pixels.
pub const SMALLEST: usize = 32;
/// How near an edge or corner the pointer must be to take hold of it, in screen points.
const GRAB: f32 = 7.0;

/// Which part of the region is held: -1, 0 or 1 along each axis. (0, 0) is the middle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Grip(pub i8, pub i8);

/// Where the region is, independent of any one image.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub on: bool,
    /// The disc inside the square, not the square.
    pub round: bool,
    /// Its centre, as a fraction of the image's width and height.
    centre: [f64; 2],
    /// Its side as a fraction of the image's shorter side, and in nm if the image was calibrated.
    side_frac: f64,
    side_nm: Option<f64>,
    held: Option<Grip>,
}

impl Default for Region {
    fn default() -> Self {
        Region { on: false, round: false, centre: [0.5, 0.5], side_frac: 0.5, side_nm: None, held: None }
    }
}

impl Region {
    /// A sliding or resizing drag is under way.
    pub fn held(&self) -> bool {
        self.held.is_some()
    }

    /// The square on an image of this size: the same relative place and, when both images are
    /// calibrated, the same size in nm. Otherwise the same fraction of the image.
    pub fn area(&self, w: usize, h: usize, nm_per_px: Option<f64>) -> Area {
        let short = w.min(h);
        let wanted = match (self.side_nm, nm_per_px) {
            (Some(s), Some(nm)) if nm > 0.0 => s / nm,
            _ => self.side_frac * short as f64,
        };
        let side = (wanted.round() as usize).clamp(SMALLEST.min(short), short);
        let place = |c: f64, n: usize| ((c * n as f64 - side as f64 / 2.0).round().max(0.0) as usize).min(n - side);
        Area { x0: place(self.centre[0], w), y0: place(self.centre[1], h), w: side, h: side }
    }

    /// Remember this square as the region.
    fn set(&mut self, a: Area, w: usize, h: usize, nm_per_px: Option<f64>) {
        self.centre = [(a.x0 as f64 + a.w as f64 / 2.0) / w as f64, (a.y0 as f64 + a.h as f64 / 2.0) / h as f64];
        self.side_frac = a.w as f64 / w.min(h) as f64;
        self.side_nm = nm_per_px.map(|nm| a.w as f64 * nm);
    }
}

/// The square after moving a grip by a drag to image position `p`.
pub fn dragged(a: Area, grip: Grip, p: [f64; 2], delta: [f64; 2], w: usize, h: usize) -> Area {
    let short = w.min(h);
    if grip == Grip(0, 0) {
        let x = (a.x0 as f64 + delta[0]).round().clamp(0.0, (w - a.w) as f64) as usize;
        let y = (a.y0 as f64 + delta[1]).round().clamp(0.0, (h - a.h) as f64) as usize;
        return Area { x0: x, y0: y, ..a };
    }
    // The opposite side or corner stays where it is.
    let (x0, y0, x1, y1) = (a.x0 as f64, a.y0 as f64, (a.x0 + a.w) as f64, (a.y0 + a.h) as f64);
    let (ax, ay) = (if grip.0 > 0 { x0 } else { x1 }, if grip.1 > 0 { y0 } else { y1 });
    let by_x = if grip.0 > 0 { p[0] - ax } else { ax - p[0] };
    let by_y = if grip.1 > 0 { p[1] - ay } else { ay - p[1] };
    let wanted = match (grip.0 != 0, grip.1 != 0) {
        (true, true) => by_x.max(by_y),
        (true, false) => by_x,
        _ => by_y,
    };
    // As large as fits against the fixed side.
    let room_x = if grip.0 > 0 { w as f64 - ax } else if grip.0 < 0 { ax } else { short as f64 };
    let room_y = if grip.1 > 0 { h as f64 - ay } else if grip.1 < 0 { ay } else { short as f64 };
    let side = (wanted.min(room_x).min(room_y).round() as usize).clamp(SMALLEST.min(short), short);
    let s = side as f64;
    let nx = match grip.0 {
        1 => ax,
        -1 => ax - s,
        _ => ((x0 + x1) / 2.0 - s / 2.0).clamp(0.0, (w - side) as f64),
    };
    let ny = match grip.1 {
        1 => ay,
        -1 => ay - s,
        _ => ((y0 + y1) / 2.0 - s / 2.0).clamp(0.0, (h - side) as f64),
    };
    Area { x0: nx.max(0.0).round() as usize, y0: ny.max(0.0).round() as usize, w: side, h: side }.fit(w, h)
}

trait Fit {
    fn fit(self, w: usize, h: usize) -> Self;
}

impl Fit for Area {
    /// Move the square so that it lies on the image.
    fn fit(self, w: usize, h: usize) -> Area {
        Area { x0: self.x0.min(w - self.w), y0: self.y0.min(h - self.h), ..self }
    }
}

/// Which part of a square on screen a point is on, if any.
fn grip_at(r: Rect, q: Pos2) -> Option<Grip> {
    if !r.expand(GRAB).contains(q) {
        return None;
    }
    let side = |v: f32, lo: f32, hi: f32| -> i8 {
        if (v - lo).abs() <= GRAB { -1 } else if (v - hi).abs() <= GRAB { 1 } else { 0 }
    };
    let g = Grip(side(q.x, r.left(), r.right()), side(q.y, r.top(), r.bottom()));
    if g != Grip(0, 0) || r.contains(q) { Some(g) } else { None }
}

fn cursor_for(g: Grip) -> CursorIcon {
    match g {
        Grip(0, 0) => CursorIcon::Move,
        Grip(0, _) => CursorIcon::ResizeVertical,
        Grip(_, 0) => CursorIcon::ResizeHorizontal,
        Grip(a, b) if a == b => CursorIcon::ResizeNwSe,
        _ => CursorIcon::ResizeNeSw,
    }
}

fn on_screen(view: &PanZoom, rect: Rect, a: Area) -> Rect {
    let p = |x: usize, y: usize| view.to_screen(rect, egui::vec2(x as f32, y as f32));
    Rect::from_min_max(p(a.x0, a.y0), p(a.x0 + a.w, a.y0 + a.h))
}

impl Region {
    /// Take hold of the region or move it. Returns whether it has the drag, so the image won't pan.
    pub(crate) fn drag(&mut self, ui: &egui::Ui, resp: &egui::Response, view: &PanZoom, rect: Rect, w: usize, h: usize, nm_per_px: Option<f64>) -> bool {
        if !self.on {
            self.held = None;
            return false;
        }
        let a = self.area(w, h, nm_per_px);
        let square = on_screen(view, rect, a);
        crate::dev::note_rect("region", square);
        if resp.drag_started_by(egui::PointerButton::Primary) {
            // Where the button went down: by now the pointer has already moved a little.
            self.held = ui.input(|i| i.pointer.press_origin()).and_then(|q| grip_at(square, q));
        }
        if let (None, Some(q)) = (self.held, resp.hover_pos()) {
            if let Some(g) = grip_at(square, q) {
                ui.ctx().set_cursor_icon(cursor_for(g));
            }
        }
        let Some(g) = self.held else { return false };
        ui.ctx().set_cursor_icon(cursor_for(g));
        if resp.dragged_by(egui::PointerButton::Primary) {
            if let Some(q) = resp.interact_pointer_pos() {
                let p = view.to_image(rect, q);
                let d = resp.drag_delta() / view.zoom;
                // Sliding adds up what rounding to whole pixels would lose.
                let carry = ui.scope_id().with("region carry");
                let (cx, cy) = ui.data(|m| m.get_temp::<(f32, f32)>(carry)).unwrap_or((0.0, 0.0));
                let (dx, dy) = (d.x + cx, d.y + cy);
                let moved = dragged(a, g, [p.x as f64, p.y as f64], [dx as f64, dy as f64], w, h);
                if g == Grip(0, 0) {
                    let (rx, ry) = (dx - (moved.x0 as f32 - a.x0 as f32), dy - (moved.y0 as f32 - a.y0 as f32));
                    ui.data_mut(|m| m.insert_temp(carry, (rx.clamp(-1.0, 1.0), ry.clamp(-1.0, 1.0))));
                }
                self.set(moved, w, h, nm_per_px);
            }
        }
        if resp.drag_stopped() {
            self.held = None;
        }
        true
    }

    /// The square or disc over an image `w` by `h` pixels, with its handles and its size above
    /// it, in image pixels. `None` while the region is off.
    pub(crate) fn marks(&self, a: &Around, w: usize, h: usize, nm_per_px: Option<f64>) -> Option<Marks> {
        if !self.on {
            return None;
        }
        let colour = crate::colours::contrast_colour(a.shown_map);
        Some(marks_of(self.area(w, h, nm_per_px), self.round, colour, nm_per_px))
    }
}

/// What the region draws, in image pixels. Pictures keep its outline and label; its handles are
/// for the mouse, and on screen only.
fn marks_of(a: Area, round: bool, colour: Color32, nm_per_px: Option<f64>) -> Marks {
    let (x0, y0, x1, y1) = (a.x0 as f64, a.y0 as f64, (a.x0 + a.w) as f64, (a.y0 + a.h) as f64);
    let mut out = Marks::default();
    if round {
        let c = [(x0 + x1) / 2.0, (y0 + y1) / 2.0];
        out.add(true, scene::shape(ShapeKind::Circle, &[c, [x1, c[1]]], colour, 1.4, false));
        // The grips are the square's edges, where they touch the disc.
        for between in [[[x0, y0], [x1, y0]], [[x0, y1], [x1, y1]], [[x0, y0], [x0, y1]], [[x1, y0], [x1, y1]]] {
            out.live(Mark::Handle { between, colour });
        }
    } else {
        let corners = [[x0, y0], [x1, y1]];
        out.add(true, scene::shape(ShapeKind::Rect, &corners, colour, 1.4, false));
        out.add(false, scene::handles(ShapeKind::Rect, &corners, colour));
    }
    let mut text = if round { format!("{} px", a.w) } else { format!("{} x {} px", a.w, a.h) };
    if let Some(nm) = nm_per_px {
        text += &format!("  ·  {}", fmt_len(a.w as f64 * nm, "nm"));
    }
    let frame = LabelBox { inset: [3.0, 1.0], grow: [6.0, 3.0], rounding: 2.0, shade: 170 };
    out.keep(Mark::Label { at: [x0, y0], text, size: 11.5, colour: Color32::WHITE, place: Place::Above { gap: 5.0, margin: 2.0 }, frame });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(r: &mut Region, a: Area, w: usize, h: usize, nm: Option<f64>) {
        r.set(a, w, h, nm);
    }

    #[test]
    fn the_region_keeps_its_place_and_size_in_nm_between_images() {
        let mut r = Region::default();
        set(&mut r, Area { x0: 100, y0: 200, w: 400, h: 400 }, 1000, 1000, Some(0.02));
        // Twice the pixels at half the pixel size: the same field.
        let b = r.area(2000, 2000, Some(0.01));
        assert_eq!((b.x0, b.y0, b.w), (200, 400, 800));
        // Same image size at a higher magnification: same nm, so more pixels.
        let c = r.area(1000, 1000, Some(0.01));
        assert_eq!(c.w, 800);
        assert!(c.x0 + c.w <= 1000 && c.y0 + c.h <= 1000, "it fits");
    }

    #[test]
    fn without_calibration_it_keeps_its_fraction_of_the_image() {
        let mut r = Region::default();
        set(&mut r, Area { x0: 0, y0: 0, w: 250, h: 250 }, 1000, 500, Some(0.02));
        let a = r.area(2000, 1000, None);
        assert_eq!(a.w, 500);
        // No calibration on the first image either.
        let mut q = Region::default();
        set(&mut q, Area { x0: 10, y0: 10, w: 100, h: 100 }, 400, 400, None);
        assert_eq!(q.area(800, 800, Some(0.1)).w, 200);
    }

    #[test]
    fn it_is_clamped_to_fit_small_images() {
        let mut r = Region::default();
        set(&mut r, Area { x0: 700, y0: 700, w: 300, h: 300 }, 1000, 1000, Some(0.1));
        let a = r.area(128, 96, Some(0.1));
        assert_eq!(a.w, 96);
        assert!(a.x0 + a.w <= 128 && a.y0 + a.h <= 96);
        let tiny = r.area(20, 16, None);
        assert_eq!(tiny.w, 16);
    }






}
