//! Spots marked on the FFT, and the rulers they draw on the image. These are for looking only:
//! they never reach a filter or a saved file, and last for the session in memory.

use std::collections::HashMap;
use std::sync::Arc;

use browse_core::layers::fft_view::{FftImage, Fringes, Pixels, angle_between, angle_deg, fringes_at, line_offsets};
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};

use crate::App;
use crate::fft_pane::{FftView, unit_of};
use crate::pane::PanZoom;

/// One colour per mark, so that several can be told apart.
const COLOURS: [Color32; 6] = [
    Color32::from_rgb(255, 170, 40),
    Color32::from_rgb(80, 200, 255),
    Color32::from_rgb(130, 230, 110),
    Color32::from_rgb(255, 110, 170),
    Color32::from_rgb(190, 150, 255),
    Color32::from_rgb(255, 240, 90),
];
/// How close to a mark a click must be to remove it, in screen points.
const MARK_REACH: f32 = 9.0;
/// How far from a click to look for a spot, in screen points.
const SNAP_REACH: f64 = 10.0;
/// Lines of a ruler.
pub(crate) const LINES: usize = 9;
/// Half the length of a ruler's lines, in spacings.
pub(crate) const LINE_HALF: f64 = 3.0;
/// Lines closer than this on screen are left out.
pub(crate) const MIN_GAP: f32 = 4.0;
/// Below this the wave is barely present under the ruler, so its lines are drawn fainter.
pub(crate) const CLEAR: f64 = 0.04;

pub struct Mark {
    /// Cycles per image pixel, as the one of the mirror pair whose angle from the horizontal is
    /// between 0 and 180 degrees, so that the arrow agrees with the angle in its label.
    pub f: [f64; 2],
    colour: usize,
    /// Where its ruler is, in image pixels. Set the first time it is drawn.
    at: Option<[f64; 2]>,
    /// The fringes last found under the ruler, for each half of a split, and what they were for.
    found: [Option<(u64, [f64; 2], Option<Fringes>)>; 2],
}

/// A mark as a picture of the pane needs it.
#[derive(Clone, Copy, Debug)]
pub struct MarkShot {
    pub f: [f64; 2],
    pub colour: [u8; 3],
    pub at: Option<[f64; 2]>,
}

#[derive(Default)]
pub struct Marks {
    sets: HashMap<(u64, usize), Vec<Mark>>,
    /// Draw rulers on the image (on by default).
    pub rulers: bool,
    /// Draw each mark's lines across the whole image.
    pub across: bool,
    /// The ruler being dragged.
    drag: Option<usize>,
    /// The click waiting for an answer, and the image it was on.
    waiting: Option<(u64, (u64, usize))>,
    next_click: u64,
}

impl Marks {
    pub fn new() -> Self {
        Marks { rulers: true, ..Default::default() }
    }

    pub fn of(&self, image: (u64, usize)) -> &[Mark] {
        self.sets.get(&image).map_or(&[], |v| v.as_slice())
    }

    /// Each mark's frequency and colour.
    pub fn spots(&self, image: (u64, usize)) -> Vec<([f64; 2], Color32)> {
        self.of(image).iter().map(|k| (k.f, COLOURS[k.colour])).collect()
    }

    /// A copy of this image's marks, for a picture of the pane.
    pub fn shots(&self, image: (u64, usize)) -> Vec<MarkShot> {
        self.of(image).iter().map(|k| MarkShot { f: k.f, colour: COLOURS[k.colour].to_array()[..3].try_into().unwrap(), at: k.at }).collect()
    }

    pub fn clear(&mut self, image: (u64, usize)) {
        self.sets.remove(&image);
        self.drag = None;
    }

    fn add(&mut self, image: (u64, usize), f: [f64; 2]) {
        let f = if f[1] > 0.0 || (f[1] == 0.0 && f[0] < 0.0) { [-f[0], -f[1]] } else { f };
        let v = self.sets.entry(image).or_default();
        // The first colour not in use.
        let colour = (0..COLOURS.len()).find(|c| !v.iter().any(|m| m.colour == *c)).unwrap_or(v.len() % COLOURS.len());
        v.push(Mark { f, colour, at: None, found: [None, None] });
    }
}

/// Whether two spots are the same, mirror spots counting as one.
fn same_spot(a: [f64; 2], b: [f64; 2], within: f64) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) <= within || (a[0] + b[0]).hypot(a[1] + b[1]) <= within
}

/// A mark in words: spacing and angle.
fn short_label(f: [f64; 2], nm_per_px: Option<f64>) -> String {
    let d = 1.0 / f[0].hypot(f[1]);
    match nm_per_px {
        Some(nm) => format!("{:.3} nm · {:.0}°", d * nm, angle_deg(f)),
        None => format!("{d:.2} px · {:.0}°", angle_deg(f)),
    }
}

/// A mark in full: spacing, |g| and angle.
fn long_label(f: [f64; 2], nm_per_px: Option<f64>) -> String {
    let size = f[0].hypot(f[1]);
    match nm_per_px {
        Some(nm) => format!("{:.3} nm  ·  {:.2} /nm  ·  {:.1}°", nm / size, size / nm, angle_deg(f)),
        None => format!("{:.2} px  ·  {size:.4} /px  ·  {:.1}°", 1.0 / size, angle_deg(f)),
    }
}

/// A point along and across the ruler, in image pixels.
fn along(c: [f64; 2], u: [f64; 2], t: f64, s: f64) -> Vec2 {
    egui::vec2((c[0] + u[0] * t - u[1] * s) as f32, (c[1] + u[1] * t + u[0] * s) as f32)
}

impl App {
    /// Answers to clicks on the FFT.
    pub(crate) fn marks_step(&mut self) {
        for (id, found) in self.fft.take_spots() {
            let Some((want, image)) = self.marks.waiting else { continue };
            if id != want {
                continue;
            }
            self.marks.waiting = None;
            let Some(f) = found else { continue };
            let tolerance = self.fft.current().map_or(1e-4, |m| 1.5 * m.df);
            // Already marked, as can happen with a click beside its circle: leave it.
            if !self.marks.of(image).iter().any(|m| same_spot(m.f, f, tolerance)) {
                self.marks.add(image, f);
            }
        }
    }

    /// The image the marks currently belong to.
    pub(crate) fn marks_image(&self) -> Option<(u64, usize)> {
        let e = self.sel_entry()?;
        Some((e.key, self.channel))
    }

    /// A click on the FFT: remove the mark there, or look for a spot to mark.
    pub(crate) fn fft_click(&mut self, m: &Arc<FftImage>, v: &FftView, rect: Rect, q: Pos2) {
        let Some(image) = self.marks_image() else { return };
        let unit = unit_of(m);
        let hit = |f: [f64; 2]| [1.0, -1.0].iter().any(|sign| v.to_screen(rect, [sign * f[0] * unit, sign * f[1] * unit]).distance(q) <= MARK_REACH);
        if self.remove_mark_where(image, hit) {
            return;
        }
        let g = v.to_g(rect, q);
        let click = [g[0] / unit, g[1] / unit];
        // From screen points to FFT pixels.
        let reach = (SNAP_REACH * v.per_point(rect) / (m.df * unit)).max(2.0);
        self.ask_spot(image, m, click, reach);
    }

    /// Remove the first mark that `hit` says is under the click. Returns whether there was one.
    pub(crate) fn remove_mark_where(&mut self, image: (u64, usize), hit: impl Fn([f64; 2]) -> bool) -> bool {
        let Some(i) = self.marks.of(image).iter().position(|k| hit(k.f)) else { return false };
        if let Some(list) = self.marks.sets.get_mut(&image) {
            list.remove(i);
        }
        self.marks.drag = None;
        true
    }

    /// Look for a spot within `reach` FFT pixels of a click, in cycles per image pixel.
    pub(crate) fn ask_spot(&mut self, image: (u64, usize), m: &Arc<FftImage>, click: [f64; 2], reach: f64) {
        self.marks.next_click += 1;
        self.marks.waiting = Some((self.marks.next_click, image));
        self.fft.find_spot(self.marks.next_click, m.clone(), click, reach);
    }

    /// The marked spots on the FFT, and a list of what they are.
    pub(crate) fn draw_marks_on_fft(&self, ui: &egui::Ui, rect: Rect, m: &FftImage, v: &FftView) {
        let Some(image) = self.marks_image() else { return };
        let list = self.marks.of(image);
        if list.is_empty() {
            return;
        }
        let painter = ui.painter_at(rect);
        let unit = unit_of(m);
        for k in list {
            let c = COLOURS[k.colour];
            for sign in [1.0, -1.0] {
                let q = v.to_screen(rect, [sign * k.f[0] * unit, sign * k.f[1] * unit]);
                painter.circle_stroke(q, 6.0, Stroke::new(1.5, c));
            }
        }
        let font = egui::FontId::proportional(11.0);
        let mut lines: Vec<(String, Color32)> = list.iter().map(|k| (long_label(k.f, m.nm_per_px), COLOURS[k.colour])).collect();
        if let [a, b] = list {
            lines.push((format!("Between: {:.1}°", angle_between(a.f, b.f)), Color32::WHITE));
        }
        let galleys: Vec<_> = lines.into_iter().map(|(t, c)| painter.layout_no_wrap(t, font.clone(), c)).collect();
        let width = galleys.iter().fold(0f32, |a, g| a.max(g.size().x));
        let height: f32 = galleys.iter().map(|g| g.size().y).sum();
        let r = Rect::from_min_size(Pos2::new(rect.left() + 6.0, rect.bottom() - height - 12.0), egui::vec2(width + 10.0, height + 6.0));
        painter.rect_filled(r, 3.0, Color32::from_black_alpha(170));
        let mut y = r.top() + 3.0;
        for g in galleys {
            let h = g.size().y;
            painter.galley(Pos2::new(r.left() + 5.0, y), g, Color32::WHITE);
            y += h;
        }
    }

    /// The part of the ruler that picks it up: returns the index of the ruler under the pointer.
    fn ruler_at(&self, image: (u64, usize), view: &PanZoom, rect: Rect, q: Pos2) -> Option<usize> {
        let p = view.to_image(rect, q);
        self.marks.of(image).iter().enumerate().rev().find_map(|(i, k)| {
            let c = k.at?;
            let size = k.f[0].hypot(k.f[1]);
            let (d, u) = (1.0 / size, [k.f[0] / size, k.f[1] / size]);
            let (dx, dy) = (p.x as f64 - c[0], p.y as f64 - c[1]);
            let (t, s) = (dx * u[0] + dy * u[1], -dx * u[1] + dy * u[0]);
            // A ruler squeezed small on screen can still be picked up.
            let margin = 8.0 / view.zoom as f64;
            (t.abs() <= 4.5 * d + margin && s.abs() <= LINE_HALF * d + margin).then_some(i)
        })
    }

    /// Pick up and move a ruler. Call before the image pans. Returns whether a ruler has the drag.
    pub(crate) fn drag_rulers(&mut self, resp: &egui::Response, view: &PanZoom, rect: Rect, w: f32, h: f32) -> bool {
        let Some(image) = self.marks_image() else { return false };
        if !self.marks.rulers {
            self.marks.drag = None;
            return false;
        }
        if resp.drag_started_by(egui::PointerButton::Primary) {
            // Where the button went down: by now the pointer has already moved a little.
            self.marks.drag = resp.ctx.input(|i| i.pointer.press_origin()).and_then(|q| self.ruler_at(image, view, rect, q));
        }
        let Some(i) = self.marks.drag else { return false };
        if resp.dragged_by(egui::PointerButton::Primary) {
            let delta = resp.drag_delta() / view.zoom;
            if let Some(k) = self.marks.sets.get_mut(&image).and_then(|l| l.get_mut(i)) {
                if let Some(c) = &mut k.at {
                    c[0] = (c[0] + delta.x as f64).clamp(0.0, w as f64);
                    c[1] = (c[1] + delta.y as f64).clamp(0.0, h as f64);
                }
            }
        }
        if resp.drag_stopped() {
            self.marks.drag = None;
        }
        true
    }

    /// Each mark's ruler over the image. `side` is the half of a split, and `plane` identifies
    /// the pixels, so that the fringes are found again only when something has changed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_rulers(&mut self, ui: &egui::Ui, rect: Rect, view: &PanZoom, side: usize, plane: u64, pixels: &Pixels, nm_per_px: Option<f64>) {
        if !self.marks.rulers {
            return;
        }
        let Some(image) = self.marks_image() else { return };
        let (iw, ih) = (pixels.w * pixels.step, pixels.h * pixels.step);
        let mid = view.to_image(rect, rect.center());
        let Some(list) = self.marks.sets.get_mut(&image) else { return };
        let painter = ui.painter_at(rect);
        let frame = &pixels.data[pixels.offset..pixels.offset + pixels.w * pixels.h];
        let step = pixels.step.max(1) as f64;
        for k in list.iter_mut() {
            let c = *k.at.get_or_insert([(mid.x as f64).clamp(0.0, iw as f64), (mid.y as f64).clamp(0.0, ih as f64)]);
            let size = k.f[0].hypot(k.f[1]);
            let (d, u) = (1.0 / size, [k.f[0] / size, k.f[1] / size]);
            let fresh = k.found[side].as_ref().is_some_and(|x| x.0 == plane && x.1 == c);
            if !fresh {
                let r = fringes_at(frame, pixels.w, pixels.h, [c[0] / step, c[1] / step], [k.f[0] * step, k.f[1] * step]);
                k.found[side] = Some((plane, c, r));
            }
            let fr = k.found[side].as_ref().and_then(|x| x.2);
            let colour = COLOURS[k.colour];
            let gap = d as f32 * view.zoom;
            let show_lines = gap >= MIN_GAP;
            if let (true, Some(fr)) = (show_lines, fr) {
                let tone = if fr.clarity >= CLEAR { colour } else { colour.gamma_multiply(0.45) };
                if self.marks.across {
                    // Every line that crosses the view.
                    let corners = [rect.left_top(), rect.right_top(), rect.left_bottom(), rect.right_bottom()].map(|q| view.to_image(rect, q));
                    let along_u = |v: Vec2| (v.x as f64 - c[0]) * u[0] + (v.y as f64 - c[1]) * u[1];
                    let (lo, hi) = corners.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(along_u(*v)), b.max(along_u(*v))));
                    let reach = (rect.width() + rect.height()) as f64 / view.zoom as f64;
                    let first = line_offsets(fr.phase, d, 1)[0];
                    let (m0, m1) = (((lo - first) / d).ceil() as i64, ((hi - first) / d).floor() as i64);
                    for j in m0..=m1 {
                        let t = first + j as f64 * d;
                        let (a, b) = (view.to_screen(rect, along(c, u, t, -reach)), view.to_screen(rect, along(c, u, t, reach)));
                        painter.line_segment([a, b], Stroke::new(0.8, tone.gamma_multiply(0.7)));
                    }
                }
                for t in line_offsets(fr.phase, d, LINES) {
                    let (a, b) = (view.to_screen(rect, along(c, u, t, -LINE_HALF * d)), view.to_screen(rect, along(c, u, t, LINE_HALF * d)));
                    painter.line_segment([a, b], Stroke::new(1.4, tone));
                }
            }
            // The arrow along the wave's direction, always long enough to see.
            let half = (4.5 * d).max(18.0 / view.zoom as f64);
            let (a, b) = (view.to_screen(rect, along(c, u, -half, 0.0)), view.to_screen(rect, along(c, u, half, 0.0)));
            painter.line_segment([a, b], Stroke::new(1.5, colour));
            let dir = (b - a).normalized();
            let side_v = egui::vec2(-dir.y, dir.x);
            painter.line_segment([b, b - dir * 8.0 + side_v * 4.0], Stroke::new(1.5, colour));
            painter.line_segment([b, b - dir * 8.0 - side_v * 4.0], Stroke::new(1.5, colour));
            let mut text = short_label(k.f, nm_per_px);
            if !show_lines {
                text += "  ·  zoom in to see the lines";
            } else if fr.is_none() {
                text += "  ·  off the image";
            }
            let g = painter.layout_no_wrap(text, egui::FontId::proportional(12.0), colour);
            let box_at = b + dir * 6.0 + egui::vec2(if dir.x < 0.0 { -g.size().x - 4.0 } else { 0.0 }, if dir.y < 0.0 { -g.size().y - 2.0 } else { 0.0 });
            let bg = Rect::from_min_size(box_at, g.size() + egui::vec2(6.0, 2.0));
            painter.rect_filled(bg, 3.0, Color32::from_black_alpha(170));
            painter.galley(box_at + egui::vec2(3.0, 1.0), g, colour);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mirror_spot_counts_as_the_same_spot() {
        assert!(same_spot([0.1, 0.2], [-0.1001, -0.2], 0.001));
        assert!(same_spot([0.1, 0.2], [0.1001, 0.2], 0.001));
        assert!(!same_spot([0.1, 0.2], [0.2, 0.1], 0.001));
    }

    #[test]
    fn marks_use_a_colour_each_and_free_it_when_removed() {
        let mut m = Marks::new();
        let id = (1, 0);
        m.add(id, [0.1, 0.0]);
        m.add(id, [0.2, 0.05]);
        assert_eq!((m.of(id)[0].colour, m.of(id)[1].colour), (0, 1));
        assert_eq!(m.of(id)[1].f, [-0.2, -0.05], "the arrow points the way its angle says");
        m.sets.get_mut(&id).unwrap().remove(0);
        m.add(id, [0.3, 0.0]);
        assert_eq!(m.of(id)[1].colour, 0, "the free colour is used again");
        assert!(m.of((2, 0)).is_empty(), "marks belong to their image");
    }

    #[test]
    fn labels_say_spacing_and_angle() {
        // 0.277 nm at 32 degrees, from a pixel of 0.0123 nm.
        let nm = 0.0123;
        let a = 32f64.to_radians();
        let size = nm / 0.277;
        let f = [size * a.cos(), -size * a.sin()];
        assert_eq!(short_label(f, Some(nm)), "0.277 nm · 32°");
        assert!(long_label(f, Some(nm)).contains("3.61 /nm"));
        assert_eq!(short_label([0.1, 0.0], None), "10.00 px · 0°");
    }
}
