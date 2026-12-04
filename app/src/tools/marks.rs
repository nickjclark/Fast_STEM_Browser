//! Spots marked on the FFT, and the rulers they draw on the image. These are for looking only:
//! they never reach a filter or a saved file, and last for the session in memory.

use std::collections::HashMap;
use std::sync::Arc;

use fsb_engine::filters::fft_view::{FftImage, Fringes, Pixels, angle_between, angle_deg, fringes_at, line_offsets};
use eframe::egui::{self, Color32, Pos2, Rect, Vec2};
use fsb_engine::Colormap;

use crate::App;
use crate::colours::{self, Pick, contrast_colours, rgb};
use crate::picture::fft_pane::{FftView, unit_of};
use crate::picture::pane::PanZoom;
use crate::tools::overlays::scene::{Corner, LabelBox, Mark, Marks, Pen, Place, Radius};

/// How close to a mark a click must be to remove it, in screen points.
const MARK_REACH: f32 = 9.0;
/// How far from a click to look for a spot, in screen points.
const SNAP_REACH: f64 = 10.0;
/// Lines of a ruler.
const LINES: usize = 9;
/// Half the length of a ruler's lines, in spacings.
const LINE_HALF: f64 = 3.0;
/// Lines closer than this on screen are left out.
const MIN_GAP: f32 = 4.0;
/// Below this the wave is barely present under the ruler, so its lines are drawn fainter.
const CLEAR: f64 = 0.04;

pub struct Spot {
    /// Cycles per image pixel, as the one of the mirror pair whose angle from the horizontal is
    /// between 0 and 180 degrees, so that the arrow agrees with the angle in its label.
    pub f: [f64; 2],
    /// The colour chosen for it, or `None` for Auto: its place in the list, in the colours that
    /// stand out from the FFT's colour map.
    colour: Option<[u8; 3]>,
    /// Where its ruler is, in image pixels. Set the first time it is drawn.
    at: Option<[f64; 2]>,
    /// The fringes last found under the ruler, for each half of a split, and what they were for.
    found: [Option<(u64, [f64; 2], Option<Fringes>)>; 2],
}

#[derive(Default)]
pub struct Spots {
    sets: HashMap<(u64, usize), Vec<Spot>>,
    /// Draw rulers on the image (on by default).
    pub rulers: bool,
    /// Draw each mark's lines across the whole image.
    pub across: bool,
    /// The ruler being dragged.
    drag: Option<usize>,
    /// The click waiting for an answer, and the image it was on.
    waiting: Option<(u64, (u64, usize))>,
    next_click: u64,
    /// The menu of a right-clicked mark: which one, and where.
    menu: Option<(usize, Pos2)>,
}

impl Spots {
    pub fn new() -> Self {
        Spots { rulers: true, ..Default::default() }
    }

    pub fn of(&self, image: (u64, usize)) -> &[Spot] {
        self.sets.get(&image).map_or(&[], |v| v.as_slice())
    }

    /// The colour each mark is drawn in: the one chosen for it, else the k-th of the colours that
    /// stand out from the colour map `map` and from each other.
    fn colours(&self, image: (u64, usize), map: Colormap) -> Vec<Color32> {
        let list = self.of(image);
        list.iter().zip(contrast_colours(map, list.len())).map(|(k, a)| k.colour.map_or(a, rgb)).collect()
    }

    /// Each mark's frequency and colour.
    pub fn spots(&self, image: (u64, usize), map: Colormap) -> Vec<([f64; 2], Color32)> {
        self.of(image).iter().zip(self.colours(image, map)).map(|(k, c)| (k.f, c)).collect()
    }

    pub fn clear(&mut self, image: (u64, usize)) {
        self.sets.remove(&image);
        self.drag = None;
    }

    pub(crate) fn add(&mut self, image: (u64, usize), f: [f64; 2]) {
        let f = if f[1] > 0.0 || (f[1] == 0.0 && f[0] < 0.0) { [-f[0], -f[1]] } else { f };
        self.sets.entry(image).or_default().push(Spot { f, colour: None, at: None, found: [None, None] });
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
fn along(c: [f64; 2], u: [f64; 2], t: f64, s: f64) -> [f64; 2] {
    [c[0] + u[0] * t - u[1] * s, c[1] + u[1] * t + u[0] * s]
}

/// A ring on each spot, in cycles per image pixel, and on its mirror spot where the pane shows
/// both.
fn rings(spots: &[([f64; 2], Color32)], mirror: bool) -> Vec<Mark> {
    let signs: &[f64] = if mirror { &[1.0, -1.0] } else { &[1.0] };
    spots.iter().flat_map(|(f, c)| signs.iter().map(move |sign| Mark::Circle { centre: [sign * f[0], sign * f[1]], radius: Radius::Points(6.0), pen: Pen::outlined(1.5, *c) })).collect()
}

/// What each spot is, a line each, and the angle between two.
fn list_of(spots: &[([f64; 2], Color32)], nm_per_px: Option<f64>, corner: Corner) -> Mark {
    let mut lines: Vec<(String, Color32)> = spots.iter().map(|(f, c)| (long_label(*f, nm_per_px), *c)).collect();
    if let [a, b] = spots {
        lines.push((format!("Between: {:.1}°", angle_between(a.0, b.0)), Color32::WHITE));
    }
    Mark::List { lines, size: 11.0, corner }
}

/// The marked spots over the FFT: a ring on each and on its mirror, and the list of what they
/// are at the bottom left.
fn spots_on_fft(spots: &[([f64; 2], Color32)], nm_per_px: Option<f64>) -> Marks {
    let mut out = Marks::default();
    if !spots.is_empty() {
        out.add(true, rings(spots, true));
        out.keep(list_of(spots, nm_per_px, Corner::BottomLeft));
    }
    out
}

/// The marked spots over the log-polar FFT, where a spot and its mirror are one place: a ring on
/// each. `list` adds the list of what they are, at the top right: a picture has it, where the
/// screen has none.
fn spots_on_polar(spots: &[([f64; 2], Color32)], nm_per_px: Option<f64>, list: bool) -> Marks {
    let mut out = Marks::default();
    out.add(true, rings(spots, false));
    if list && !spots.is_empty() {
        out.keep(list_of(spots, nm_per_px, Corner::TopRight));
    }
    out
}

/// What a ruler needs to know of the pane it is on.
struct RulerPane {
    /// The pane's corners, in image pixels.
    corners: [Vec2; 4],
    /// The pane's width and height together, in image pixels: no line across it is longer.
    reach: f64,
    /// Screen points per image pixel.
    zoom: f32,
    /// Draw the lines across the whole pane.
    across: bool,
}

/// One spot's ruler, centred on `c`, in image pixels: its lines where the fringes `fr` under it
/// are bright, an arrow along the wave's direction and what it is. All of it is kept for pictures.
fn ruler(out: &mut Marks, f: [f64; 2], colour: Color32, c: [f64; 2], fr: Option<Fringes>, pane: &RulerPane, nm_per_px: Option<f64>) {
    let size = f[0].hypot(f[1]);
    let (d, u) = (1.0 / size, [f[0] / size, f[1] / size]);
    let gap = d as f32 * pane.zoom;
    let show_lines = gap >= MIN_GAP;
    if let (true, Some(fr)) = (show_lines, fr) {
        let tone = if fr.clarity >= CLEAR { colour } else { colour.gamma_multiply(0.45) };
        if pane.across {
            // Every line that crosses the view.
            let along_u = |v: Vec2| (v.x as f64 - c[0]) * u[0] + (v.y as f64 - c[1]) * u[1];
            let (lo, hi) = pane.corners.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(along_u(*v)), b.max(along_u(*v))));
            let first = line_offsets(fr.phase, d, 1)[0];
            let (m0, m1) = (((lo - first) / d).ceil() as i64, ((hi - first) / d).floor() as i64);
            for j in m0..=m1 {
                let t = first + j as f64 * d;
                out.keep(Mark::Line { a: along(c, u, t, -pane.reach), b: along(c, u, t, pane.reach), pen: Pen::outlined(0.8, tone.gamma_multiply(0.7)) });
            }
        }
        for t in line_offsets(fr.phase, d, LINES) {
            out.keep(Mark::Line { a: along(c, u, t, -LINE_HALF * d), b: along(c, u, t, LINE_HALF * d), pen: Pen::outlined(1.4, tone) });
        }
    }
    // The arrow along the wave's direction, always long enough to see.
    let half = (4.5 * d).max(18.0 / pane.zoom as f64);
    let (a, b) = (along(c, u, -half, 0.0), along(c, u, half, 0.0));
    out.keep(Mark::Arrow { a, b, head: [8.0, 4.0], pen: Pen::outlined(1.5, colour) });
    let mut text = short_label(f, nm_per_px);
    if !show_lines {
        text += "  ·  zoom in to see the lines";
    } else if fr.is_none() {
        text += "  ·  off the image";
    }
    let frame = LabelBox { inset: [3.0, 1.0], grow: [6.0, 2.0], rounding: 3.0, shade: 170 };
    out.keep(Mark::Label { at: b, text, size: 12.0, colour: colours::on_dark(colour), place: Place::Ahead { from: a, by: 6.0, back: [4.0, 2.0] }, frame });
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

    /// The marked spots over the FFT, in cycles per image pixel, with the list of what they are.
    pub(crate) fn spot_marks(&self, nm_per_px: Option<f64>) -> Marks {
        spots_on_fft(&self.marks_image().map_or_else(Vec::new, |i| self.marks.spots(i, self.fft_map())), nm_per_px)
    }

    /// The marked spots over the log-polar FFT, in cycles per image pixel. `list` adds the list
    /// of what they are, which a picture has and the screen has not.
    pub(crate) fn spot_marks_polar(&self, nm_per_px: Option<f64>, list: bool) -> Marks {
        spots_on_polar(&self.marks_image().map_or_else(Vec::new, |i| self.marks.spots(i, self.fft_map())), nm_per_px, list)
    }

    /// A right-click on the FFT: if it is on a mark, open the mark's menu and keep the pane's own
    /// shut. Call before the pane's menu.
    pub(crate) fn marks_right_fft(&mut self, resp: &egui::Response, v: &FftView, rect: Rect, unit: f64) {
        let Some(q) = self.marks_right_at(resp) else { return };
        let i = self.marks_image().and_then(|image| self.marks.of(image).iter().position(|k| [1.0, -1.0].iter().any(|sign| v.to_screen(rect, [sign * k.f[0] * unit, sign * k.f[1] * unit]).distance(q) <= MARK_REACH)));
        self.marks_open_menu(i, q);
    }

    /// The same on the log-polar FFT.
    pub(crate) fn marks_right_polar(&mut self, resp: &egui::Response, v: &crate::picture::polar_view::PolarView, pic: Rect, unit: f64) {
        let Some(q) = self.marks_right_at(resp) else { return };
        let i = self.marks_image().and_then(|image| self.marks.of(image).iter().position(|k| Pos2::new(v.x_of(pic, angle_deg(k.f)), v.y_of(pic, (k.f[0].hypot(k.f[1]) * unit).ln())).distance(q) <= MARK_REACH));
        self.marks_open_menu(i, q);
    }

    /// The same on the image, over a mark's ruler.
    pub(crate) fn marks_right_image(&mut self, resp: &egui::Response, view: &PanZoom, rect: Rect) {
        let Some(q) = self.marks_right_at(resp) else { return };
        let i = self.marks_image().filter(|_| self.marks.rulers).and_then(|image| self.ruler_at(image, view, rect, q));
        self.marks_open_menu(i, q);
    }

    /// Where a right-click not yet used is.
    fn marks_right_at(&self, resp: &egui::Response) -> Option<Pos2> {
        if self.measure.took_right || !resp.secondary_clicked() {
            return None;
        }
        resp.interact_pointer_pos()
    }

    fn marks_open_menu(&mut self, mark: Option<usize>, at: Pos2) {
        if let Some(i) = mark {
            self.marks.menu = Some((i, at));
            self.measure.took_right = true;
        }
    }

    /// The menu of a right-clicked mark: Colour and Delete.
    pub(crate) fn marks_menu(&mut self, ctx: &egui::Context) {
        let Some((i, at)) = self.marks.menu else { return };
        let Some(image) = self.marks_image() else {
            self.marks.menu = None;
            return;
        };
        let Some(current) = self.marks.of(image).get(i).map(|k| k.colour) else {
            self.marks.menu = None;
            return;
        };
        let auto = contrast_colours(self.fft_map(), i + 1).pop().unwrap_or(Color32::WHITE);
        let area = egui::Area::new(egui::Id::unique("mark menu")).order(egui::Order::Foreground).fixed_pos(at).show(ctx, |ui| egui::Frame::menu(ui.style()).show(ui, |ui| colours::colour_menu(ui, current, auto)).inner);
        let (pick, _) = area.inner;
        let outside = ctx.input(|q| q.pointer.any_pressed() && q.pointer.interact_pos().is_some_and(|x| !area.response.rect.contains(x)));
        match pick {
            Some(Pick::Colour(c)) => {
                if let Some(k) = self.marks.sets.get_mut(&image).and_then(|l| l.get_mut(i)) {
                    k.colour = c;
                }
            }
            Some(Pick::Delete) => {
                if let Some(list) = self.marks.sets.get_mut(&image) {
                    list.remove(i);
                }
                self.marks.drag = None;
            }
            None => {}
        }
        if pick.is_some() || outside || ctx.input(|q| q.key_pressed(egui::Key::Escape)) {
            self.marks.menu = None;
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

    /// Each spot's ruler over the image in the pane `rect`, in image pixels. `seen` is the half of
    /// a split and what identifies its pixels: the fringes found under a ruler are remembered
    /// under them, and found again only when something has changed. A picture gives `None`: it
    /// finds them afresh and remembers nothing.
    pub(crate) fn ruler_marks(&mut self, rect: Rect, view: &PanZoom, pixels: &Pixels, nm_per_px: Option<f64>, seen: Option<(usize, u64)>) -> Marks {
        let mut out = Marks::default();
        if !self.marks.rulers {
            return out;
        }
        let Some(image) = self.marks_image() else { return out };
        let (iw, ih) = (pixels.w * pixels.step, pixels.h * pixels.step);
        let mid = view.to_image(rect, rect.center());
        let pane = RulerPane {
            corners: [rect.left_top(), rect.right_top(), rect.left_bottom(), rect.right_bottom()].map(|q| view.to_image(rect, q)),
            reach: (rect.width() + rect.height()) as f64 / view.zoom as f64,
            zoom: view.zoom,
            across: self.marks.across,
        };
        let colours = self.marks.colours(image, self.fft_map());
        let Some(list) = self.marks.sets.get_mut(&image) else { return out };
        let Some(frame) = pixels.frame() else { return out };
        let step = pixels.step.max(1) as f64;
        for (n, k) in list.iter_mut().enumerate() {
            let f = k.f;
            let find = |c: [f64; 2]| fringes_at(frame, pixels.w, pixels.h, [c[0] / step, c[1] / step], [f[0] * step, f[1] * step]);
            // A ruler not yet placed is in the middle of the view.
            let middle = [(mid.x as f64).clamp(0.0, iw as f64), (mid.y as f64).clamp(0.0, ih as f64)];
            let (c, fr) = match seen {
                Some((side, plane)) => {
                    let c = *k.at.get_or_insert(middle);
                    let fresh = k.found[side].as_ref().is_some_and(|x| x.0 == plane && x.1 == c);
                    if !fresh {
                        k.found[side] = Some((plane, c, find(c)));
                    }
                    (c, k.found[side].as_ref().and_then(|x| x.2))
                }
                None => {
                    let c = k.at.unwrap_or(middle);
                    (c, find(c))
                }
            };
            ruler(&mut out, f, colours[n], c, fr, &pane, nm_per_px);
        }
        out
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

    const COLOURS: [Color32; 6] = [
        Color32::from_rgb(255, 170, 40),
        Color32::from_rgb(80, 200, 255),
        Color32::from_rgb(130, 230, 110),
        Color32::from_rgb(255, 110, 170),
        Color32::from_rgb(190, 150, 255),
        Color32::from_rgb(255, 240, 90),
    ];

    #[test]
    fn marks_take_the_colours_of_the_map_in_order_and_keep_a_chosen_one() {
        let mut m = Spots::new();
        let id = (1, 0);
        m.add(id, [0.1, 0.0]);
        m.add(id, [0.2, 0.05]);
        m.add(id, [0.3, 0.0]);
        assert_eq!(m.of(id)[1].f, [-0.2, -0.05], "the arrow points the way its angle says");
        assert!(m.of((2, 0)).is_empty(), "marks belong to their image");
        let (grey, inferno) = (m.colours(id, Colormap::GREY), m.colours(id, Colormap::INFERNO));
        assert_eq!(grey, contrast_colours(Colormap::GREY, 3));
        assert_ne!(grey, inferno, "Auto follows the map");
        m.sets.get_mut(&id).unwrap()[1].colour = Some([255, 255, 255]);
        let (grey, inferno) = (m.colours(id, Colormap::GREY), m.colours(id, Colormap::INFERNO));
        assert_eq!((grey[1], inferno[1]), (Color32::WHITE, Color32::WHITE), "a chosen colour stays");
        assert_eq!(grey[2], contrast_colours(Colormap::GREY, 3)[2], "the others keep their place");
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

    use crate::tools::overlays::scene::{OnScreen, paint_on_screen, tests::handed};
    use eframe::egui::Stroke;

    const SPOTS: [([f64; 2], Color32); 2] = [([0.0931, -0.0417], COLOURS[0]), ([-0.021, -0.1503], COLOURS[3])];

    /// The spots on the FFT as they were drawn by hand, before they were a list of marks.
    fn spots_by_hand(painter: &egui::Painter, rect: Rect, spots: &[([f64; 2], Color32)], nm_per_px: Option<f64>, v: &FftView, unit: f64) {
        if spots.is_empty() {
            return;
        }
        for (f, c) in spots {
            for sign in [1.0, -1.0] {
                let q = v.to_screen(rect, [sign * f[0] * unit, sign * f[1] * unit]);
                painter.circle_stroke(q, 6.0, Stroke::new(3.5, crate::tools::overlays::shapes::outline_colour(*c)));
                painter.circle_stroke(q, 6.0, Stroke::new(1.5, *c));
            }
        }
        let font = egui::FontId::proportional(11.0);
        let mut lines: Vec<(String, Color32)> = spots.iter().map(|(f, c)| (long_label(*f, nm_per_px), *c)).collect();
        if let [a, b] = spots {
            lines.push((format!("Between: {:.1}°", angle_between(a.0, b.0)), Color32::WHITE));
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

    #[test]
    fn the_marks_are_painted_as_the_spots_were_drawn_by_hand() {
        for (nm, unit) in [(Some(0.0123), 1.0 / 0.0123), (None, 1.0)] {
            let v = FftView { span: 0.31 * unit, centre: [0.013 * unit, -0.027 * unit] };
            for n in 0..=2 {
                let old = handed(|painter, rect| spots_by_hand(painter, rect, &SPOTS[..n], nm, &v, unit));
                let new = handed(|painter, rect| {
                    let to = OnScreen { point: &|p| v.to_screen(rect, [p[0] * unit, p[1] * unit]), length: &|u| (u * unit / v.per_point(rect)) as f32, pane: rect };
                    paint_on_screen(painter, &to, spots_on_fft(&SPOTS[..n], nm).all());
                });
                assert_eq!(old.len(), [0, 4 + 1 + 1, 8 + 1 + 3][n]);
                assert_eq!(new, old, "{n} spots");
            }
        }
        // Log-polar: one ring a spot, at its angle and the log of its size.
        let v = crate::picture::polar_view::PolarView { a: [10.0, 170.0], y: [-4.0, -0.5] };
        let at = |pic: Rect, f: [f64; 2]| Pos2::new(v.x_of(pic, angle_deg(f)), v.y_of(pic, (f[0].hypot(f[1]) * 1.7).ln()));
        let old = handed(|painter, pic| {
            for (f, colour) in SPOTS {
                painter.circle_stroke(at(pic, f), 6.0, Stroke::new(3.5, crate::tools::overlays::shapes::outline_colour(colour)));
                painter.circle_stroke(at(pic, f), 6.0, Stroke::new(1.5, colour));
            }
        });
        let new = handed(|painter, pic| paint_on_screen(painter, &OnScreen { point: &|f| at(pic, f), length: &|_| 0.0, pane: pic }, spots_on_polar(&SPOTS, None, false).all()));
        assert_eq!(old.len(), 4);
        assert_eq!(new, old);
        assert_eq!(spots_on_polar(&SPOTS, None, true).kept().len(), 3, "a picture has the list too");
    }

    /// A ruler as it was drawn by hand, before it was a list of marks.
    #[allow(clippy::too_many_arguments)]
    fn ruler_by_hand(painter: &egui::Painter, rect: Rect, view: &PanZoom, f: [f64; 2], colour: Color32, c: [f64; 2], fr: Option<Fringes>, across: bool, nm_per_px: Option<f64>) {
        let along = |c: [f64; 2], u: [f64; 2], t: f64, s: f64| egui::vec2((c[0] + u[0] * t - u[1] * s) as f32, (c[1] + u[1] * t + u[0] * s) as f32);
        let line = |a: Pos2, b: Pos2, width: f32, colour: Color32| {
            painter.line_segment([a, b], Stroke::new(width + 2.0, crate::tools::overlays::shapes::outline_colour(colour)));
            painter.line_segment([a, b], Stroke::new(width, colour));
        };
        let size = f[0].hypot(f[1]);
        let (d, u) = (1.0 / size, [f[0] / size, f[1] / size]);
        let gap = d as f32 * view.zoom;
        let show_lines = gap >= MIN_GAP;
        if let (true, Some(fr)) = (show_lines, fr) {
            let tone = if fr.clarity >= CLEAR { colour } else { colour.gamma_multiply(0.45) };
            if across {
                let corners = [rect.left_top(), rect.right_top(), rect.left_bottom(), rect.right_bottom()].map(|q| view.to_image(rect, q));
                let along_u = |v: Vec2| (v.x as f64 - c[0]) * u[0] + (v.y as f64 - c[1]) * u[1];
                let (lo, hi) = corners.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(along_u(*v)), b.max(along_u(*v))));
                let reach = (rect.width() + rect.height()) as f64 / view.zoom as f64;
                let first = line_offsets(fr.phase, d, 1)[0];
                let (m0, m1) = (((lo - first) / d).ceil() as i64, ((hi - first) / d).floor() as i64);
                for j in m0..=m1 {
                    let t = first + j as f64 * d;
                    let (a, b) = (view.to_screen(rect, along(c, u, t, -reach)), view.to_screen(rect, along(c, u, t, reach)));
                    line(a, b, 0.8, tone.gamma_multiply(0.7));
                }
            }
            for t in line_offsets(fr.phase, d, LINES) {
                let (a, b) = (view.to_screen(rect, along(c, u, t, -LINE_HALF * d)), view.to_screen(rect, along(c, u, t, LINE_HALF * d)));
                line(a, b, 1.4, tone);
            }
        }
        let half = (4.5 * d).max(18.0 / view.zoom as f64);
        let (a, b) = (view.to_screen(rect, along(c, u, -half, 0.0)), view.to_screen(rect, along(c, u, half, 0.0)));
        line(a, b, 1.5, colour);
        let dir = (b - a).normalized();
        let side_v = egui::vec2(-dir.y, dir.x);
        line(b, b - dir * 8.0 + side_v * 4.0, 1.5, colour);
        line(b, b - dir * 8.0 - side_v * 4.0, 1.5, colour);
        let mut text = short_label(f, nm_per_px);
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

    #[test]
    fn the_marks_are_painted_as_a_ruler_was_drawn_by_hand() {
        let clear = Some(Fringes { phase: 1.234, clarity: 1.1 });
        let faint = Some(Fringes { phase: -2.9, clarity: 0.01 });
        // Arrows pointing each way, so that the label is on each side of its head.
        let waves = [[0.0931, -0.0417], [-0.021, -0.1503], [0.07, 0.0], [-0.0613, -0.0288]];
        let views = [PanZoom { zoom: 2.37, center: egui::vec2(151.3, 98.9), fit: false }, PanZoom { zoom: 0.21, center: egui::vec2(480.2, 300.4), fit: false }];
        let mut most = 0;
        for view in views {
            for (n, f) in waves.into_iter().enumerate() {
                for fr in [clear, faint, None] {
                    for across in [false, true] {
                        let (colour, c, nm) = (COLOURS[n], [140.7 + n as f64, 101.3], (n % 2 == 0).then_some(0.0123));
                        let old = handed(|painter, rect| ruler_by_hand(painter, rect, &view, f, colour, c, fr, across, nm));
                        let new = handed(|painter, rect| {
                            let pane = RulerPane {
                                corners: [rect.left_top(), rect.right_top(), rect.left_bottom(), rect.right_bottom()].map(|q| view.to_image(rect, q)),
                                reach: (rect.width() + rect.height()) as f64 / view.zoom as f64,
                                zoom: view.zoom,
                                across,
                            };
                            let mut marks = Marks::default();
                            ruler(&mut marks, f, colour, c, fr, &pane, nm);
                            assert_eq!(marks.kept().len(), marks.all().len(), "a picture has all of a ruler");
                            let to = OnScreen { point: &|p| view.to_screen(rect, egui::vec2(p[0] as f32, p[1] as f32)), length: &|u| (u * view.zoom as f64) as f32, pane: rect };
                            paint_on_screen(painter, &to, marks.all());
                        });
                        assert!(old.len() >= 5);
                        most = most.max(old.len());
                        assert_eq!(new, old, "zoom {}, wave {f:?}, {fr:?}, across {across}", view.zoom);
                    }
                }
            }
        }
        assert!(most > 5 + LINES, "lines across the pane were drawn in some case");
    }
}
