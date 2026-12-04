//! The FFT in log-polar form: angle across (0 to 180 degrees, no repeat), log |g| up. In the main
//! area it has an angle profile and a radial profile along its edges, on the picture's own axes.

use std::sync::Arc;

use fsb_engine::filters::fft_view::{FftImage, POLAR_ANGLES, POLAR_RADII, Polar, angle_deg};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};

use crate::picture::compare::Which;
use crate::picture::display::Active;
use crate::picture::fft_pane::{FftHover, unit_of};
use crate::{App, picture::pane};

/// Width of the radial profile and height of the angle profile, with their axis labels.
const RADIAL_W: f32 = 118.0;
const ANGLE_H: f32 = 92.0;
/// Room in each strip for its axis labels.
const LABEL_W: f32 = 62.0;
const LABEL_H: f32 = 20.0;
/// The narrowest ranges the view can zoom to, in degrees and in log |g|.
const MIN_ANGLE: f64 = 2.0;
const MIN_LOG: f64 = 0.05;

/// The part of the log-polar picture on show: angle in degrees, and ln |g| with |g| in 1/nm (or
/// 1/px), so that it means the same on images of different magnification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarView {
    pub a: [f64; 2],
    pub y: [f64; 2],
}

impl PolarView {
    pub fn x_of(&self, r: Rect, angle: f64) -> f32 {
        r.left() + ((angle - self.a[0]) / (self.a[1] - self.a[0])) as f32 * r.width()
    }
    pub fn y_of(&self, r: Rect, log_g: f64) -> f32 {
        r.bottom() - ((log_g - self.y[0]) / (self.y[1] - self.y[0])) as f32 * r.height()
    }
    pub fn angle_at(&self, r: Rect, x: f32) -> f64 {
        self.a[0] + ((x - r.left()) / r.width()) as f64 * (self.a[1] - self.a[0])
    }
    pub fn log_at(&self, r: Rect, y: f32) -> f64 {
        self.y[0] + ((r.bottom() - y) / r.height()) as f64 * (self.y[1] - self.y[0])
    }

    /// Stay within the picture, and no narrower than can be read.
    fn clamped(mut self, full: PolarView) -> PolarView {
        let limit = |v: &mut [f64; 2], f: [f64; 2], least: f64| {
            let room = f[1] - f[0];
            let span = (v[1] - v[0]).clamp(least.min(room), room);
            // Rounding can put the top a hair below the bottom when the whole range is on show.
            let lo = v[0].clamp(f[0], (f[1] - span).max(f[0]));
            *v = [lo, lo + span];
        };
        limit(&mut self.a, full.a, MIN_ANGLE);
        limit(&mut self.y, full.y, MIN_LOG);
        self
    }

    /// Zoom by `k` (under 1 is closer) about a point, on either or both axes.
    fn zoomed(mut self, angle: Option<f64>, log_g: Option<f64>, k: f64) -> PolarView {
        if let Some(c) = angle {
            self.a = [c + (self.a[0] - c) * k, c + (self.a[1] - c) * k];
        }
        if let Some(c) = log_g {
            self.y = [c + (self.y[0] - c) * k, c + (self.y[1] - c) * k];
        }
        self
    }
}

/// The frequency at an angle and |g|. The angle is from the image's horizontal, anticlockwise.
pub fn g_at(angle: f64, size: f64) -> [f64; 2] {
    let t = angle.to_radians();
    [size * t.cos(), -size * t.sin()]
}

/// Profiles worked out for one picture and pair of bands.
struct Profiles {
    picture: u64,
    bands: [Option<(f64, f64)>; 2],
    angle: Vec<Option<f64>>,
    radial: Vec<Option<f64>>,
}

#[derive(Default)]
pub struct PolarState {
    /// Display: log-polar instead of Cartesian.
    pub on: bool,
    view: Option<PolarView>,
    /// The band the radial profile averages over, in degrees.
    angle_band: Option<(f64, f64)>,
    /// The band the angle profile averages over, in ln |g|.
    radius_band: Option<(f64, f64)>,
    /// What each version shows. The last stays until the next is ready.
    pub shown: [Option<Arc<Polar>>; Which::COUNT],
    /// The FFT each of those was made from, whose pixel size its axes and clicks must use.
    pub from: [Option<Arc<FftImage>>; Which::COUNT],
    profiles: [Option<Profiles>; 2],
}

impl PolarState {
    /// Pictures that must stay on the GPU.
    pub fn gpu_ids(&self) -> Vec<(u64, usize)> {
        self.shown.iter().flatten().map(|p| (p.picture.key, 0)).collect()
    }

    pub fn reset_view(&mut self) {
        self.view = None;
    }

    /// The part of this picture on show.
    pub fn view_of(&self, polar: &Polar, unit: f64) -> PolarView {
        let full = PolarView { a: [0.0, 180.0], y: [(polar.r_min * unit).ln(), (polar.r_max * unit).ln()] };
        self.view.unwrap_or(full).clamped(full)
    }
}

/// Height of the strip under the ordinary FFT in the main area, with its radial and angle profiles.
pub const UNDER_H: f32 = 104.0;

/// The size of the picture in a pane: in the main area the profiles take its left and bottom.
pub fn picture_size(rect: Rect, in_main: bool) -> [f32; 2] {
    if in_main { [(rect.width() - RADIAL_W).max(1.0), (rect.height() - ANGLE_H).max(1.0)] } else { [rect.width(), rect.height()] }
}

/// Round numbers on a log axis between these values: 1, 2 and 5 times powers of ten.
pub(crate) fn nice_ticks(lo: f64, hi: f64) -> Vec<f64> {
    if !(lo > 0.0 && hi > lo) {
        return vec![];
    }
    let mut out = Vec::new();
    let mut e = lo.log10().floor() as i32;
    while 10f64.powi(e) <= hi {
        for m in [1.0, 2.0, 5.0] {
            let v = m * 10f64.powi(e);
            if v >= lo && v <= hi {
                out.push(v);
            }
        }
        e += 1;
    }
    out
}

pub(crate) fn tick_text(v: f64) -> String {
    if v >= 10.0 { format!("{v:.0}") } else if v >= 1.0 { format!("{v:.1}") } else if v >= 0.1 { format!("{v:.2}") } else { format!("{v:.3}") }
}

impl App {
    /// The log-polar FFT in `rect`, with profiles if it is in the main area.
    pub(crate) fn polar_in(&mut self, ui: &mut egui::Ui, rect: Rect, slot: usize, which: Which, in_main: bool, side: usize) {
        let p = self.pal;
        let latest = self.fft.shown_of(which).filter(|_| which == Which::Final || self.fft.has_target(which));
        let impossible = latest.as_ref().is_some_and(|x| x.polar_impossible());
        // The picture and the FFT it was made from, which may be a step behind the latest.
        let m = self.fft.polar.from[which.index()].clone().filter(|_| latest.is_some() && !impossible);
        let polar = self.fft.polar.shown[which.index()].clone();
        let (Some(m), Some(polar)) = (m, polar) else {
            let resp = ui.allocate_rect(rect, Sense::click());
            if resp.is_pointer_button_down_on() {
                self.pic.disp.active = Active::Fft;
            }
            let text = if impossible { "Image too narrow" } else { "Working…" };
            ui.painter_at(rect).text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(12.0), p.text3);
            self.pane_outline(ui, rect, Active::Fft);
            let shown = self.fft.shown_of(which);
            self.fft_menu(&resp, shown.as_ref(), which);
            return;
        };
        let up_to_date = latest.as_ref().is_some_and(|x| Arc::ptr_eq(x, &m));
        let unit = unit_of(&m);
        let full = PolarView { a: [0.0, 180.0], y: [(polar.r_min * unit).ln(), (polar.r_max * unit).ln()] };
        let mut v = self.fft.polar.view.unwrap_or(full).clamped(full);
        // The picture, and the strips along its edges in the main area.
        let (pic, radial, angle) = if in_main {
            let pic = Rect::from_min_max(Pos2::new(rect.left() + RADIAL_W, rect.top()), Pos2::new(rect.right(), rect.bottom() - ANGLE_H));
            let radial = Rect::from_min_max(rect.left_top(), Pos2::new(pic.left(), pic.bottom()));
            let angle = Rect::from_min_max(Pos2::new(pic.left(), pic.bottom()), rect.right_bottom());
            (pic, Some(radial), Some(angle))
        } else {
            (rect, None, None)
        };
        let resp = ui.allocate_rect(pic, Sense::click_and_drag());
        let mut pressed = resp.is_pointer_button_down_on();
        if resp.dragged_by(egui::PointerButton::Primary) {
            let da = resp.drag_delta().x as f64 / pic.width() as f64 * (v.a[1] - v.a[0]);
            let dy = resp.drag_delta().y as f64 / pic.height() as f64 * (v.y[1] - v.y[0]);
            v.a = [v.a[0] - da, v.a[1] - da];
            v.y = [v.y[0] + dy, v.y[1] + dy];
        }
        // Wheel or pinch zooms about the pointer, two fingers on a trackpad pan.
        let (by, moved) = pane::gesture(ui);
        let wheel = by != 1.0;
        let zoom = 1.0 / by as f64;
        if let Some(q) = resp.hover_pos() {
            if wheel {
                v = v.zoomed(Some(v.angle_at(pic, q.x)), Some(v.log_at(pic, q.y)), zoom);
            }
            if moved != Vec2::ZERO {
                let da = moved.x as f64 / pic.width() as f64 * (v.a[1] - v.a[0]);
                let dy = moved.y as f64 / pic.height() as f64 * (v.y[1] - v.y[0]);
                v.a = [v.a[0] - da, v.a[1] - da];
                v.y = [v.y[0] + dy, v.y[1] + dy];
            }
            self.fft.hover = Some(FftHover { g: g_at(v.angle_at(pic, q.x), v.log_at(pic, q.y).exp()), calibrated: m.nm_per_px.is_some() });
        }
        // The profiles: drag to choose the band the other one averages over.
        if let Some(r) = radial {
            let strip = ui.interact(r, ui.scope_id().with(("radial profile", slot)), Sense::click_and_drag());
            pressed |= strip.is_pointer_button_down_on();
            if let Some(q) = strip.hover_pos() {
                if wheel {
                    v = v.zoomed(None, Some(v.log_at(pic, q.y)), zoom);
                }
                let (a0, a1) = self.fft.polar.angle_band.unwrap_or((v.a[0], v.a[1]));
                self.fft.hover = Some(FftHover { g: g_at((a0 + a1) / 2.0, v.log_at(pic, q.y).exp()), calibrated: m.nm_per_px.is_some() });
            }
            if strip.double_clicked() {
                self.fft.polar.radius_band = None;
            } else if strip.dragged_by(egui::PointerButton::Primary) {
                if let (Some(a), Some(b)) = (ui.input(|i| i.pointer.press_origin()), strip.interact_pointer_pos()) {
                    let (x, y) = (v.log_at(pic, a.y), v.log_at(pic, b.y));
                    self.fft.polar.radius_band = Some((x.min(y), x.max(y)));
                }
            }
        }
        if let Some(r) = angle {
            let strip = ui.interact(r, ui.scope_id().with(("angle profile", slot)), Sense::click_and_drag());
            pressed |= strip.is_pointer_button_down_on();
            if let Some(q) = strip.hover_pos() {
                if wheel {
                    v = v.zoomed(Some(v.angle_at(pic, q.x)), None, zoom);
                }
                let (y0, y1) = self.fft.polar.radius_band.unwrap_or((v.y[0], v.y[1]));
                self.fft.hover = Some(FftHover { g: g_at(v.angle_at(pic, q.x), ((y0 + y1) / 2.0).exp()), calibrated: m.nm_per_px.is_some() });
            }
            if strip.double_clicked() {
                self.fft.polar.angle_band = None;
            } else if strip.dragged_by(egui::PointerButton::Primary) {
                if let (Some(a), Some(b)) = (ui.input(|i| i.pointer.press_origin()), strip.interact_pointer_pos()) {
                    let (x, y) = (v.angle_at(pic, a.x).clamp(0.0, 180.0), v.angle_at(pic, b.x).clamp(0.0, 180.0));
                    self.fft.polar.angle_band = Some((x.min(y), x.max(y)));
                }
            }
        }
        if pressed {
            self.pic.disp.active = Active::Fft;
        }
        v = v.clamped(full);
        self.fft.polar.view = Some(v);
        // A click reads the frequency with this FFT's pixel size, so it must be of this image.
        if resp.clicked() && up_to_date && self.fft.is_current(which) {
            if let (Some(q), Some(find_in)) = (resp.interact_pointer_pos(), self.fft.spots_in(&m)) {
                self.polar_tools_click(&find_in, &v, pic, q);
            }
        }
        self.draw_polar(ui, pic, slot, which, &m, &polar, &v);
        self.draw_bands(ui, pic, &v);
        self.polar_tools_draw(ui, pic, &m, &v);
        self.polar_caption(ui, pic, &m, !up_to_date || self.fft.says_out_of_date(which));
        if let (Some(r), Some(a)) = (radial, angle) {
            self.draw_profiles(ui, pic, r, a, &polar, unit, m.nm_per_px.is_some(), &v, side);
        }
        self.pane_outline(ui, rect, Active::Fft);
        self.marks_right_polar(&resp, &v, pic, unit);
        if !self.measure.took_right {
            self.fft_menu(&resp, Some(&m), which);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_polar(&self, ui: &egui::Ui, pic: Rect, slot: usize, which: Which, m: &FftImage, polar: &Arc<Polar>, v: &PolarView) {
        let ppp = ui.ctx().pixels_per_point();
        let unit = unit_of(m);
        let zx = pic.width() / (v.a[1] - v.a[0]) as f32 * (180.0 / POLAR_ANGLES as f32);
        let zy = pic.height() / (v.y[1] - v.y[0]) as f32 * (polar.span() / POLAR_RADII as f64) as f32;
        let origin = Pos2::new(v.x_of(pic, 0.0), v.y_of(pic, (polar.r_max * unit).ln()));
        // Before and After share their limits, unless the output is another quantity.
        let shared = which.follows_before() && self.pic.cmp.shared;
        let before = if shared { self.fft.current_before().and_then(|b| b.polar()) } else { None };
        let levels = before.map_or(polar.levels, |b| b.levels);
        let l = self.fft_limits(levels, polar.signed);
        let c = fsb_engine::Look { lo: l.lo, hi: l.hi, gamma: l.gamma, map: self.pic.disp.shown(l.slot), mode: l.mode };
        let mut u = pane::uniforms(&self.pic.gpu, &polar.picture, 0, origin, [zx, zy], ppp, c, if self.args.software { 2 } else { 6 });
        u.smooth = 1;
        pane::paint(ui, pic, slot, &polar.picture, u, None, false);
    }

    /// The profiles' bands on the ordinary FFT, in the log-polar view's colour: two circles for
    /// the |g| band, and for the angle band two lines through the centre, across both halves (a
    /// spot and its mirror have one angle).
    pub(crate) fn draw_bands_on_fft(&self, ui: &egui::Ui, rect: Rect, v: &super::fft_pane::FftView) {
        let painter = ui.painter_at(rect);
        let stroke = Stroke::new(1.0, Color32::from_rgb(120, 220, 255));
        let centre = v.to_screen(rect, [0.0, 0.0]);
        if let Some((a, b)) = self.fft.polar.radius_band {
            for g in [a.exp(), b.exp()] {
                let r = (v.to_screen(rect, [g, 0.0]).x - centre.x).abs();
                painter.circle_stroke(centre, r, stroke);
            }
        }
        if let Some((a, b)) = self.fft.polar.angle_band {
            // Long enough to cross the pane whatever the zoom.
            let far = v.per_point(rect) * (rect.width() + rect.height()) as f64;
            for deg in [a, b] {
                let t = deg.to_radians();
                // Anticlockwise from the image's horizontal, with y down on screen.
                let d = [far * t.cos(), -far * t.sin()];
                painter.line_segment([v.to_screen(rect, [-d[0], -d[1]]), v.to_screen(rect, d)], stroke);
            }
        }
    }

    /// The chosen bands, marked on the picture.
    fn draw_bands(&self, ui: &egui::Ui, pic: Rect, v: &PolarView) {
        let painter = ui.painter_at(pic);
        let colour = Color32::from_rgb(120, 220, 255);
        if let Some((a, b)) = self.fft.polar.radius_band {
            for y in [v.y_of(pic, a), v.y_of(pic, b)] {
                painter.line_segment([Pos2::new(pic.left(), y), Pos2::new(pic.right(), y)], Stroke::new(1.0, colour));
            }
        }
        if let Some((a, b)) = self.fft.polar.angle_band {
            for x in [v.x_of(pic, a), v.x_of(pic, b)] {
                painter.line_segment([Pos2::new(x, pic.top()), Pos2::new(x, pic.bottom())], Stroke::new(1.0, colour));
            }
        }
    }

    fn polar_caption(&self, ui: &egui::Ui, pic: Rect, m: &FftImage, out_of_date: bool) {
        let what = if m.whole { "whole image".to_string() } else { format!("region {} × {} px", m.area.w, m.area.h) };
        let tail = if out_of_date { crate::picture::fft_pane::OUT_OF_DATE } else { "" };
        let painter = ui.painter_at(pic);
        let g = painter.layout_no_wrap(format!("FFT log-polar  ·  {what}{tail}"), egui::FontId::proportional(11.0), Color32::WHITE);
        let r = Rect::from_min_size(pic.min + egui::vec2(6.0, 6.0), g.size() + egui::vec2(8.0, 4.0));
        painter.rect_filled(r, 3.0, Color32::from_black_alpha(150));
        painter.galley(r.min + egui::vec2(4.0, 2.0), g, Color32::WHITE);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_profiles(&mut self, ui: &egui::Ui, pic: Rect, radial: Rect, angle: Rect, polar: &Arc<Polar>, unit: f64, calibrated: bool, v: &PolarView, side: usize) {
        let p = self.pal;
        let bands = [self.fft.polar.angle_band, self.fft.polar.radius_band];
        let fresh = self.fft.polar.profiles[side].as_ref().is_some_and(|c| c.picture == polar.picture.key && c.bands == bands);
        if !fresh {
            let radius = bands[1].map(|(a, b)| (a.exp() / unit, b.exp() / unit));
            self.fft.polar.profiles[side] = Some(Profiles { picture: polar.picture.key, bands, angle: polar.angle_profile(radius), radial: polar.radial_profile(bands[0]) });
        }
        let Some(c) = &self.fft.polar.profiles[side] else { return };
        let accent = p.accent;
        let colour = Stroke::new(1.3, p.text);
        // Angle profile, along the bottom of the picture.
        let painter = ui.painter_at(angle);
        painter.rect_filled(angle, 0.0, p.bg);
        let plot = Rect::from_min_max(angle.min + egui::vec2(0.0, 3.0), Pos2::new(angle.right(), angle.bottom() - LABEL_H));
        let shown: Vec<(usize, f64)> = c.angle.iter().enumerate().filter_map(|(i, x)| x.map(|q| (i, q))).filter(|(i, _)| {
            let a = Polar::angle_of_column(*i);
            a >= v.a[0] && a <= v.a[1]
        }).collect();
        let (lo, hi) = shown.iter().fold((f64::MAX, f64::MIN), |(a, b), q| (a.min(q.1), b.max(q.1)));
        if hi > lo {
            let pts: Vec<Pos2> = shown.iter().map(|(i, q)| Pos2::new(v.x_of(pic, Polar::angle_of_column(*i)), plot.bottom() - ((q - lo) / (hi - lo)) as f32 * plot.height())).collect();
            painter.add(egui::Shape::line(pts, colour));
        }
        if let Some((a, b)) = bands[0] {
            let r = Rect::from_min_max(Pos2::new(v.x_of(pic, a), plot.top()), Pos2::new(v.x_of(pic, b), plot.bottom()));
            painter.rect_filled(r, 0.0, accent.gamma_multiply(0.18));
        }
        let mut t = (v.a[0] / 30.0).ceil() * 30.0;
        while t <= v.a[1] + 1e-6 {
            let x = v.x_of(pic, t);
            painter.line_segment([Pos2::new(x, plot.bottom()), Pos2::new(x, plot.bottom() + 3.0)], Stroke::new(1.0, p.text3));
            painter.text(Pos2::new(x.max(angle.left() + 10.0).min(angle.right() - 12.0), plot.bottom() + 4.0), egui::Align2::CENTER_TOP, format!("{t:.0}°"), egui::FontId::proportional(10.0), p.text2);
            t += 30.0;
        }
        painter.text(plot.left_top() + egui::vec2(4.0, 1.0), egui::Align2::LEFT_TOP, "Angle", egui::FontId::proportional(10.0), p.text3);
        // Radial profile, along the left of the picture, growing leftwards from it.
        let painter = ui.painter_at(radial);
        painter.rect_filled(radial, 0.0, p.bg);
        let plot = Rect::from_min_max(Pos2::new(radial.left() + LABEL_W, radial.top()), Pos2::new(radial.right() - 2.0, radial.bottom()));
        // On a log scale: the FFT falls by orders of magnitude from the centre outwards. A signed
        // residual has no log, so it stays linear.
        let height = |q: f64| if polar.signed { q } else { q.max(1e-30).ln() };
        let shown: Vec<(f64, f64)> = c.radial.iter().enumerate().filter_map(|(j, x)| x.map(|q| ((polar.r_of_row(j as f64) * unit).ln(), height(q)))).filter(|(y, _)| *y >= v.y[0] && *y <= v.y[1]).collect();
        let (lo, hi) = shown.iter().fold((f64::MAX, f64::MIN), |(a, b), q| (a.min(q.1), b.max(q.1)));
        if hi > lo {
            let pts: Vec<Pos2> = shown.iter().map(|(y, q)| Pos2::new(plot.right() - ((q - lo) / (hi - lo)) as f32 * plot.width(), v.y_of(pic, *y))).collect();
            painter.add(egui::Shape::line(pts, colour));
        }
        if let Some((a, b)) = bands[1] {
            let r = Rect::from_min_max(Pos2::new(plot.left(), v.y_of(pic, b)), Pos2::new(plot.right(), v.y_of(pic, a)));
            painter.rect_filled(r, 0.0, accent.gamma_multiply(0.18));
        }
        for g in nice_ticks(v.y[0].exp(), v.y[1].exp()) {
            let y = v.y_of(pic, g.ln());
            painter.line_segment([Pos2::new(plot.left() - 3.0, y), Pos2::new(plot.left(), y)], Stroke::new(1.0, p.text3));
            let (per, len) = if calibrated { ("/nm", "nm") } else { ("/px", "px") };
            let text = format!("{} {per}\n{} {len}", tick_text(g), tick_text(1.0 / g));
            painter.text(Pos2::new(plot.left() - 5.0, y), egui::Align2::RIGHT_CENTER, text, egui::FontId::proportional(9.5), p.text2);
        }
    }

    /// Under the ordinary FFT in the main area (Nick, 28 Nov): its radial profile, against |g| on a
    /// log scale, and its angle profile, from the same sums as the log-polar view's. Dragging on one
    /// chooses the band the other averages over, the same bands as the log-polar view's; a
    /// double-click goes back to all of it.
    pub(crate) fn profiles_under_fft(&mut self, ui: &egui::Ui, strip: Rect, m: &Arc<FftImage>, slot: usize, side: usize) {
        // Each half of a split keeps its own: with one between them, two FFTs worked theirs out
        // again every frame.
        let side = side.min(1);
        let p = self.pal;
        let painter = ui.painter_at(strip);
        painter.rect_filled(strip, 0.0, p.bg);
        let Some(polar) = m.polar() else {
            if !m.polar_impossible() {
                self.fft.worker.want_polar(vec![m.clone()]);
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
                painter.text(strip.center(), egui::Align2::CENTER_CENTER, "Working…", egui::FontId::proportional(11.0), p.text3);
            }
            return;
        };
        let unit = unit_of(m);
        let calibrated = m.nm_per_px.is_some();
        let parts = strip_parts(strip);
        // ln |g| across the radial plot, degrees across the angle plot.
        let (g0, g1) = ((polar.r_min * unit).ln(), (polar.r_max * unit).ln());
        let input = strip_input(ui, &parts, ui.scope_id().with(("profiles under fft", slot)), (g0, g1), 180.0);
        if let Some(b) = input.radius_band {
            self.fft.polar.radius_band = b;
        }
        if let Some(b) = input.angle_band {
            self.fft.polar.angle_band = b;
        }
        if input.pressed {
            self.pic.disp.active = Active::Fft;
        }
        let bands = [self.fft.polar.angle_band, self.fft.polar.radius_band];
        let fresh = self.fft.polar.profiles[side].as_ref().is_some_and(|c| c.picture == polar.picture.key && c.bands == bands);
        if !fresh {
            let radius = bands[1].map(|(a, b)| (a.exp() / unit, b.exp() / unit));
            self.fft.polar.profiles[side] = Some(Profiles { picture: polar.picture.key, bands, angle: polar.angle_profile(radius), radial: polar.radial_profile(bands[0]) });
        }
        let Some(c) = &self.fft.polar.profiles[side] else { return };
        // Right-click either profile: both, as a table.
        if input.save {
            let (per, len) = if calibrated { ("1/nm", "nm") } else { ("1/px", "px") };
            let mut rows: Vec<Vec<String>> = c.radial.iter().enumerate().filter_map(|(j, x)| x.map(|q| {
                let g = polar.r_of_row(j as f64) * unit;
                vec!["radial".into(), g.to_string(), (1.0 / g).to_string(), q.to_string()]
            })).collect();
            rows.extend(c.angle.iter().enumerate().filter_map(|(i, x)| x.map(|q| vec!["angle".into(), Polar::angle_of_column(i).to_string(), String::new(), q.to_string()])));
            let text = crate::out::csv_out::csv(&["profile", &format!("|g| ({per}) or angle (degrees)"), &format!("spacing ({len})"), "mean magnitude"], &rows);
            self.save_csv("fft_profiles", text);
            return;
        }
        // A signed residual has no log, so it stays linear.
        let height = |q: f64| if polar.signed { q } else { q.max(1e-30).ln() };
        // Radial: row j is at |g| = r_of_row(j).
        let radial: Vec<(f64, f64)> = c.radial.iter().enumerate().filter_map(|(j, x)| x.map(|q| ((polar.r_of_row(j as f64) * unit).ln(), height(q)))).collect();
        // Angle: 0 to 180 degrees, anticlockwise from the image's horizontal.
        let angle: Vec<(f64, f64)> = c.angle.iter().enumerate().filter_map(|(i, x)| x.map(|q| (Polar::angle_of_column(i), q))).collect();
        let (per, len) = if calibrated { ("/nm", "nm") } else { ("/px", "px") };
        let ticks: Vec<(f64, String)> = nice_ticks(g0.exp(), g1.exp()).into_iter().map(|g| (g.ln(), format!("{} {per}\n{} {len}", tick_text(g), tick_text(1.0 / g)))).collect();
        strip_draw(ui, &p, &parts, (g0, g1), &radial, &ticks, 180.0, &angle, bands);
    }

    /// A click on the picture: remove the mark there, or look for a spot.
    pub(crate) fn polar_click(&mut self, m: &Arc<FftImage>, v: &PolarView, pic: Rect, q: Pos2) {
        let Some(image) = self.marks_image() else { return };
        let unit = unit_of(m);
        if self.remove_mark_where(image, |f| {
            let at = Pos2::new(v.x_of(pic, angle_deg(f)), v.y_of(pic, (f[0].hypot(f[1]) * unit).ln()));
            at.distance(q) <= 9.0
        }) {
            return;
        }
        let (angle, log_g) = (v.angle_at(pic, q.x), v.log_at(pic, q.y));
        let g = g_at(angle, log_g.exp());
        let click = [g[0] / unit, g[1] / unit];
        // Ten screen points, along the arc and along the radius, in FFT pixels.
        let size = log_g.exp() / unit / m.df;
        let along_arc = 10.0 / pic.width() as f64 * (v.a[1] - v.a[0]).to_radians() * size;
        let along_r = 10.0 / pic.height() as f64 * (v.y[1] - v.y[0]) * size;
        self.ask_spot(image, m, click, along_arc.max(along_r).max(2.0));
    }

    /// Display: Cartesian or log-polar, in the FFT's right-click menu.
    pub(crate) fn polar_choice(&mut self, ui: &mut egui::Ui) {
        let p = self.pal;
        ui.label(RichText::new("Display").size(11.0).color(p.text3));
        ui.horizontal(|ui| {
            if ui.selectable_label(!self.fft.polar.on, "Cartesian").clicked() {
                self.fft.polar.on = false;
            }
            let polar = ui.selectable_label(self.fft.polar.on, "Log-polar");
            self.layers.note_rect("polar_on", polar.rect);
            if polar.clicked() {
                self.fft.polar.on = true;
            }
        });
    }
}

/// A strip of two profiles: the radial one on the left, the angle one on the right, and the plot
/// inside each (`rp`, `ap`), leaving room for the name above and the axis labels below. Used under
/// the FFT and under a 4D-STEM pattern.
pub(crate) struct StripParts {
    pub radial: Rect,
    pub angle: Rect,
    pub rp: Rect,
    pub ap: Rect,
}

pub(crate) fn strip_parts(strip: Rect) -> StripParts {
    let gap = 14.0;
    let half = ((strip.width() - gap) / 2.0).max(1.0);
    let radial = Rect::from_min_size(strip.min, egui::vec2(half, strip.height()));
    let angle = Rect::from_min_max(Pos2::new(radial.right() + gap, strip.top()), strip.right_bottom());
    let label_h = 24.0;
    let inner = |r: Rect| Rect::from_min_max(r.min + egui::vec2(6.0, 16.0), Pos2::new(r.right() - 6.0, r.bottom() - label_h));
    StripParts { radial, angle, rp: inner(radial), ap: inner(angle) }
}

/// What the pointer did on a strip of profiles: a band dragged out on one (for the other to
/// average over), or `Some(None)` after a double-click for all of it; a press; Save CSV… asked for.
#[derive(Default)]
pub(crate) struct StripInput {
    pub radius_band: Option<Option<(f64, f64)>>,
    pub angle_band: Option<Option<(f64, f64)>>,
    pub pressed: bool,
    pub save: bool,
}

/// Take the pointer on a strip of profiles. `r_range`: the ends of the radial axis, in the units
/// its band is kept in; `turn`: the end of the angle axis in degrees (180 or 360).
pub(crate) fn strip_input(ui: &egui::Ui, parts: &StripParts, id: egui::Id, r_range: (f64, f64), turn: f64) -> StripInput {
    let (rp, ap) = (parts.rp, parts.ap);
    let (g0, g1) = r_range;
    let g_at = |x: f32| g0 + ((x - rp.left()) / rp.width()).clamp(0.0, 1.0) as f64 * (g1 - g0);
    let a_at = |x: f32| ((x - ap.left()) / ap.width()).clamp(0.0, 1.0) as f64 * turn;
    let mut out = StripInput::default();
    let rs = ui.interact(parts.radial, id.with("radial"), Sense::click_and_drag());
    if rs.double_clicked() {
        out.radius_band = Some(None);
    } else if rs.dragged_by(egui::PointerButton::Primary) {
        if let (Some(a), Some(b)) = (ui.input(|i| i.pointer.press_origin()), rs.interact_pointer_pos()) {
            let (x, y) = (g_at(a.x), g_at(b.x));
            out.radius_band = Some(Some((x.min(y), x.max(y))));
        }
    }
    let st = ui.interact(parts.angle, id.with("angle"), Sense::click_and_drag());
    if st.double_clicked() {
        out.angle_band = Some(None);
    } else if st.dragged_by(egui::PointerButton::Primary) {
        if let (Some(a), Some(b)) = (ui.input(|i| i.pointer.press_origin()), st.interact_pointer_pos()) {
            let (x, y) = (a_at(a.x), a_at(b.x));
            out.angle_band = Some(Some((x.min(y), x.max(y))));
        }
    }
    out.pressed = rs.is_pointer_button_down_on() || st.is_pointer_button_down_on();
    // Right-click either profile: both, as a table.
    for r in [&rs, &st] {
        r.context_menu(|ui| {
            if ui.button("Save CSV…").clicked() {
                out.save = true;
                ui.close();
            }
        });
    }
    out
}

/// Draw a strip of profiles: `radial` as (place on its axis, height) with the axis's ticks
/// (place, label), `angle` as (degrees, height) from 0 to `turn`; each is scaled to fill its
/// plot, and the bands each averages the other over ([angle, radius]) are shaded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn strip_draw(ui: &egui::Ui, p: &crate::style::Pal, parts: &StripParts, r_range: (f64, f64), radial: &[(f64, f64)], r_ticks: &[(f64, String)], turn: f64, angle: &[(f64, f64)], bands: [Option<(f64, f64)>; 2]) {
    let (rp, ap) = (parts.rp, parts.ap);
    let (g0, g1) = r_range;
    let x_of_g = |lg: f64| rp.left() + ((lg - g0) / (g1 - g0)) as f32 * rp.width();
    let x_of_a = |a: f64| ap.left() + (a / turn) as f32 * ap.width();
    let painter = ui.painter_at(parts.radial.union(parts.angle));
    let line = Stroke::new(1.3, p.text);
    let band_fill = p.accent.gamma_multiply(0.18);
    let small = egui::FontId::proportional(10.0);
    let draw = |plot: Rect, pts: Vec<(f32, f64)>| {
        let (lo, hi) = pts.iter().fold((f64::MAX, f64::MIN), |(a, b), q| (a.min(q.1), b.max(q.1)));
        if hi > lo {
            let line_pts: Vec<Pos2> = pts.iter().map(|(x, q)| Pos2::new(*x, plot.bottom() - ((q - lo) / (hi - lo)) as f32 * plot.height())).collect();
            painter.add(egui::Shape::line(line_pts, line));
        }
    };
    if let Some((a, b)) = bands[1] {
        painter.rect_filled(Rect::from_min_max(Pos2::new(x_of_g(a), rp.top()), Pos2::new(x_of_g(b), rp.bottom())), 0.0, band_fill);
    }
    draw(rp, radial.iter().map(|(g, q)| (x_of_g(*g), *q)).collect());
    for (g, text) in r_ticks {
        let x = x_of_g(*g);
        painter.line_segment([Pos2::new(x, rp.bottom()), Pos2::new(x, rp.bottom() + 3.0)], Stroke::new(1.0, p.text3));
        painter.text(Pos2::new(x, rp.bottom() + 4.0), egui::Align2::CENTER_TOP, text, egui::FontId::proportional(9.5), p.text2);
    }
    painter.text(parts.radial.left_top() + egui::vec2(6.0, 2.0), egui::Align2::LEFT_TOP, "Radial", small.clone(), p.text3);
    if let Some((a, b)) = bands[0] {
        painter.rect_filled(Rect::from_min_max(Pos2::new(x_of_a(a), ap.top()), Pos2::new(x_of_a(b), ap.bottom())), 0.0, band_fill);
    }
    draw(ap, angle.iter().map(|(a, q)| (x_of_a(*a), *q)).collect());
    let step = if turn > 180.0 { 60 } else { 30 };
    for t in (0..=turn as usize).step_by(step) {
        let x = x_of_a(t as f64);
        painter.line_segment([Pos2::new(x, ap.bottom()), Pos2::new(x, ap.bottom() + 3.0)], Stroke::new(1.0, p.text3));
        painter.text(Pos2::new(x, ap.bottom() + 4.0), egui::Align2::CENTER_TOP, format!("{t}°"), small.clone(), p.text2);
    }
    painter.text(parts.angle.left_top() + egui::vec2(6.0, 2.0), egui::Align2::LEFT_TOP, "Angle", small, p.text3);
}

/// Round numbers from `lo` to `hi` for a linear axis, about six of them.
pub(crate) fn linear_ticks(lo: f64, hi: f64) -> Vec<f64> {
    crate::axis::ticks(lo, hi, 6, crate::axis::Spacing::AtMost).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_view_maps_axes_both_ways() {
        let r = Rect::from_min_size(Pos2::new(50.0, 20.0), egui::vec2(720.0, 400.0));
        let v = PolarView { a: [30.0, 120.0], y: [-1.0, 2.0] };
        assert!((v.angle_at(r, v.x_of(r, 77.0)) - 77.0).abs() < 1e-4);
        assert!((v.log_at(r, v.y_of(r, 0.5)) - 0.5).abs() < 1e-4);
        // Higher |g| is further up.
        assert!(v.y_of(r, 1.0) < v.y_of(r, 0.0));
    }

    #[test]
    fn the_view_stays_on_the_picture() {
        let full = PolarView { a: [0.0, 180.0], y: [-2.0, 3.0] };
        let v = PolarView { a: [-30.0, 40.0], y: [2.0, 9.0] }.clamped(full);
        assert!(v.a[0] >= 0.0 && v.a[1] <= 180.0 && v.y[0] >= -2.0 && v.y[1] <= 3.0);
        let tight = PolarView { a: [10.0, 10.5], y: [1.0, 1.001] }.clamped(full);
        assert!(tight.a[1] - tight.a[0] >= MIN_ANGLE - 1e-9);
    }

    #[test]
    fn an_angle_and_size_give_the_frequency_of_that_direction() {
        let g = g_at(30.0, 2.0);
        assert!((angle_deg(g) - 30.0).abs() < 1e-9);
        assert!((g[0].hypot(g[1]) - 2.0).abs() < 1e-9);
        assert!(g[1] < 0.0, "up the screen is negative y");
    }

    #[test]
    fn log_axis_ticks_are_round_numbers() {
        assert_eq!(nice_ticks(0.8, 12.0), vec![1.0, 2.0, 5.0, 10.0]);
        assert!(nice_ticks(3.0, 3.5).is_empty());
    }
}
