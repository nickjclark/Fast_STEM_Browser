//! The spectrum view in the window. A spectrum image picked in the channel list shows as the
//! picture of an Energy window: the spectrum on the left, the image on the right. The image is
//! made by the engine from the file's graph, like any other picture; the pane on the left is the
//! spectrum image's own spectrum, and the window drawn on it is the settings of the Energy window
//! box that makes the picture (or the one whose Edit energy window was pressed).
//!
//! - On the image: the pointer shows that position's spectrum; a click keeps it; a drag sums a
//!   rectangle's spectra. Sum (top right of the spectrum) goes back to the whole image's.
//! - On the spectrum: a drag makes an energy window (or moves or resizes the one there) by writing
//!   the box's From and To, one step of Undo a drag, and the image follows through the engine:
//!   a quick picture while the drag goes on, the exact one when it is let go. Wheel zooms the
//!   energy axis; double-click shows all of it.
//!
//! The spectrum image itself arrives with the engine's results for the picture
//! (`filters::asking::ScanNow`); the sums are made off the window's thread (`Picks`). The window
//! keeps only how you look: the zoom of the energy axis, Log, and the positions picked.

use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use fsb_engine::graph::{BoxId, Curves, OutRef};
use fsb_engine::filters::{Params, Value};
use fsb_engine::spectrum::boxes::EnergyWindow;
use fsb_engine::spectrum::picks::Picks;
use fsb_engine::spectrum::{self as sp, EelsSignal, EnergyAxis, LossKind};

use crate::App;
use crate::plot::{self, PlotMap, PlotView};
use crate::picture::pane::PanZoom;

mod comps;
#[cfg(feature = "dev")]
pub(crate) mod script;

/// What a drag on the spectrum is doing: making a window from an energy, moving the window (by
/// the energy grabbed), or moving one edge.
#[derive(Clone, Copy)]
enum PlotDrag {
    New(f64),
    Move(f64, (f64, f64)),
    Left,
    Right,
}

#[derive(Default)]
pub(crate) struct SpecUi {
    /// The file and spectrum image the pane was last of.
    of: Option<(u64, OutRef)>,
    /// The spectrum image the picks and Log were last set for.
    sig: std::sync::Weak<EelsSignal>,
    picks: Picks,
    /// Scan positions picked on the image; `None` for the whole image.
    pick: Option<sp::Rect>,
    /// The position under the pointer.
    pub hover: Option<[usize; 2]>,
    scan_drag: Option<Vec2>,
    /// The spectrum pane's energy range shown, `None` for all; counts on a log scale.
    view: Option<(f64, f64)>,
    pub log: bool,
    plot_drag: Option<PlotDrag>,
    /// The maps of the components' strip as pictures, for which set of components.
    comp_tex: Option<(u64, Vec<egui::TextureHandle>)>,
    /// Whether In the rectangle and In the energy window were ticked on the PCA or NMF box the
    /// last time it was looked at.
    ticks: Option<(BoxId, bool, bool)>,
}

/// The energy window a box's settings stand for: both ends Auto is none, one Auto runs to that end
/// of the axis.
fn window_of(v: &Params, e: &EnergyAxis) -> Option<(f64, f64)> {
    let at = |i: usize| v.get(i).map_or(f64::NAN, |x| x.num());
    let (a, b) = (at(EnergyWindow::FROM), at(EnergyWindow::TO));
    if a.is_nan() && b.is_nan() {
        return None;
    }
    Some((if a.is_nan() { e.offset } else { a }, if b.is_nan() { e.end() } else { b }))
}

/// Settings with the window `w`, or Auto at both ends for none.
fn with_window(v: &Params, w: Option<(f64, f64)>) -> Params {
    let mut v = v.clone();
    let (a, b) = w.unwrap_or((f64::NAN, f64::NAN));
    v[EnergyWindow::FROM] = Value::Num(a);
    v[EnergyWindow::TO] = Value::Num(b);
    v
}

/// The rectangle of scan positions between image points `a` and `b`, both included.
fn cells(a: Vec2, b: Vec2, nx: usize, ny: usize) -> sp::Rect {
    let cell = |v: f32, n: usize| (v.floor().max(0.0) as usize).min(n.saturating_sub(1));
    let (x0, x1) = (cell(a.x.min(b.x), nx), cell(a.x.max(b.x), nx));
    let (y0, y1) = (cell(a.y.min(b.y), ny), cell(a.y.max(b.y), ny));
    sp::Rect { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 }
}

impl App {
    /// The spectrum image the pane is of, once the engine has sent it.
    fn spectrum_signal(&self) -> Option<Arc<EelsSignal>> {
        let view = self.layers.spectrum_view()?;
        let now = self.layers.scan_now()?;
        now.signal().filter(|_| now.data_of.as_ref() == Some(&view.si)).cloned()
    }

    /// What the box in hand marks on this energy axis, when it has a box in hand.
    fn marks_on(&self, file: u64, axis: &EnergyAxis) -> Option<fsb_engine::graph::SpectrumMarks> {
        let node = self.layers.recipe(file)?.graph().node(BoxId(self.layers.in_hand()?))?;
        match &node.what {
            fsb_engine::graph::What::Box(def) => Some(def.spectrum_marks_on(&node.v, axis)),
            _ => None,
        }
    }

    /// The energy window box in hand, with its file and settings.
    fn spectrum_hand(&self) -> Option<(u64, BoxId, Params)> {
        let view = self.layers.spectrum_view()?;
        let (file, _) = self.layers.file_on_screen()?;
        let (id, v) = self.layers.window_in_hand(file, &view)?;
        Some((file, id, v))
    }

    /// Nothing is being read or made for the spectrum view and the picture is the finished one
    /// (for `--screenshot`).
    #[cfg(feature = "dev")]
    pub(crate) fn spectrum_settled(&self) -> bool {
        if !self.spectrum_on() {
            return true;
        }
        match self.layers.scan_now() {
            Some(n) => self.spectrum_signal().is_some() && n.full && self.spec.picks.settled(),
            None => false,
        }
    }

    /// Once a frame: what was picked for the last spectrum image is let go when another comes, and
    /// the sums wanted for this one are made.
    pub(crate) fn spectrum_step(&mut self, ctx: &egui::Context) {
        let view = self.layers.spectrum_view().filter(|_| self.spectrum_on());
        let key = view.zip(self.layers.file_on_screen()).map(|(v, (file, _))| (file, v.si));
        if self.spec.of != key {
            let log = self.spec.log;
            self.spec = SpecUi { of: key, log, ..SpecUi::default() };
        }
        self.spectrum_ticks();
        let Some(sig) = self.spectrum_signal() else { return };
        let f = &mut self.spec;
        if !f.sig.ptr_eq(&Arc::downgrade(&sig)) {
            // EDS counts at the lowest energies (the detector's noise peak) dwarf the X-ray lines.
            if f.sig.upgrade().is_none_or(|old| old.kind != sig.kind) {
                f.log = sig.kind == LossKind::Eds;
            }
            f.sig = Arc::downgrade(&sig);
            f.pick = f.pick.filter(|r| r.x + r.w <= sig.nx && r.y + r.h <= sig.ny);
        }
        if let Some(d) = f.picks.step(&sig, f.pick, crate::repaint(ctx)) {
            ctx.request_repaint_after(d);
        }
    }

    /// What the image shows, for its label and for saving: the window as the box has it, with
    /// "≈ " while the exact image is on its way.
    pub(crate) fn spectrum_image_name(&self) -> Option<String> {
        let view = self.layers.spectrum_view()?;
        let (file, _) = self.layers.file_on_screen()?;
        let tool = view.tool?;
        let exact = self.layers.scan_now().is_none_or(|n| n.full);
        if !exact {
            if let Some(n) = self.layers.note_of(tool) {
                return Some(n.clone());
            }
        }
        self.tool_summary(file, tool)
    }

    /// On the image (`rect`, pan and zoom `view`): the pointer's position gives its spectrum, a
    /// click keeps it, a drag sums a rectangle. True while a drag is picking.
    pub(crate) fn spectrum_scan_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, view: &PanZoom) -> bool {
        let Some(s) = self.spectrum_signal() else { return false };
        let f = &mut self.spec;
        let at = |q: Pos2| view.to_image(rect, q);
        let inside = |v: Vec2| v.x >= 0.0 && v.y >= 0.0 && v.x < s.nx as f32 && v.y < s.ny as f32;
        f.hover = resp.hover_pos().map(at).filter(|v| inside(*v)).map(|v| [v.x as usize, v.y as usize]);
        if resp.drag_started_by(egui::PointerButton::Primary) {
            f.scan_drag = ui.input(|i| i.pointer.press_origin()).filter(|q| rect.contains(*q)).map(at);
        }
        if let Some(a) = f.scan_drag {
            if let Some(q) = resp.interact_pointer_pos() {
                f.pick = Some(cells(a, at(q), s.nx, s.ny));
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.scan_drag = None;
            }
            return true;
        }
        if resp.clicked() {
            if let Some(v) = resp.interact_pointer_pos().map(at) {
                f.pick = inside(v).then(|| cells(v, v, s.nx, s.ny));
            }
        }
        false
    }

    /// The positions picked, outlined on the image in `rect` (pan and zoom `pz`).
    pub(crate) fn spectrum_scan_draw(&self, ui: &egui::Ui, rect: Rect, pz: &PanZoom) {
        let Some(r) = self.spec.pick else { return };
        let a = pz.to_screen(rect, Vec2::new(r.x as f32, r.y as f32));
        let b = pz.to_screen(rect, Vec2::new((r.x + r.w) as f32, (r.y + r.h) as f32));
        let r = Rect::from_min_max(a, b);
        let r = Rect::from_center_size(r.center(), r.size().max(Vec2::splat(5.0)));
        let p = ui.painter_at(rect);
        p.rect_stroke(r, 0.0, Stroke::new(3.0, Color32::from_black_alpha(160)), egui::StrokeKind::Middle);
        p.rect_stroke(r, 0.0, Stroke::new(1.5, Color32::WHITE), egui::StrokeKind::Middle);
    }

    /// The spectrum pane in `rect`: the curve, its axes, the energy window to drag.
    pub(crate) fn spectrum_plot(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let Some(sig) = self.spectrum_signal() else {
            ui.painter_at(rect).rect_filled(rect, 0.0, p.bgv);
            return;
        };
        let hand = self.spectrum_hand();
        // The spectrum of the component picked, when there is one; else the pointer's, the pick's or the whole image's.
        let curve = self.spectrum_component_curve().or_else(|| {
            let f = &mut self.spec;
            f.picks.curve(&sig, f.hover, f.pick)
        });
        let marks = self.layers.file_on_screen().map(|(file, _)| self.marks_on(file, &sig.energy).unwrap_or_else(|| self.layers.marks_in_hand(file))).unwrap_or_default();
        let f = &mut self.spec;
        let window = hand.as_ref().and_then(|(_, _, v)| window_of(v, &sig.energy));
        let e = sig.energy.clone();
        let unit = if e.calibrated { e.unit.clone() } else { String::new() };
        let curves = match &curve {
            Some((c, name)) => Curves { start: c.axis.offset, step: c.axis.dispersion, unit, value_unit: "counts".into(), each: vec![(name.clone(), (*c.v).clone())] },
            None => Curves { start: e.offset, step: e.dispersion, unit, value_unit: "counts".into(), each: vec![(String::new(), vec![f64::NAN; e.channels])] },
        };
        let mut state = PlotView { view: f.view, log: f.log };
        // The energy window.
        let under = |painter: &egui::Painter, m: &PlotMap| {
            let Some((a, b)) = window else { return };
            let c = e.channels_between(a, b);
            let (wa, wb) = (m.sx(e.energy(c.start) - e.dispersion / 2.0), m.sx(e.energy(c.end) - e.dispersion / 2.0));
            let r = Rect::from_x_y_ranges(wa.max(m.plot.left())..=wb.min(m.plot.right()), m.plot.y_range());
            if r.width() > 0.0 {
                painter.rect_filled(r, 0.0, p.accent.gamma_multiply(0.25));
            }
            for x in [wa, wb] {
                if x >= m.plot.left() && x <= m.plot.right() {
                    painter.line_segment([Pos2::new(x, m.plot.top()), Pos2::new(x, m.plot.bottom())], Stroke::new(1.0, p.accent));
                }
            }
        };
        // What the box in hand marks: the stretch a background is fitted to and an edge's onset.
        let over = |painter: &egui::Painter, m: &PlotMap| {
            if let Some((a, b)) = marks.window {
                let r = Rect::from_x_y_ranges(m.sx(a).max(m.plot.left())..=m.sx(b).min(m.plot.right()), m.plot.y_range());
                if r.width() > 0.0 {
                    painter.rect_filled(r, 0.0, p.accent.gamma_multiply(0.15));
                }
            }
            for (at, name) in &marks.faint {
                let x = m.sx(*at);
                if x >= m.plot.left() && x <= m.plot.right() {
                    painter.line_segment([Pos2::new(x, m.plot.top()), Pos2::new(x, m.plot.bottom())], Stroke::new(1.0, p.accent.gamma_multiply(0.4)));
                    painter.text(Pos2::new(x + 3.0, m.plot.top() + 18.0), egui::Align2::LEFT_TOP, name, egui::FontId::proportional(10.0), p.accent.gamma_multiply(0.6));
                }
            }
            for (at, name) in &marks.lines {
                let x = m.sx(*at);
                if x >= m.plot.left() && x <= m.plot.right() {
                    painter.line_segment([Pos2::new(x, m.plot.top()), Pos2::new(x, m.plot.bottom())], Stroke::new(1.0, p.accent));
                    painter.text(Pos2::new(x + 3.0, m.plot.top() + 4.0), egui::Align2::LEFT_TOP, name, egui::FontId::proportional(11.0), p.accent);
                }
            }
        };
        let map = plot::draw(ui, &p, rect, &curves, &mut state, &mut |painter: &egui::Painter, m: &PlotMap| {
            under(painter, m);
            over(painter, m);
        });
        f.view = state.view;
        let Some(map) = map else { return };
        let (plot, sx, ex, resp) = (map.plot, |v: f64| map.sx(v), |x: f32| map.ex(x), &map.resp);
        let painter = ui.painter_at(rect);
        let font = egui::FontId::proportional(11.0);
        // The window's energies.
        if let Some((a, b)) = window {
            let c = e.channels_between(a, b);
            let d = if e.dispersion < 0.1 { 2 } else if e.dispersion < 1.0 { 1 } else { 0 };
            let txt = format!("{:.d$}–{:.d$} {}", e.energy(c.start), e.energy(c.end), e.unit);
            painter.text(Pos2::new(plot.right() - 4.0, plot.top() + 4.0), egui::Align2::RIGHT_TOP, txt, font, p.accent);
        }
        // Pressing and dragging.
        let grab = |x: f32| -> Option<PlotDrag> {
            let (a, b) = window?;
            let c = e.channels_between(a, b);
            let (wa, wb) = (sx(e.energy(c.start) - e.dispersion / 2.0), sx(e.energy(c.end) - e.dispersion / 2.0));
            if (x - wa).abs() <= 5.0 {
                Some(PlotDrag::Left)
            } else if (x - wb).abs() <= 5.0 {
                Some(PlotDrag::Right)
            } else if x > wa && x < wb {
                Some(PlotDrag::Move(ex(x), (a, b)))
            } else {
                None
            }
        };
        if let Some(q) = resp.hover_pos() {
            if matches!(grab(q.x), Some(PlotDrag::Left | PlotDrag::Right)) {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
        }
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(q) = ui.input(|i| i.pointer.press_origin()) {
                f.plot_drag = Some(grab(q.x).unwrap_or(PlotDrag::New(ex(q.x))));
            }
        }
        let mut changed = None;
        if let (Some(d), Some(q)) = (f.plot_drag, resp.interact_pointer_pos()) {
            let v = ex(q.x.clamp(plot.left(), plot.right()));
            let lo = |a: f64, b: f64| (a.min(b), a.max(b));
            changed = Some(match (d, window) {
                (PlotDrag::New(a), _) => lo(a, v),
                (PlotDrag::Move(at, (a, b)), _) => (a + v - at, b + v - at),
                (PlotDrag::Left, Some((_, b))) => lo(v, b),
                (PlotDrag::Right, Some((a, _))) => lo(a, v),
                (_, None) => lo(v, v),
            });
        }
        let released = f.plot_drag.is_some() && (resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()));
        let dragging = f.plot_drag.is_some() && !released;
        if released {
            f.plot_drag = None;
        }
        // The change is made to the box's settings: the picture follows through the engine, and a
        // drag is one step of Undo.
        let mut released = released;
        if let (Some(w), Some((file, id, v))) = (changed, hand) {
            let new = with_window(&v, Some(w));
            if new != v {
                self.layers.set_box(file, id.0, new);
                self.layers.pane_changed(dragging, released);
                released = false;
            }
        }
        if released {
            self.layers.pane_changed(false, true);
        }
    }

    /// A pane's own buttons, right to left: the spectrum's Fit, Log and Sum (`plot`); the image's
    /// Sum, after its 1:1 and Fit.
    pub(crate) fn spectrum_corner(&mut self, ui: &mut egui::Ui, plot: bool) {
        if plot {
            let f = &mut self.spec;
            if ui.small_button("Fit").on_hover_text("Show every energy").clicked() {
                f.view = None;
            }
            ui.toggle_value(&mut f.log, "Log");
            if f.pick.is_some() && ui.small_button("Sum").on_hover_text("The whole image's spectrum").clicked() {
                f.pick = None;
            }
        } else if let Some((file, id, v)) = self.spectrum_hand() {
            let set = self.spectrum_signal().is_some_and(|s| window_of(&v, &s.energy).is_some());
            if set && ui.small_button("Sum").on_hover_text("Each spectrum's total").clicked() {
                self.layers.set_box(file, id.0, with_window(&v, None));
                self.layers.pane_changed(false, true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drag_on_the_image_picks_whole_positions() {
        let r = cells(Vec2::new(5.5, 2.2), Vec2::new(1.1, 7.9), 10, 6);
        assert_eq!((r.x, r.y, r.w, r.h), (1, 2, 5, 4));
        let one = cells(Vec2::new(3.2, 3.9), Vec2::new(3.2, 3.9), 10, 6);
        assert_eq!((one.x, one.y, one.w, one.h), (3, 3, 1, 1));
    }

    #[test]
    fn the_window_is_what_the_box_is_set_to_and_auto_at_both_ends_is_none() {
        let axis = EnergyAxis { offset: 100.0, dispersion: 0.5, unit: "eV".into(), channels: 40, calibrated: true };
        let none = vec![Value::Num(f64::NAN), Value::Num(f64::NAN)];
        assert_eq!(window_of(&none, &axis), None);
        let both = with_window(&none, Some((104.0, 107.0)));
        assert_eq!(window_of(&both, &axis), Some((104.0, 107.0)));
        assert_eq!(window_of(&vec![Value::Num(110.0), Value::Num(f64::NAN)], &axis), Some((110.0, axis.end())));
        assert_eq!(window_of(&with_window(&both, None), &axis), None);
    }
}
