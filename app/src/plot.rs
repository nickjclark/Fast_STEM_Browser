//! A plot of curves along one axis: a summed spectrum, the spectra of PCA's components, a
//! pattern's radial or angular profile. The spectrum pane and the picture area's plot both draw
//! with it; it handles the wheel (zoom the axis about the pointer) and a double-click (all of it).

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke};
use fsb_engine::Colormap;
use fsb_engine::graph::Curves;

use crate::App;
use crate::axis::{self, Spacing};
use crate::colours::contrast_colours;
use crate::style::Pal;

/// What the user has done to a plot: the part of the axis shown (`None`: all of it), and counts on
/// a log scale.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub(crate) struct PlotView {
    pub view: Option<(f64, f64)>,
    pub log: bool,
}

/// Where a plot was drawn: for what the caller draws over it or reads from the pointer.
pub(crate) struct PlotMap {
    /// The rectangle inside the axes.
    pub plot: Rect,
    /// The part of the axis shown.
    pub x0: f64,
    pub x1: f64,
    pub resp: egui::Response,
}

impl PlotMap {
    /// The screen x of an axis value.
    pub fn sx(&self, v: f64) -> f32 {
        self.plot.left() + ((v - self.x0) / (self.x1 - self.x0).max(1e-12)) as f32 * self.plot.width()
    }
    /// The axis value at a screen x.
    pub fn ex(&self, px: f32) -> f64 {
        self.x0 + ((px - self.plot.left()) / self.plot.width()) as f64 * (self.x1 - self.x0)
    }
}

/// Counts for an axis label: short, with k and M.
pub(crate) fn count_label(v: f64) -> String {
    let a = v.abs();
    if a >= 1e6 {
        format!("{:.1}M", v / 1e6)
    } else if a >= 1e4 {
        format!("{:.0}k", v / 1e3)
    } else if a >= 10.0 || v == 0.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.2}")
    }
}

/// The axis's name from its unit.
fn axis_name(unit: &str) -> String {
    match unit {
        "" => "Channel".to_string(),
        "eV" | "keV" => format!("Energy ({unit})"),
        "px" => "Radius (px)".to_string(),
        "mrad" => "Angle (mrad)".to_string(),
        "degrees" => "Angle (degrees)".to_string(),
        u => u.to_string(),
    }
}

/// The values' name: the unit with a capital, or Intensity.
fn value_name(unit: &str, log: bool) -> String {
    let mut name = if unit.is_empty() { "Intensity".to_string() } else { unit[..1].to_uppercase() + &unit[1..] };
    if log {
        name += " (log)";
    }
    name
}

/// How many values the longest curve has.
fn longest(c: &Curves) -> usize {
    c.each.iter().map(|(_, v)| v.len()).max().unwrap_or(0)
}

/// The axis value of the first and last point.
pub(crate) fn extent(c: &Curves) -> (f64, f64) {
    (c.start, c.start + c.step * longest(c).saturating_sub(1) as f64)
}

/// Draws `curves` in `rect` and answers the wheel and a double-click, which change `state`. What
/// `under` draws goes over the grid and under the curves. None when the rectangle is too small.
pub(crate) fn draw(ui: &mut egui::Ui, p: &Pal, rect: Rect, curves: &Curves, state: &mut PlotView, under: &mut dyn FnMut(&egui::Painter, &PlotMap)) -> Option<PlotMap> {
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, p.bgv);
    let font = egui::FontId::proportional(11.0);
    let plot = Rect::from_min_max(Pos2::new(rect.left() + 58.0, rect.top() + 34.0), Pos2::new(rect.right() - 14.0, rect.bottom() - 34.0));
    if plot.width() < 40.0 || plot.height() < 40.0 {
        return None;
    }
    let (lo_all, hi_all) = extent(curves);
    let (x0, x1) = state.view.unwrap_or((lo_all, hi_all));
    let x_at = |k: usize| curves.start + curves.step * k as f64;
    let log = state.log;
    let tr = |v: f64| if log { v.max(1e-3).log10() } else { v };
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for (_, c) in &curves.each {
        for (k, &v) in c.iter().enumerate() {
            let x = x_at(k);
            if x >= x0 && x <= x1 && v.is_finite() && (!log || v > 0.0) {
                y0 = y0.min(tr(v));
                y1 = y1.max(tr(v));
            }
        }
    }
    if !(y1 > y0) {
        (y0, y1) = if y1.is_finite() { (y1 - 1.0, y1 + 1.0) } else { (0.0, 1.0) };
    }
    let pad = (y1 - y0) * 0.05;
    let (y0, y1) = (if log || y0 < 0.0 { y0 - pad } else { 0.0f64.min(y0) }, y1 + pad);
    let sy = |v: f64| plot.bottom() - ((v - y0) / (y1 - y0)) as f32 * plot.height();
    let (xt, step) = axis::ticks(x0, x1, ((plot.width() / 80.0) as usize).max(2), Spacing::AtMost);
    let resp = ui.interact(plot, ui.scope_id().with("plot"), Sense::click_and_drag());
    let map = PlotMap { plot, x0, x1, resp };
    under(&painter, &map);
    // Axes and their numbers.
    let grid = Stroke::new(1.0, p.line.gamma_multiply(0.5));
    for t in &xt {
        let x = map.sx(*t);
        painter.line_segment([Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())], grid);
        painter.text(Pos2::new(x, plot.bottom() + 3.0), egui::Align2::CENTER_TOP, axis::tick_text(*t, step), font.clone(), p.text2);
    }
    painter.text(Pos2::new(plot.right(), rect.bottom() - 3.0), egui::Align2::RIGHT_BOTTOM, axis_name(&curves.unit), font.clone(), p.text3);
    for t in axis::ticks(y0, y1, ((plot.height() / 50.0) as usize).max(2), Spacing::AtMost).0 {
        let y = sy(t);
        painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], grid);
        let v = if log { 10f64.powf(t) } else { t };
        painter.text(Pos2::new(plot.left() - 4.0, y), egui::Align2::RIGHT_CENTER, count_label(v), font.clone(), p.text2);
    }
    painter.text(Pos2::new(rect.left() + 4.0, plot.top() - 4.0), egui::Align2::LEFT_BOTTOM, value_name(&curves.value_unit, log), font.clone(), p.text3);
    painter.rect_stroke(plot, 0.0, Stroke::new(1.0, p.line), egui::StrokeKind::Middle);
    // The curves, in the measurement colours when there are several, each named.
    let colours: Vec<Color32> = if curves.each.len() == 1 { vec![p.text] } else { contrast_colours(Colormap::GREY, curves.each.len()) };
    let clipped = painter.with_clip_rect(plot);
    let mut label_x = plot.left() + 6.0;
    for ((name, c), colour) in curves.each.iter().zip(&colours) {
        let n = c.len();
        let first = if curves.step > 0.0 { ((x0 - curves.start) / curves.step).floor().max(0.0) as usize } else { 0 };
        let last = if curves.step > 0.0 { (((x1 - curves.start) / curves.step).ceil().max(0.0) as usize + 1).min(n) } else { n };
        // A gap in the numbers breaks the line.
        let mut run: Vec<Pos2> = Vec::new();
        for k in first.min(n)..last {
            let v = c[k];
            if !v.is_finite() || (log && v <= 0.0) {
                if run.len() > 1 {
                    clipped.add(egui::Shape::line(std::mem::take(&mut run), Stroke::new(1.3, *colour)));
                }
                run.clear();
                continue;
            }
            run.push(Pos2::new(map.sx(x_at(k)), sy(tr(v)).clamp(plot.top(), plot.bottom())));
        }
        if run.len() > 1 {
            clipped.add(egui::Shape::line(run, Stroke::new(1.3, *colour)));
        }
        let at = painter.text(Pos2::new(label_x, rect.top() + 8.0), egui::Align2::LEFT_TOP, name, egui::FontId::proportional(12.0), *colour);
        label_x = at.right() + 12.0;
    }
    // The pointer's place on the axis, and the wheel.
    if let Some(q) = map.resp.hover_pos() {
        let v = map.ex(q.x);
        painter.text(Pos2::new(plot.right() - 4.0, plot.bottom() - 4.0), egui::Align2::RIGHT_BOTTOM, format!("{} {}", axis::tick_text(v, step / 10.0), curves.unit), font, p.text3);
        let scroll = ui.input(|i| i.smooth_scroll_delta.y + i.zoom_delta().log2() * 200.0);
        if scroll.abs() > 0.1 {
            let k = (-(scroll as f64) / 300.0).exp();
            let (na, nb) = (v - (v - x0) * k, v + (x1 - v) * k);
            let min_span = curves.step.abs() * 8.0;
            state.view = if nb - na >= hi_all - lo_all { None } else if nb - na < min_span { Some((v - min_span / 2.0, v + min_span / 2.0)) } else { Some((na.max(lo_all), nb.min(hi_all))) };
        }
    }
    if map.resp.double_clicked() {
        state.view = None;
    }
    Some(map)
}

/// The curves as a table: a column for the axis, then one for each curve.
pub(crate) fn curves_csv(c: &Curves) -> String {
    let n = longest(c);
    let mut header = vec![axis_name(&c.unit)];
    header.extend(c.each.iter().map(|(name, _)| name.clone()));
    let rows: Vec<Vec<String>> = (0..n)
        .map(|k| {
            let mut row = vec![(c.start + c.step * k as f64).to_string()];
            row.extend(c.each.iter().map(|(_, v)| v.get(k).filter(|x| x.is_finite()).map_or(String::new(), |x| x.to_string())));
            row
        })
        .collect();
    crate::out::csv_out::csv(&header.iter().map(String::as_str).collect::<Vec<_>>(), &rows)
}

impl App {
    /// The picture area when the output shown is curves (a spectrum, a profile): the plot with
    /// the spectrum pane's wheel zoom, Fit and Log, and Save CSV in its right-click menu.
    pub(crate) fn plot_view(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let Some(curves) = self.layers.plot_now().cloned() else {
            ui.painter_at(rect).rect_filled(rect, 0.0, p.bgv);
            return;
        };
        let mut state = self.plot;
        let map = draw(ui, &p, rect, &curves, &mut state, &mut |_, _| {});
        self.plot = state;
        let Some(map) = map else { return };
        let area = Rect::from_min_size(Pos2::new(rect.right() - 6.0 - 130.0, rect.top() + 6.0), egui::vec2(130.0, 22.0));
        ui.scope_builder(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
            if ui.small_button("Fit").on_hover_text("Show everything").clicked() {
                self.plot.view = None;
            }
            ui.toggle_value(&mut self.plot.log, "Log");
        });
        let mut save = false;
        egui::Popup::context_menu(&map.resp).show(|ui| {
            if ui.button("Save CSV…").clicked() {
                save = true;
                ui.close();
            }
        });
        if save {
            self.save_csv("curves", curves_csv(&curves));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_are_short() {
        assert_eq!(count_label(25_000.0), "25k");
    }

    #[test]
    fn the_axes_are_named_from_their_units() {
        assert_eq!(axis_name("eV"), "Energy (eV)");
        assert_eq!(axis_name("degrees"), "Angle (degrees)");
        assert_eq!(axis_name(""), "Channel");
        assert_eq!(value_name("counts", true), "Counts (log)");
        assert_eq!(value_name("", false), "Intensity");
    }

    #[test]
    fn the_table_has_a_column_for_each_curve_and_blanks_for_gaps() {
        let c = Curves { start: 1.0, step: 0.5, unit: "px".into(), value_unit: String::new(), each: vec![("a".into(), vec![1.0, f64::NAN]), ("b".into(), vec![3.0, 4.0])] };
        assert_eq!(curves_csv(&c), "\u{feff}Radius (px),a,b\n1,1,3\n1.5,,4\n");
    }

    #[test]
    fn the_axis_runs_from_the_first_point_to_the_last_of_the_longest_curve() {
        let c = Curves { start: 100.0, step: 0.5, unit: "eV".into(), value_unit: String::new(), each: vec![("a".into(), vec![0.0; 5]), ("b".into(), vec![0.0; 9])] };
        assert_eq!(extent(&c), (100.0, 104.0));
    }

    #[test]
    fn a_plot_is_drawn_with_one_curve_and_with_several() {
        let ctx = egui::Context::default();
        let p = crate::style::DARK;
        let curves = |n: usize| Curves { start: 0.0, step: 1.0, unit: "px".into(), value_unit: String::new(), each: (0..n).map(|k| (format!("c{k}"), (0..50).map(|i| (i * (k + 1)) as f64).collect())).collect() };
        let mut drawn = Vec::new();
        let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(600.0, 400.0))), ..Default::default() }, |ui| {
            for n in [1, 2, 0] {
                let mut state = PlotView::default();
                drawn.push(draw(ui, &p, ui.max_rect(), &curves(n), &mut state, &mut |_, _| {}).is_some());
            }
            // Too small for axes.
            drawn.push(draw(ui, &p, Rect::from_min_size(Pos2::ZERO, egui::vec2(50.0, 50.0)), &curves(1), &mut PlotView::default(), &mut |_, _| {}).is_some());
        });
        out.textures_delta.clear();
        assert_eq!(drawn, vec![true, true, true, false]);
    }
}
