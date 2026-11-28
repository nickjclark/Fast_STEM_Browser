//! Drawing what a tool hands its window: charts, tables and small images.

use browse_core::layers::tool_data::{Chart, FftMask, Table, Tile, TileGroup};
use browse_core::layers::{Params, Value, pca_layer};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};

use crate::style::Pal;

/// Line colours, always in this order, so that a series keeps its colour between charts.
const SERIES_DARK: [Color32; 4] = [Color32::from_rgb(0x39, 0x87, 0xe5), Color32::from_rgb(0xd9, 0x59, 0x26), Color32::from_rgb(0x19, 0x9e, 0x70), Color32::from_rgb(0xc9, 0x85, 0x00)];
const SERIES_LIGHT: [Color32; 4] = [Color32::from_rgb(0x2a, 0x78, 0xd6), Color32::from_rgb(0xeb, 0x68, 0x34), Color32::from_rgb(0x1b, 0xaf, 0x7a), Color32::from_rgb(0xed, 0xa1, 0x00)];
const CHART_HEIGHT: f32 = 230.0;
const TILE_GAP: f32 = 6.0;
const TILE_LABEL: f32 = 16.0;

fn series_colour(p: &Pal, i: usize) -> Color32 {
    let set = if p.dark { &SERIES_DARK } else { &SERIES_LIGHT };
    set[i.min(set.len() - 1)]
}

/// A small image as RGBA, in grey.
pub(super) fn tile_rgba(t: &Tile) -> Vec<u8> {
    if let Some(c) = t.rgba.as_ref().filter(|c| c.len() == t.w * t.h * 4) {
        return c.clone();
    }
    let (lo, hi) = match t.range {
        Some([a, b]) => (a, if b > a { b } else { browse_core::layers::engine::flat_top(a) }),
        None => {
            let m = t.data.iter().filter(|v| v.is_finite()).fold(0f32, |a, v| a.max(v.abs())).max(1e-12);
            (-m, m)
        }
    };
    let g = 255.0 / (hi - lo);
    let mut out = Vec::with_capacity(t.data.len() * 4);
    for v in &t.data {
        let c = if v.is_finite() { ((v - lo) * g).clamp(0.0, 255.0) as u8 } else { 0 };
        out.extend_from_slice(&[c, c, c, 255]);
    }
    out
}

/// Side of the picture holding an FFT mask. The mask is smooth, so this is plenty.
pub(super) const MASK_SIDE: usize = 512;
/// How dark the part of the FFT the filter removes is drawn.
const MASK_DARKEST: f64 = 0.72;

/// The mask as RGBA, covering half a cycle per pixel either side of zero frequency: clear where
/// the filter keeps everything, dark where it removes everything.
pub(super) fn mask_rgba(mask: &FftMask) -> Vec<u8> {
    let centre = 0.5;
    let at = |i: usize| (i as f64 + 0.5) / MASK_SIDE as f64 - centre;
    let mut out = Vec::with_capacity(MASK_SIDE * MASK_SIDE * 4);
    for y in 0..MASK_SIDE {
        for x in 0..MASK_SIDE {
            let g = (mask.gain)(at(x).hypot(at(y))).clamp(0.0, 1.0);
            out.extend_from_slice(&[0, 0, 0, ((1.0 - g) * MASK_DARKEST * 255.0) as u8]);
        }
    }
    out
}

/// Round axis positions covering `lo..=hi`, at most about `max` of them, and their spacing.
fn nice_ticks(lo: f64, hi: f64, max: usize) -> (Vec<f64>, f64) {
    let span = hi - lo;
    if !(span > 0.0) || !span.is_finite() {
        return (vec![lo], 1.0);
    }
    let rough = span / max.max(2) as f64;
    let mag = 10f64.powf(rough.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= rough).unwrap_or(10.0 * mag);
    let first = (lo / step).ceil() as i64;
    let last = (hi / step).floor() as i64;
    ((first..=last).map(|k| k as f64 * step).collect(), step)
}

fn tick_text(v: f64, step: f64) -> String {
    if step >= 1e6 || step < 1e-4 {
        return format!("{v:.1e}");
    }
    let places = (-step.log10().floor()).max(0.0) as usize;
    format!("{v:.places$}")
}

/// Keep the lowest and highest point of each screen column, so that a narrow spike survives
/// drawing a long series.
fn thinned(points: &[[f32; 2]], x0: f32, x1: f32, columns: usize) -> Vec<[f32; 2]> {
    if points.len() <= 2 * columns || columns == 0 || x1 <= x0 {
        return points.to_vec();
    }
    let at = |x: f32| (((x - x0) / (x1 - x0) * columns as f32) as usize).min(columns - 1);
    let mut out = Vec::with_capacity(2 * columns + 2);
    let mut i = 0;
    while i < points.len() {
        let c = at(points[i][0]);
        let (mut low, mut high) = (i, i);
        let mut j = i;
        while j < points.len() && at(points[j][0]) == c {
            if points[j][1] < points[low][1] {
                low = j;
            }
            if points[j][1] > points[high][1] {
                high = j;
            }
            j += 1;
        }
        out.push(points[low.min(high)]);
        if low != high {
            out.push(points[low.max(high)]);
        }
        i = j;
    }
    out
}

/// A line chart with a legend for two or more series, and a readout under the pointer.
pub(crate) fn chart(ui: &mut egui::Ui, p: &Pal, c: &Chart) {
    let width = ui.available_width().max(160.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, CHART_HEIGHT), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, p.bgv);
    let small = egui::FontId::proportional(10.5);
    painter.text(rect.min + Vec2::new(8.0, 6.0), egui::Align2::LEFT_TOP, &c.title, egui::FontId::proportional(12.5), p.text);
    painter.text(rect.min + Vec2::new(8.0, 23.0), egui::Align2::LEFT_TOP, &c.y_label, small.clone(), p.text2);
    if c.series.len() > 1 {
        let mut x = rect.right() - 8.0;
        for (i, s) in c.series.iter().enumerate().rev() {
            let g = painter.layout_no_wrap(s.name.clone(), small.clone(), p.text2);
            x -= g.size().x;
            painter.galley(Pos2::new(x, rect.top() + 7.0), g.clone(), p.text2);
            x -= 16.0;
            let y = rect.top() + 7.0 + g.size().y / 2.0;
            painter.line_segment([Pos2::new(x, y), Pos2::new(x + 12.0, y)], Stroke::new(2.0, series_colour(p, i)));
            x -= 12.0;
        }
    }
    let area = Rect::from_min_max(rect.min + Vec2::new(62.0, 42.0), rect.max - Vec2::new(14.0, 38.0));
    let all = || c.series.iter().flat_map(|s| s.points.iter()).filter(|q| q[0].is_finite() && q[1].is_finite());
    let Some(first) = all().next() else {
        painter.text(area.center(), egui::Align2::CENTER_CENTER, "Nothing measured", small, p.text3);
        return;
    };
    let (mut xa, mut xb, mut ya, mut yb) = (first[0], first[0], first[1], first[1]);
    for q in all() {
        xa = xa.min(q[0]);
        xb = xb.max(q[0]);
        ya = ya.min(q[1]);
        yb = yb.max(q[1]);
    }
    if xb <= xa {
        xb = xa + 1.0;
    }
    if yb <= ya {
        let d = ya.abs().max(1.0) * 0.5;
        (ya, yb) = (ya - d, yb + d);
    }
    let pad = (yb - ya) * 0.06;
    (ya, yb) = (ya - pad, yb + pad);
    let to_x = |x: f32| area.left() + (x - xa) / (xb - xa) * area.width();
    let to_y = |y: f32| area.bottom() - (y - ya) / (yb - ya) * area.height();
    let (xt, xs) = nice_ticks(xa as f64, xb as f64, ((area.width() / 90.0) as usize).max(3));
    for v in xt {
        let x = to_x(v as f32);
        painter.line_segment([Pos2::new(x, area.top()), Pos2::new(x, area.bottom())], Stroke::new(1.0, p.line));
        painter.text(Pos2::new(x, area.bottom() + 4.0), egui::Align2::CENTER_TOP, tick_text(v, xs), small.clone(), p.text2);
    }
    let (yt, ys) = nice_ticks(ya as f64, yb as f64, ((area.height() / 34.0) as usize).max(3));
    for v in yt {
        let y = to_y(v as f32);
        painter.line_segment([Pos2::new(area.left(), y), Pos2::new(area.right(), y)], Stroke::new(1.0, p.line));
        painter.text(Pos2::new(area.left() - 5.0, y), egui::Align2::RIGHT_CENTER, tick_text(v, ys), small.clone(), p.text2);
    }
    painter.text(Pos2::new(area.center().x, rect.bottom() - 4.0), egui::Align2::CENTER_BOTTOM, &c.x_label, small, p.text2);
    let plot = ui.painter_at(area.expand(1.0));
    for (i, s) in c.series.iter().enumerate() {
        let line: Vec<Pos2> = thinned(&s.points, xa, xb, area.width() as usize).iter().filter(|q| q[0].is_finite() && q[1].is_finite()).map(|q| Pos2::new(to_x(q[0]), to_y(q[1]))).collect();
        if line.len() > 1 {
            plot.add(egui::Shape::line(line, Stroke::new(1.6, series_colour(p, i))));
        }
    }
    if let Some(m) = resp.hover_pos().filter(|m| area.contains(*m)) {
        let x = xa + (m.x - area.left()) / area.width() * (xb - xa);
        plot.line_segment([Pos2::new(m.x, area.top()), Pos2::new(m.x, area.bottom())], Stroke::new(1.0, p.text3));
        let mut text = format!("{}: {}", c.x_label, tick_text(x as f64, xs / 10.0));
        for (i, s) in c.series.iter().enumerate() {
            let j = s.points.partition_point(|q| q[0] < x).min(s.points.len().saturating_sub(1));
            if let Some(q) = s.points.get(j) {
                plot.circle_filled(Pos2::new(to_x(q[0]), to_y(q[1])), 3.0, series_colour(p, i));
                text += &format!("\n{}: {}", s.name, tick_text(q[1] as f64, ys / 10.0));
            }
        }
        resp.on_hover_text_at_pointer(text);
    }
}

pub(super) fn table(ui: &mut egui::Ui, p: &Pal, t: &Table) {
    egui::Grid::new("tool table").striped(true).spacing([14.0, 3.0]).show(ui, |ui| {
        for c in &t.columns {
            ui.label(RichText::new(c).size(11.0).color(p.text2));
        }
        ui.end_row();
        for row in &t.rows {
            for v in row {
                ui.label(RichText::new(v).size(11.5).color(p.text));
            }
            ui.end_row();
        }
    });
}

/// A group of small images. Returns the number of components to keep if one was clicked.
/// What a click on a tile asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TilePick {
    /// Keep the components up to this one.
    Keep(usize),
    /// Leave this component out, or put it back.
    LeaveOut(usize),
}

impl TilePick {
    /// Change the settings as the pick asks: the number of components kept, or the list of
    /// components left out.
    pub(super) fn apply(self, vals: &mut Params) {
        match self {
            TilePick::Keep(n) => vals[pca_layer::COMPONENTS_PARAM] = Value::Num(n as f64),
            TilePick::LeaveOut(n) => {
                let mut out = pca_layer::left_out(vals);
                match out.iter().position(|x| *x == n) {
                    Some(i) => {
                        out.remove(i);
                    }
                    None => out.push(n),
                }
                out.sort_unstable();
                vals[pca_layer::LEAVE_OUT_PARAM] = Value::Weights(out.into_iter().map(|x| x as f64).collect());
            }
        }
    }
}

pub(super) fn tile_group(ui: &mut egui::Ui, p: &Pal, g: &TileGroup, tex: &[egui::TextureHandle], kept: usize) -> Option<TilePick> {
    tile_group_sized(ui, p, g, tex, kept, 132.0)
}

/// As [`tile_group`], with tiles up to `largest` points across.
pub(super) fn tile_group_sized(ui: &mut egui::Ui, p: &Pal, g: &TileGroup, tex: &[egui::TextureHandle], kept: usize, largest: f32) -> Option<TilePick> {
    ui.label(RichText::new(&g.title).size(12.5).color(p.text));
    ui.add_space(3.0);
    let cols = g.columns.max(1);
    let side = ((ui.available_width() - TILE_GAP * (cols - 1) as f32) / cols as f32).clamp(48.0, largest);
    let mut picked = None;
    for (r, row) in g.tiles.chunks(cols).enumerate() {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = TILE_GAP;
            for (c, t) in row.iter().enumerate() {
                let sense = if t.keep.is_some() { Sense::click() } else { Sense::hover() };
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(side, side + TILE_LABEL), sense);
                let image = Rect::from_min_size(rect.min, Vec2::splat(side));
                let on = t.keep.is_none_or(|n| n <= kept);
                if let Some(x) = tex.get(r * cols + c) {
                    let tint = if on { Color32::WHITE } else { Color32::from_gray(110) };
                    ui.painter().image(x.id(), image, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), tint);
                }
                if t.keep.is_some() {
                    let stroke = if on { Stroke::new(2.0, p.accent) } else { Stroke::new(1.0, p.line2) };
                    ui.painter().rect_stroke(image, 0.0, stroke, egui::StrokeKind::Inside);
                }
                if t.left_out {
                    let s = Stroke::new(2.0, p.warn);
                    ui.painter().line_segment([image.left_top(), image.right_bottom()], s);
                    ui.painter().line_segment([image.right_top(), image.left_bottom()], s);
                }
                ui.painter().text(Pos2::new(image.center().x, image.bottom() + 2.0), egui::Align2::CENTER_TOP, &t.label, egui::FontId::proportional(10.5), if on { p.text2 } else { p.text3 });
                if let Some(n) = t.keep {
                    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                    if resp.clicked() {
                        picked = Some(TilePick::Keep(n));
                    }
                    if resp.secondary_clicked() {
                        picked = Some(TilePick::LeaveOut(n));
                    }
                }
            }
        });
    }
    picked
}

/// Height of the component bar: the variance plot and the strip of components beside it. It
/// fits the settings bar at its starting height, with the filter's name and the heading above.
pub(super) const BAR_HEIGHT: f32 = 128.0;
/// The variance plot's width over its height.
const PLOT_ASPECT: f32 = 1.3;

/// What the component bar asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BarPick {
    /// A tile clicked or right-clicked, or the handle dragged to keep this many.
    Tile(TilePick),
    /// A bar clicked: show this component (from 0) large, with its map.
    Show(usize),
}

/// What the component bar did this frame.
#[derive(Default)]
pub(super) struct BarOut {
    pub pick: Option<BarPick>,
    /// The handle is being dragged.
    pub dragging: bool,
    /// The handle was let go.
    pub released: bool,
}

/// The number of components kept for a pointer at `x` on a plot of `n` bars from `left`, `bw`
/// wide each: the nearest boundary between bars, at least one.
pub(super) fn kept_at(x: f32, left: f32, bw: f32, n: usize) -> usize {
    (((x - left) / bw).round().max(1.0) as usize).min(n.max(1))
}

/// How far the strip of components is scrolled so that the boundary after `kept` tiles sits in
/// its middle, within what the strip can scroll.
pub(super) fn strip_offset(kept: usize, count: usize, tile: f32, width: f32) -> f32 {
    let step = tile + TILE_GAP;
    let total = count as f32 * step - TILE_GAP;
    let boundary = kept as f32 * step - TILE_GAP / 2.0;
    (boundary - width / 2.0).clamp(0.0, (total - width).max(0.0))
}

/// The variance per component as bars on a log scale, 1.3 times as wide as tall, with a handle at
/// the number kept; beside it, the components in one row that scrolls with the handle, so the line
/// between kept and left out stays in view. Drag on the plot to move the handle; click a bar to
/// show that component; click a component to keep up to it, right-click to leave it out.
#[allow(clippy::too_many_arguments)]
pub(super) fn component_bar(ui: &mut egui::Ui, p: &Pal, scree: &[f64], kept: usize, suggested: usize, g: Option<&TileGroup>, tex: &[egui::TextureHandle], rects: &mut Vec<(String, Rect)>) -> BarOut {
    let mut out = BarOut::default();
    let n = scree.len();
    if n == 0 {
        return out;
    }
    ui.horizontal_top(|ui| {
        // The plot, with its handle.
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(BAR_HEIGHT * PLOT_ASPECT, BAR_HEIGHT), Sense::click_and_drag());
        rects.push(("component_plot".into(), rect));
        let area = rect.shrink2(Vec2::new(4.0, 6.0));
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 3.0, p.bgv);
        let logs: Vec<f64> = scree.iter().map(|v| v.max(1e-12).log10()).collect();
        let (lo, hi) = logs.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
        let span = (hi - lo).max(1e-6);
        let bw = area.width() / n as f32;
        // While dragged the handle follows the pointer at once, ahead of the setting.
        let dragged = resp.dragged_by(egui::PointerButton::Primary) || resp.drag_stopped();
        let shown = match resp.interact_pointer_pos() {
            Some(q) if dragged => kept_at(q.x, area.left(), bw, n),
            _ => kept.clamp(1, n),
        };
        for (i, v) in logs.iter().enumerate() {
            let t = (((v - lo) / span) as f32 * 0.92 + 0.08) * area.height();
            let x = area.left() + i as f32 * bw;
            let bar = Rect::from_min_max(Pos2::new(x + 0.5, area.bottom() - t), Pos2::new(x + bw.max(1.5) - 0.5, area.bottom()));
            painter.rect_filled(bar, 0.0, if i < shown { p.accent } else { p.text3 });
        }
        if suggested > 0 && suggested <= n {
            let x = area.left() + suggested as f32 * bw;
            painter.line_segment([Pos2::new(x, area.top()), Pos2::new(x, area.bottom())], Stroke::new(1.0, p.text2));
        }
        let hx = area.left() + shown as f32 * bw;
        painter.line_segment([Pos2::new(hx, rect.top() + 2.0), Pos2::new(hx, rect.bottom() - 2.0)], Stroke::new(2.0, p.text));
        let knob = Rect::from_center_size(Pos2::new(hx, rect.top() + 9.0), Vec2::new(10.0, 14.0));
        painter.rect_filled(knob, 3.0, p.text);
        painter.text(Pos2::new(rect.right() - 4.0, rect.top() + 3.0), egui::Align2::RIGHT_TOP, format!("{shown}"), egui::FontId::proportional(11.0), p.text);
        let resp = resp.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
        if resp.dragged_by(egui::PointerButton::Primary) {
            out.dragging = true;
            if shown != kept {
                out.pick = Some(BarPick::Tile(TilePick::Keep(shown)));
            }
        }
        if resp.drag_stopped() {
            out.released = true;
            out.pick = Some(BarPick::Tile(TilePick::Keep(shown)));
        }
        if resp.clicked() {
            if let Some(q) = resp.interact_pointer_pos() {
                let c = (((q.x - area.left()) / bw).floor().max(0.0) as usize).min(n - 1);
                out.pick = Some(BarPick::Show(c));
            }
        }

        // The strip of components beside it, scrolled to keep the handle's place in the middle.
        let Some(g) = g else { return };
        ui.add_space(10.0);
        let width = ui.available_width().max(120.0);
        let (strip, _) = ui.allocate_exact_size(Vec2::new(width, BAR_HEIGHT), Sense::hover());
        rects.push(("component_strip".into(), strip));
        let side = BAR_HEIGHT - TILE_LABEL - 4.0;
        let target = strip_offset(shown, g.tiles.len(), side, width);
        let offset = ui.ctx().animate_value_with_time(ui.make_persistent_id("component strip"), target, 0.12);
        let painter = ui.painter_at(strip);
        let step = side + TILE_GAP;
        for (i, t) in g.tiles.iter().enumerate() {
            let x = strip.left() + i as f32 * step - offset;
            let image = Rect::from_min_size(Pos2::new(x, strip.top()), Vec2::splat(side));
            if image.right() < strip.left() || image.left() > strip.right() {
                continue;
            }
            let on = t.keep.is_none_or(|k| k <= shown);
            if let Some(x) = tex.get(i) {
                let tint = if on { Color32::WHITE } else { Color32::from_gray(100) };
                painter.image(x.id(), image, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), tint);
            }
            let stroke = if on { Stroke::new(2.0, p.accent) } else { Stroke::new(1.0, p.line2) };
            painter.rect_stroke(image, 0.0, stroke, egui::StrokeKind::Inside);
            if t.left_out {
                let s = Stroke::new(2.0, p.warn);
                painter.line_segment([image.left_top(), image.right_bottom()], s);
                painter.line_segment([image.right_top(), image.left_bottom()], s);
            }
            painter.text(Pos2::new(image.center().x, image.bottom() + 2.0), egui::Align2::CENTER_TOP, &t.label, egui::FontId::proportional(10.5), if on { p.text2 } else { p.text3 });
            if let Some(k) = t.keep {
                let hit = image.intersect(strip);
                let r = ui.interact(hit, ui.make_persistent_id(("component tile", i)), Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand);
                if r.clicked() {
                    out.pick = Some(BarPick::Tile(TilePick::Keep(k)));
                }
                if r.secondary_clicked() {
                    out.pick = Some(BarPick::Tile(TilePick::LeaveOut(k)));
                }
            }
        }
        // The line between kept and left out.
        let bx = strip.left() + shown as f32 * step - TILE_GAP / 2.0 - offset;
        if (strip.left()..=strip.right()).contains(&bx) {
            painter.line_segment([Pos2::new(bx, strip.top()), Pos2::new(bx, strip.bottom())], Stroke::new(2.0, p.text));
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::style::DARK;

    #[test]
    fn the_handle_lands_on_the_nearest_boundary_and_the_strip_centres_it() {
        // 20 bars 10 points wide from x = 100.
        assert_eq!(kept_at(100.0, 100.0, 10.0, 20), 1);
        assert_eq!(kept_at(134.0, 100.0, 10.0, 20), 3);
        assert_eq!(kept_at(136.0, 100.0, 10.0, 20), 4);
        assert_eq!(kept_at(900.0, 100.0, 10.0, 20), 20);
        // 24 tiles of 100 + 6: the boundary after 10 tiles is at 1057, so 1057 - 300 = 757.
        assert_eq!(strip_offset(10, 24, 100.0, 600.0), 757.0);
        // Near the start it can't scroll back past the first tile, nor past the last at the end.
        assert_eq!(strip_offset(1, 24, 100.0, 600.0), 0.0);
        assert_eq!(strip_offset(24, 24, 100.0, 600.0), 24.0 * 106.0 - 6.0 - 600.0);
    }

    #[test]
    fn ticks_are_round_and_inside_the_range() {
        let (t, step) = nice_ticks(-0.37, 1.22, 5);
        assert_eq!(step, 0.5);
        assert_eq!(t, vec![0.0, 0.5, 1.0]);
        let (t, step) = nice_ticks(0.0, 2048.0, 8);
        assert_eq!(step, 500.0);
        assert_eq!(*t.last().unwrap(), 2000.0);
        assert_eq!(nice_ticks(3.0, 3.0, 5).0, vec![3.0]);
        assert_eq!(tick_text(0.5, 0.5), "0.5");
        assert_eq!(tick_text(1500.0, 500.0), "1500");
    }

    #[test]
    fn thinning_a_long_series_keeps_a_one_point_spike() {
        let mut pts: Vec<[f32; 2]> = (0..10_000).map(|i| [i as f32, 0.0]).collect();
        pts[4321][1] = 9.0;
        pts[7000][1] = -5.0;
        let t = thinned(&pts, 0.0, 9999.0, 200);
        assert!(t.len() <= 402);
        assert!(t.iter().any(|q| q[1] == 9.0) && t.iter().any(|q| q[1] == -5.0));
        assert!(t.windows(2).all(|q| q[0][0] <= q[1][0]));
    }

    #[test]
    fn signed_tiles_are_grey_at_zero_and_ranged_tiles_use_their_levels() {
        let t = Tile { label: String::new(), w: 3, h: 1, data: vec![-2.0, 0.0, 2.0], range: None, keep: None, left_out: false, rgba: None };
        let c = tile_rgba(&t);
        assert_eq!((c[0], c[4], c[8]), (0, 127, 255));
        let t = Tile { range: Some([0.0, 4.0]), ..t };
        let c = tile_rgba(&t);
        assert_eq!((c[0], c[4], c[8]), (0, 0, 127));
    }

    #[test]
    fn the_mask_is_clear_where_the_filter_keeps_and_dark_where_it_removes() {
        // Keeps frequencies below 0.25 cycles per pixel.
        let mask = FftMask { gain: std::sync::Arc::new(|f| if f < 0.25 { 1.0 } else { 0.0 }), rings: vec![0.25] };
        let m = mask_rgba(&mask);
        assert_eq!(m.len(), MASK_SIDE * MASK_SIDE * 4);
        let alpha = |x: usize, y: usize| m[(y * MASK_SIDE + x) * 4 + 3];
        let c = MASK_SIDE / 2;
        assert_eq!(alpha(c, c), 0);
        assert_eq!(alpha(c + MASK_SIDE / 4 - 3, c), 0, "just inside the cut-off");
        assert!(alpha(c + MASK_SIDE / 4 + 3, c) > 150, "just outside the cut-off");
        assert!(alpha(0, 0) > 150);
    }

    #[test]
    fn clicking_a_component_image_gives_its_number() {
        let g = TileGroup {
            title: "Components".into(),
            columns: 3,
            tiles: (1..=6).map(|n| Tile { label: n.to_string(), w: 2, h: 2, data: vec![0.0; 4], range: None, keep: Some(n), left_out: false, rgba: None }).collect(),
        };
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(600.0, 500.0));
        let mut spots: Vec<Pos2> = Vec::new();
        let frame = |events: Vec<egui::Event>, spots: &mut Vec<Pos2>| {
            let mut picked = None;
            let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            // The tiles' textures come back as updates for a renderer; with none here, they are
            // cleared (egui 0.37 panics on dropping updates not applied).
            let mut out = ctx.run_ui(input, |ui| {
                let before = ui.next_widget_position();
                picked = tile_group(ui, &DARK, &g, &[], 2);
                if spots.is_empty() {
                    let left = before.x;
                    let top = ui.min_rect().bottom() - 2.0 * (132.0 + TILE_LABEL) - TILE_GAP;
                    for r in 0..2 {
                        for c in 0..3 {
                            spots.push(Pos2::new(left + 60.0 + c as f32 * (132.0 + TILE_GAP), top + 60.0 + r as f32 * (132.0 + TILE_LABEL + ui.spacing().item_spacing.y)));
                        }
                    }
                }
            });
            out.textures_delta.clear();
            picked
        };
        frame(vec![], &mut spots);
        for n in [5usize, 1] {
            let q = spots[n - 1];
            let button = |pressed| egui::Event::PointerButton { pos: q, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
            frame(vec![egui::Event::PointerMoved(q)], &mut spots);
            frame(vec![button(true)], &mut spots);
            assert_eq!(frame(vec![button(false)], &mut spots), Some(TilePick::Keep(n)));
            frame(vec![], &mut spots);
        }
        // A right-click leaves one out.
        let q = spots[2];
        let right = |pressed| egui::Event::PointerButton { pos: q, button: egui::PointerButton::Secondary, pressed, modifiers: Default::default() };
        frame(vec![egui::Event::PointerMoved(q)], &mut spots);
        frame(vec![right(true)], &mut spots);
        assert_eq!(frame(vec![right(false)], &mut spots), Some(TilePick::LeaveOut(3)));
    }

    #[test]
    fn leaving_out_toggles_and_keeping_sets_the_count() {
        let info = browse_core::layers::ImageInfo { w: 64, h: 64, ..Default::default() };
        let f = pca_layer::PatchPca::default();
        let mut v: Params = browse_core::layers::Filter::params(&f, &info).into_iter().map(|d| d.default).collect();
        TilePick::LeaveOut(4).apply(&mut v);
        TilePick::LeaveOut(2).apply(&mut v);
        assert_eq!(pca_layer::left_out(&v), vec![2, 4]);
        TilePick::LeaveOut(4).apply(&mut v);
        assert_eq!(pca_layer::left_out(&v), vec![2]);
        TilePick::Keep(7).apply(&mut v);
        assert_eq!(v[pca_layer::COMPONENTS_PARAM], Value::Num(7.0));
    }
}
