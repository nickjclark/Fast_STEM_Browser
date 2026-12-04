//! Drawing what a tool hands its window: charts, tables and small images.

use fsb_engine::filters::tool_data::{Chart, FftMask, Table, Tile, TileGroup};
use fsb_engine::filters::{Params, Value, pca_layer};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};

use crate::axis::{Spacing, tick_text, ticks};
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
pub(crate) fn tile_rgba(t: &Tile) -> Vec<u8> {
    if let Some(c) = t.rgba.as_ref().filter(|c| c.len() == t.w * t.h * 4) {
        return c.clone();
    }
    let (lo, hi) = match t.range {
        Some([a, b]) => (a, if b > a { b } else { fsb_engine::contrast::flat_top(a) }),
        None => {
            let m = t.data.iter().filter(|v| v.is_finite()).fold(0f32, |a, v| a.max(v.abs())).max(1e-12);
            (-m, m)
        }
    };
    let look = fsb_engine::Look::plain(fsb_engine::Colormap::GREY, lo, hi);
    let mut out = Vec::with_capacity(t.data.len() * 4);
    for v in &t.data {
        // Where there is no value, black.
        let c = if v.is_finite() { look.rgb(*v)[0] } else { 0 };
        out.extend_from_slice(&[c, c, c, 255]);
    }
    out
}

/// Side of the picture holding an FFT mask. The mask is smooth, so this is plenty.
pub(crate) const MASK_SIDE: usize = 512;
/// How dark the part of the FFT the filter removes is drawn.
const MASK_DARKEST: f64 = 0.72;

/// The mask as RGBA, covering half a cycle per pixel either side of zero frequency: clear where
/// the filter keeps everything, dark where it removes everything.
pub(crate) fn mask_rgba(mask: &FftMask) -> Vec<u8> {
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
    let (xt, xs) = ticks(xa as f64, xb as f64, ((area.width() / 90.0) as usize).max(3), Spacing::AtMost);
    for v in xt {
        let x = to_x(v as f32);
        painter.line_segment([Pos2::new(x, area.top()), Pos2::new(x, area.bottom())], Stroke::new(1.0, p.line));
        painter.text(Pos2::new(x, area.bottom() + 4.0), egui::Align2::CENTER_TOP, tick_text(v, xs), small.clone(), p.text2);
    }
    let (yt, ys) = ticks(ya as f64, yb as f64, ((area.height() / 34.0) as usize).max(3), Spacing::AtMost);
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

pub(crate) fn table(ui: &mut egui::Ui, p: &Pal, t: &Table) {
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
pub(crate) enum TilePick {
    /// Keep the components up to this one.
    Keep(usize),
    /// Leave this component out, or put it back.
    LeaveOut(usize),
}

impl TilePick {
    /// Change the settings as the pick asks: the number of components kept, or the list of
    /// components left out.
    pub(crate) fn apply(self, vals: &mut Params) {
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

pub(crate) fn tile_group(ui: &mut egui::Ui, p: &Pal, g: &TileGroup, tex: &[egui::TextureHandle], kept: usize) -> Option<TilePick> {
    tile_group_sized(ui, p, g, tex, kept, 132.0)
}

/// As [`tile_group`], with tiles up to `largest` points across.
pub(crate) fn tile_group_sized(ui: &mut egui::Ui, p: &Pal, g: &TileGroup, tex: &[egui::TextureHandle], kept: usize, largest: f32) -> Option<TilePick> {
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
pub(crate) const BAR_HEIGHT: f32 = 128.0;
/// The variance plot's width over its height.
const PLOT_ASPECT: f32 = 1.3;

/// What the component bar asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BarPick {
    /// A tile clicked or right-clicked, or the handle dragged to keep this many.
    Tile(TilePick),
    /// A bar clicked: show this component (from 0) large, with its map.
    Show(usize),
}

/// What the component bar did this frame.
#[derive(Default)]
pub(crate) struct BarOut {
    pub pick: Option<BarPick>,
    /// The handle is being dragged.
    pub dragging: bool,
    /// The handle was let go.
    pub released: bool,
}

/// The number of components kept for a pointer at `x` on a plot of `n` bars from `left`, `bw`
/// wide each: the nearest boundary between bars, at least one.
pub(crate) fn kept_at(x: f32, left: f32, bw: f32, n: usize) -> usize {
    (((x - left) / bw).round().max(1.0) as usize).min(n.max(1))
}

/// How far the strip of components is scrolled so that the boundary after `kept` tiles sits in
/// its middle, within what the strip can scroll.
pub(crate) fn strip_offset(kept: usize, count: usize, tile: f32, width: f32) -> f32 {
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
pub(crate) fn component_bar(ui: &mut egui::Ui, p: &Pal, scree: &[f64], kept: usize, suggested: usize, g: Option<&TileGroup>, tex: &[egui::TextureHandle], rects: &mut Vec<(String, Rect)>) -> BarOut {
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

