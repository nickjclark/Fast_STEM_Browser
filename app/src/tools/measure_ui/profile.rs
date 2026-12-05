//! The line-profile plot in the panel, with its spans.

use super::*;

/// The span under screen x `x` on the plot, and which part: an end first, then the inside.
pub(super) fn span_at(spans: &[[f64; 2]], x: f32, sx: &dyn Fn(f64) -> f32) -> Option<(usize, SpanPart)> {
    let mut best: Option<(f32, usize, usize)> = None;
    for (i, sp) in spans.iter().enumerate() {
        for e in 0..2 {
            let d = (sx(sp[e]) - x).abs();
            if d <= SPAN_END_GRAB && best.is_none_or(|b| d < b.0) {
                best = Some((d, i, e));
            }
        }
    }
    if let Some((_, i, e)) = best {
        return Some((i, SpanPart::End(e)));
    }
    spans.iter().position(|sp| (sx(sp[0].min(sp[1]))..=sx(sp[0].max(sp[1]))).contains(&x)).map(|i| (i, SpanPart::Middle(0.0)))
}

/// A span moved by the part held to `t` along the line, kept between 0 and 1.
pub(super) fn move_span(sp: &mut [f64; 2], part: SpanPart, t: f64) {
    match part {
        SpanPart::End(e) => sp[e.min(1)] = t.clamp(0.0, 1.0),
        SpanPart::Middle(off) => {
            let (lo, w) = (sp[0].min(sp[1]), (sp[1] - sp[0]).abs());
            let shift = (t - off).clamp(0.0, 1.0 - w) - lo;
            sp[0] += shift;
            sp[1] += shift;
        }
    }
}

/// A span's letter, on the plot and on the line in the image.
pub(super) fn span_letter(k: usize) -> char {
    (b'a' + (k % 26) as u8) as char
}

/// The value at distance `x` along a profile: the nearest sample at or after it.
pub(super) fn value_at(prof: &measure::Profile, x: f64) -> f64 {
    let i = prof.position.partition_point(|v| *v < x).min(prof.position.len().saturating_sub(1));
    prof.value.get(i).copied().unwrap_or(f64::NAN)
}

/// What a span from `a` to `b` along a profile reads: its length and the change in value.
pub(super) fn span_text(prof: &measure::Profile, a: f64, b: f64, len: &dyn Fn(f64) -> String) -> String {
    let (a, b) = (a.min(b), a.max(b));
    let dv = value_at(prof, b) - value_at(prof, a);
    if dv.is_finite() { format!("{}  ·  Δ {}", len(b - a), number(dv)) } else { len(b - a) }
}

/// A profile as a line plot with axes, filling the space left, in `colour`; `after` (the right
/// half of a split) goes over it in the text colour. Returns where along it the pointer is, 0 to 1.
pub(super) fn profile_plot(ui: &mut egui::Ui, p: &crate::style::Pal, prof: &measure::Profile, after: Option<&measure::Profile>, colour: Color32, spans: &mut Vec<[f64; 2]>) -> Option<f64> {
    let size = egui::vec2(ui.available_width(), ui.available_height().max(0.0));
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    if rect.height() < 40.0 {
        return None;
    }
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, p.bgv);
    let small = egui::FontId::proportional(10.5);
    let good: Vec<(f64, f64)> = prof.position.iter().zip(&prof.value).filter(|(_, v)| v.is_finite()).map(|(x, v)| (*x, *v)).collect();
    if good.len() < 2 || prof.length <= 0.0 {
        return None;
    }
    let second: Vec<(f64, f64)> = after.map_or_else(Vec::new, |a| a.position.iter().zip(&a.value).filter(|(_, v)| v.is_finite()).map(|(x, v)| (*x, *v)).collect());
    let (lo, hi) = good.iter().chain(&second).fold((f64::INFINITY, f64::NEG_INFINITY), |a, b| (a.0.min(b.1), a.1.max(b.1)));
    let (lo, hi) = if hi > lo { (lo, hi) } else { (lo - 0.5, lo + 0.5) };
    let (yt, ys) = ticks(lo, hi, ((rect.height() / 28.0) as usize).clamp(2, 6), Spacing::Nearest);
    let ylab: Vec<String> = yt.iter().map(|v| tick_text(*v, ys)).collect();
    let left = ylab.iter().map(|t| painter.layout_no_wrap(t.clone(), small.clone(), p.text3).size().x).fold(0.0f32, f32::max) + 10.0;
    let area = Rect::from_min_max(rect.min + Vec2::new(left, 8.0), rect.max - Vec2::new(10.0, 18.0));
    let at = |x: f64, v: f64| Pos2::new(area.left() + (x / prof.length) as f32 * area.width(), area.bottom() - ((v - lo) / (hi - lo)) as f32 * area.height());
    let axis = Stroke::new(1.0, p.text3);
    painter.line_segment([area.left_bottom(), area.right_bottom()], axis);
    painter.line_segment([area.left_bottom(), area.left_top()], axis);
    for (v, t) in yt.iter().zip(&ylab) {
        let y = at(0.0, *v).y;
        painter.line_segment([Pos2::new(area.left() - 3.0, y), Pos2::new(area.left(), y)], axis);
        painter.text(Pos2::new(area.left() - 5.0, y), egui::Align2::RIGHT_CENTER, t, small.clone(), p.text3);
    }
    let (xt, xs) = ticks(0.0, prof.length, ((area.width() / 70.0) as usize).clamp(2, 10), Spacing::Nearest);
    for v in &xt {
        let x = at(*v, lo).x;
        painter.line_segment([Pos2::new(x, area.bottom()), Pos2::new(x, area.bottom() + 3.0)], axis);
        painter.text(Pos2::new(x, area.bottom() + 4.0), egui::Align2::CENTER_TOP, tick_text(*v, xs), small.clone(), p.text3);
    }
    painter.text(rect.right_bottom() + Vec2::new(-2.0, -1.0), egui::Align2::RIGHT_BOTTOM, &prof.unit, small.clone(), p.text3);
    let line: Vec<Pos2> = good.iter().map(|(x, v)| at(*x, *v)).collect();
    painter.add(egui::Shape::line(line, Stroke::new(1.4, colour)));
    if second.len() >= 2 {
        let line2: Vec<Pos2> = second.iter().map(|(x, v)| at(*x, *v)).collect();
        painter.add(egui::Shape::line(line2, Stroke::new(1.4, p.text)));
        painter.text(area.right_top() + Vec2::new(-2.0, 0.0), egui::Align2::RIGHT_TOP, "After", small.clone(), p.text);
        painter.text(area.right_top() + Vec2::new(-40.0, 0.0), egui::Align2::RIGHT_TOP, "Before", small.clone(), colour);
    }
    let unit_len = |v: f64| if prof.unit == "nm" { length_text(v, &Scale::square(1.0, "nm")) } else { format!("{v:.1} {}", prof.unit) };
    // Spans: drag across the plot for a new one; drag an end or the middle of one to move it;
    // right-click one to delete it.
    let along = |sx: f32| ((sx - area.left()) / area.width()).clamp(0.0, 1.0) as f64;
    let sx = |t: f64| area.left() + t as f32 * area.width();
    let gid = resp.id.with("span grab");
    let mut grab: Option<(usize, SpanPart)> = ui.data(|d| d.get_temp(gid));
    if resp.drag_started() {
        grab = resp.interact_pointer_pos().map(|q| match span_at(spans, q.x, &sx) {
            Some((i, SpanPart::Middle(_))) => (i, SpanPart::Middle(along(q.x) - spans[i][0].min(spans[i][1]))),
            Some(g) => g,
            None => {
                spans.push([along(q.x); 2]);
                (spans.len() - 1, SpanPart::End(1))
            }
        });
    } else if resp.dragged() {
        if let (Some(q), Some((i, part))) = (resp.interact_pointer_pos(), grab) {
            if let Some(sp) = spans.get_mut(i) {
                move_span(sp, part, along(q.x));
            }
        }
    }
    if resp.drag_stopped() {
        grab = None;
        spans.retain(|sp| (sp[1] - sp[0]).abs() > 1e-4);
    }
    if resp.secondary_clicked() {
        if let Some((i, _)) = resp.interact_pointer_pos().and_then(|q| span_at(spans, q.x, &sx)) {
            spans.remove(i);
        }
    }
    ui.data_mut(|d| match grab {
        Some(g) => {
            d.insert_temp(gid, g);
        }
        None => d.remove::<(usize, SpanPart)>(gid),
    });
    if let Some(q) = resp.hover_pos() {
        match span_at(spans, q.x, &sx) {
            Some((_, SpanPart::End(_))) => ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal),
            Some(_) => ui.ctx().set_cursor_icon(egui::CursorIcon::Grab),
            None => {}
        }
    }
    for (k, sp) in spans.iter().enumerate() {
        let (xa, xb) = (sx(sp[0]), sx(sp[1]));
        let band = Rect::from_x_y_ranges(xa.min(xb)..=xa.max(xb), area.y_range());
        painter.rect_filled(band, 0.0, colour.gamma_multiply(0.15));
        for x in [xa, xb] {
            painter.line_segment([Pos2::new(x, area.top()), Pos2::new(x, area.bottom())], Stroke::new(1.0, colour));
        }
        let text = format!("{}  {}", span_letter(k), span_text(prof, sp[0] * prof.length, sp[1] * prof.length, &unit_len));
        let y = area.bottom() - 2.0 - 13.0 * (k % 3) as f32;
        painter.text(Pos2::new(band.center().x, y), egui::Align2::CENTER_BOTTOM, text, small.clone(), p.text);
    }
    let q = resp.hover_pos().filter(|q| area.x_range().contains(q.x))?;
    let t = ((q.x - area.left()) / area.width()).clamp(0.0, 1.0) as f64;
    let x = t * prof.length;
    let i = prof.position.partition_point(|v| *v < x).min(prof.position.len() - 1);
    let v = prof.value[i];
    painter.line_segment([Pos2::new(q.x, area.top()), Pos2::new(q.x, area.bottom())], Stroke::new(1.0, p.text3));
    let text = format!("{}  ·  {}", unit_len(prof.position[i]), if v.is_finite() { number(v) } else { "off the image".into() });
    painter.text(Pos2::new(q.x + 6.0, area.top()), egui::Align2::LEFT_TOP, text, small, p.text);
    Some(t)
}
