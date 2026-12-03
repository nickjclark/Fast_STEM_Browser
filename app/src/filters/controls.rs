//! A setting's controls: one function for each kind of setting. Each is given the setting, its
//! value, the colours and, where it shows lengths or channel names, the image's facts; anything
//! else it needs is passed in. None of them knows the window or the list of layers.


use fsb_engine::graph::OutRef;
use fsb_engine::layers::filters::{show_len, show_period};
use fsb_engine::layers::{ImageInfo, Kind, ParamDef, Params, Plot, Unit, Value};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke};

use crate::style::Pal;

use super::{BAR_CELL, Touched};
use super::asking::Profile;

/// In the bar each setting has a cell of its own, side by side.
pub(super) fn in_cell<R>(ui: &mut egui::Ui, bar: bool, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    if bar {
        ui.allocate_ui_with_layout(egui::vec2(BAR_CELL, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.set_width(BAR_CELL);
            add(ui)
        })
        .inner
    } else {
        add(ui)
    }
}

/// A number as its setting shows it: a length or a period in the image's unit, pixels, or plain.
fn value_text(v: f64, unit: Unit, int: bool, info: &ImageInfo) -> String {
    match unit {
        Unit::Length => show_len(v, info),
        Unit::Period => show_period(v, info),
        Unit::Px if int => format!("{v:.0} px"),
        Unit::Px => format!("{v:.1} px"),
        Unit::None if int => format!("{v:.0}"),
        Unit::None => format!("{v:.2}"),
    }
}

/// What a Number and an Auto share: the label, with `right` at the other end of its row (the
/// value; Auto's button too), and the slider under it. `drawn` is called with the slider as soon
/// as it is drawn, before anything that follows it. Returns the slider's response.
fn slider_row(ui: &mut egui::Ui, p: &Pal, label: &str, v: &mut f64, (min, max, log, int): (f64, f64, bool, bool), right: impl FnOnce(&mut egui::Ui), drawn: &mut dyn FnMut(&egui::Ui, &egui::Response)) -> egui::Response {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.0).color(p.text2));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right);
    });
    ui.spacing_mut().slider_width = ui.available_width() - 2.0;
    let r = num_slider(ui, v, min, max, log, int);
    drawn(ui, &r);
    r
}

/// How far above 0 a log slider that starts at 0 first goes, as a fraction of its largest value
/// (a Mix's weight: 0, then 0.001 up to 100).
pub(crate) const LOG_FROM_ZERO: f64 = 1e-5;

/// A number's slider with no value beside it. On a log scale that starts at 0 the left end is
/// exactly 0 and the next step is the largest value times [`LOG_FROM_ZERO`].
pub(super) fn num_slider(ui: &mut egui::Ui, v: &mut f64, min: f64, max: f64, log: bool, int: bool) -> egui::Response {
    let mut s = egui::Slider::new(v, min..=max).show_value(false).logarithmic(log);
    if log && min <= 0.0 {
        s = s.smallest_positive(max * LOG_FROM_ZERO);
    }
    if int {
        s = s.integer();
    }
    ui.add(s)
}

/// A weight as its line shows it.
fn weight_text(w: f64) -> String {
    if w == 0.0 {
        "0".into()
    } else if w < 0.1 {
        format!("{w:.3}")
    } else if w < 10.0 {
        format!("{w:.2}")
    } else {
        format!("{w:.1}")
    }
}

/// What a wire into a box has set: its name on the left, its tick settings (Invert) and its number
/// (Weight) on the right, and the number's slider under them. `defs`, `v`: the wire's settings
/// (`InputDef::per_wire`); a setting that is neither a number nor an Off/On choice is not drawn
/// here. `drawn` is told where each setting's control is.
pub(super) fn wire_control(ui: &mut egui::Ui, p: &Pal, name: &str, defs: &[ParamDef], v: &mut Params, drawn: &mut dyn FnMut(usize, Rect)) -> Touched {
    let mut t = Touched::default();
    let number = defs.iter().position(|d| matches!(d.kind, Kind::Num { .. }));
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for (i, d) in defs.iter().enumerate() {
                if !matches!(&d.kind, Kind::Choice(o) if o.len() == 2) {
                    continue;
                }
                let mut on = v[i].choice() == 1;
                let r = ui.checkbox(&mut on, RichText::new(d.label).size(11.5));
                drawn(i, r.rect);
                if r.changed() {
                    v[i] = Value::Choice(on as usize);
                    t |= Touched::SET;
                }
            }
            if let Some(n) = number {
                ui.label(RichText::new(weight_text(v[n].num())).size(12.0));
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(RichText::new(name).size(12.0).color(p.text2)).truncate().selectable(false));
            });
        });
    });
    if let Some(n) = number {
        let Kind::Num { min, max, log, int, .. } = defs[n].kind else { return t };
        let mut x = v[n].num();
        ui.spacing_mut().slider_width = ui.available_width() - 2.0;
        // The arrow keys step it from 0 to the first value and up (egui's own move it by a pixel).
        let (left, right) = ui.input(|i| (i.key_pressed(egui::Key::ArrowLeft), i.key_pressed(egui::Key::ArrowRight)));
        let focused = ui.memory(|m| m.focused());
        let was = x;
        let r = num_slider(ui, &mut x, min, max, log, int);
        drawn(n, r.rect);
        t.dragging |= r.dragged();
        t.released |= r.drag_stopped();
        if (left || right) && focused == Some(r.id) {
            x = crate::routing::nudged(was, min, max, log, int, right);
            t |= Touched::SET;
            v[n] = Value::Num(x);
        } else if r.changed() {
            v[n] = Value::Num(x);
            t.changed = true;
        }
    }
    t
}

/// A number: its label and value, and a slider.
pub(super) fn num_control(ui: &mut egui::Ui, p: &Pal, d: &ParamDef, val: &mut Value, info: &ImageInfo, drawn: &mut dyn FnMut(&egui::Ui, &egui::Response)) -> Touched {
    let Kind::Num { min, max, log, int, unit } = &d.kind else { return Touched::default() };
    let mut t = Touched::default();
    let mut v = val.num();
    let text = value_text(v, *unit, *int, info);
    let right = |ui: &mut egui::Ui| {
        ui.label(RichText::new(text).size(12.0));
    };
    let r = slider_row(ui, p, d.label, &mut v, (*min, *max, *log, *int), right, drawn);
    t.dragging |= r.dragged();
    t.released |= r.drag_stopped();
    if r.changed() {
        *val = Value::Num(v);
        t.changed = true;
    }
    t
}

/// A number or Auto (stored as NaN): as a number, with a button for Auto. `found`: what Auto
/// chose, once that is known; `elsewhere`: it can't be, the box is not on the list on screen.
/// `in_pixels`: how many pixels a value comes to, for the settings
/// that say so under their slider.
#[allow(clippy::too_many_arguments)]
pub(super) fn auto_control(ui: &mut egui::Ui, p: &Pal, d: &ParamDef, val: &mut Value, info: &ImageInfo, found: Option<f64>, elsewhere: bool, in_pixels: &dyn Fn(f64) -> Option<usize>, drawn: &mut dyn FnMut(&egui::Ui, &egui::Response)) -> Touched {
    let Kind::Auto { min, max, log, int, unit } = &d.kind else { return Touched::default() };
    let mut t = Touched::default();
    let is_auto = val.num().is_nan();
    let mut v = if is_auto { found.unwrap_or(if *log { (min * max).sqrt() } else { (min + max) / 2.0 }) } else { val.num() };
    let text = if is_auto && found.is_none() { (if elsewhere { "Auto" } else { "…" }).to_string() } else { value_text(v, *unit, *int, info) };
    let shown = v;
    let right = |ui: &mut egui::Ui| {
        if ui.selectable_label(is_auto, RichText::new("Auto").size(11.0)).clicked() {
            *val = if is_auto { Value::Num(shown) } else { Value::Num(f64::NAN) };
            t.changed = true;
            t.released = true;
        }
        ui.label(RichText::new(text).size(12.0).color(if is_auto { p.text2 } else { p.text }));
    };
    let r = slider_row(ui, p, d.label, &mut v, (*min, *max, *log, *int), right, drawn);
    t.dragging |= r.dragged();
    t.released |= r.drag_stopped();
    // Only the user's hand ends Auto: a slider rounding its value doesn't.
    if r.changed() && (r.dragged() || r.drag_started() || r.clicked()) {
        *val = Value::Num(v);
        t.changed = true;
    }
    if let Some(n) = in_pixels(if is_auto && found.is_none() { f64::NAN } else { v }) {
        ui.label(RichText::new(format!("{n} px")).size(11.0).color(p.text3));
    }
    t
}

/// One of a few options, as buttons in a row.
pub(super) fn choice_control(ui: &mut egui::Ui, p: &Pal, d: &ParamDef, val: &mut Value) -> Touched {
    let Kind::Choice(opts) = &d.kind else { return Touched::default() };
    let mut t = Touched::default();
    if !d.label.is_empty() {
        ui.label(RichText::new(d.label).size(12.0).color(p.text2));
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
        let cur = val.choice();
        for (o, name) in opts.iter().enumerate() {
            if ui.selectable_label(cur == o, *name).clicked() && cur != o {
                *val = Value::Choice(o);
                t.changed = true;
                t.released = true;
            }
        }
    });
    t
}

/// Options that can be on together, as buttons in a row; one option alone, as a tick.
pub(super) fn flags_control(ui: &mut egui::Ui, p: &Pal, d: &ParamDef, val: &mut Value) -> Touched {
    let Kind::Flags(opts) = &d.kind else { return Touched::default() };
    let mut t = Touched::default();
    // One option alone is a tick named by it.
    if let [only] = opts {
        let mut on = val.choice() & 1 == 1;
        if ui.checkbox(&mut on, RichText::new(*only).size(12.0)).changed() {
            *val = Value::Choice(on as usize);
            t |= Touched::SET;
        }
        return t;
    }
    ui.label(RichText::new(d.label).size(12.0).color(p.text2));
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
        let cur = val.choice();
        for (o, name) in opts.iter().enumerate() {
            let on = cur >> o & 1 == 1;
            if ui.selectable_label(on, *name).clicked() {
                *val = Value::Choice(cur ^ (1 << o));
                t.changed = true;
                t.released = true;
            }
        }
    });
    t
}

/// A number to type, or to drag.
pub(super) fn typed_control(ui: &mut egui::Ui, p: &Pal, d: &ParamDef, val: &mut Value) -> Touched {
    let Kind::Typed { min, max, suffix } = &d.kind else { return Touched::default() };
    let mut t = Touched::default();
    let mut v = val.num();
    ui.horizontal(|ui| {
        ui.label(RichText::new(d.label).size(12.0).color(p.text2));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let r = ui.add(egui::DragValue::new(&mut v).range(*min..=*max).suffix(*suffix).speed(0.1).max_decimals(3));
            if r.changed() {
                *val = Value::Num(v);
                t.changed = true;
                t.released |= !r.dragged();
            }
            t.dragging |= r.dragged();
            t.released |= r.drag_stopped();
        });
    });
    t
}

/// What a row's "With", "Apply to" or "Patches from" reads, picked from a list. `choices`: the
/// images below the row, bottom first, the last its own input (`LayerPanel::with_choices`);
/// `now`: where its wire comes from, None for its own input. Gives the pick when it changes:
/// where the wire is to come from, None for no wire. `salt` tells this list from any other on
/// screen.
pub(super) fn level_control(ui: &mut egui::Ui, p: &Pal, d: &ParamDef, choices: &[(String, OutRef)], now: Option<&OutRef>, salt: impl egui::AsIdSalt) -> Option<Option<OutRef>> {
    let last = choices.len().checked_sub(1)?;
    let cur = match now {
        Some(from) => choices.iter().position(|c| c.1 == *from),
        None => Some(last),
    };
    ui.label(RichText::new(d.label).size(12.0).color(p.text2));
    let mut pick = cur;
    let shown = cur.map_or("Another output", |c| choices[c].0.as_str());
    egui::ComboBox::from_id_salt(salt).width(ui.available_width() - 4.0).selected_text(shown).show_ui(ui, |ui| {
        for (j, c) in choices.iter().enumerate() {
            ui.selectable_value(&mut pick, Some(j), c.0.as_str());
        }
    });
    let j = pick.filter(|_| pick != cur)?;
    Some((j < last).then(|| choices[j].1.clone()))
}

/// One weight for each channel of the file, each with a slider.
pub(super) fn weights_control(ui: &mut egui::Ui, p: &Pal, d: &ParamDef, val: &mut Value, info: &ImageInfo) -> Touched {
    let mut t = Touched::default();
    let Value::Weights(ws) = val else { return t };
    ui.label(RichText::new(d.label).size(12.0).color(p.text2));
    for (c, w) in ws.iter_mut().enumerate() {
        let name = info.channels.get(c).cloned().unwrap_or_else(|| format!("Channel {}", c + 1));
        ui.horizontal(|ui| {
            ui.label(RichText::new(name).size(12.0).color(p.text2));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("{w:.2}")).size(12.0));
            });
        });
        ui.spacing_mut().slider_width = ui.available_width() - 2.0;
        let r = ui.add(egui::Slider::new(w, -2.0..=2.0).show_value(false));
        t.dragging |= r.dragged();
        t.released |= r.drag_stopped();
        t.changed |= r.changed();
    }
    t
}

/// Two settings, a smaller and a larger length, as one slider with two handles: the FFT
/// filter's band. A handle is dragged, or a click on the track moves the nearer one; the two
/// never cross. `drawn` is told where the slider is. Returns whether they changed, are being
/// dragged, or were let go.
#[allow(clippy::too_many_arguments)]
pub(super) fn range_control(ui: &mut egui::Ui, p: &Pal, id: u64, info: &ImageInfo, defs: &[ParamDef], vals: &mut Params, a: usize, b: usize, drawn: &mut dyn FnMut(Rect)) -> Touched {
    let (Kind::Num { min, max, log, .. }, Kind::Num { .. }) = (&defs[a].kind, &defs[b].kind) else { return Touched::default() };
    let (min, max, log) = (*min, *max, *log);
    let (mut lo, mut hi) = (vals[a].num().min(vals[b].num()), vals[a].num().max(vals[b].num()));
    let short = |v: f64| match defs[a].kind {
        Kind::Num { unit: Unit::Period, .. } => show_period(v, info).split(" · ").next().unwrap_or("").to_string(),
        Kind::Num { unit: Unit::Length, .. } => show_len(v, info),
        _ => format!("{v:.2}"),
    };
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kept").size(12.0).color(p.text2));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(format!("{} – {}", short(lo), short(hi))).size(12.0));
        });
    });
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width() - 2.0, 20.0), Sense::click_and_drag());
    drawn(rect);
    let track = rect.shrink2(egui::vec2(7.0, 0.0));
    let to_t = |v: f64| if log { (v / min).ln() / (max / min).ln() } else { (v - min) / (max - min) };
    let from_t = |t: f64| if log { min * (max / min).powf(t) } else { min + t * (max - min) };
    let x_of = |v: f64| track.left() + track.width() * to_t(v).clamp(0.0, 1.0) as f32;
    let v_at = |x: f32| from_t((((x - track.left()) / track.width().max(1.0)) as f64).clamp(0.0, 1.0));
    // Which handle the drag holds: the nearer one where it began.
    let held_id = ui.make_persistent_id(("range handle", id, a));
    let nearer_hi = |x: f32| (x - x_of(hi)).abs() < (x - x_of(lo)).abs() || (x_of(hi) - x_of(lo)).abs() < 1.0 && x > x_of(hi);
    if resp.drag_started() {
        if let Some(q) = ui.input(|i| i.pointer.press_origin()) {
            ui.data_mut(|d| d.insert_temp(held_id, nearer_hi(q.x)));
        }
    }
    let gap = |v: f64| if log { v * 1.02 } else { v + (max - min) * 0.01 };
    let ungap = |v: f64| if log { v / 1.02 } else { v - (max - min) * 0.01 };
    let mut moved = false;
    if let Some(q) = resp.interact_pointer_pos().filter(|_| resp.dragged() || resp.clicked()) {
        let upper = if resp.clicked() { nearer_hi(q.x) } else { ui.data(|d| d.get_temp(held_id)).unwrap_or(false) };
        let v = v_at(q.x);
        if upper {
            hi = v.max(gap(lo)).min(max);
        } else {
            lo = v.min(ungap(hi)).max(min);
        }
        moved = true;
    }
    let painter = ui.painter_at(rect.expand(2.0));
    let y = rect.center().y;
    painter.line_segment([egui::pos2(track.left(), y), egui::pos2(track.right(), y)], Stroke::new(3.0, p.line2));
    painter.line_segment([egui::pos2(x_of(lo), y), egui::pos2(x_of(hi), y)], Stroke::new(3.0, p.accent));
    for v in [lo, hi] {
        painter.circle_filled(egui::pos2(x_of(v), y), 6.0, p.text);
        painter.circle_stroke(egui::pos2(x_of(v), y), 6.0, Stroke::new(1.5, p.accent));
    }
    let changed = moved && (lo != vals[a].num() || hi != vals[b].num());
    if changed {
        vals[a] = Value::Num(lo);
        vals[b] = Value::Num(hi);
    }
    Touched { changed, dragging: resp.dragged(), released: resp.drag_stopped() || resp.clicked() }
}

/// The image's radial FFT with the filter's response over it, and draggable cut-offs.
/// `profile`: the radial FFT, once there is one. `drawn` is told where each cut-off's handle is.
#[allow(clippy::too_many_arguments)]
pub(super) fn response_plot(ui: &mut egui::Ui, p: &Pal, plot: &Plot, profile: Option<&Profile>, id: u64, info: &ImageInfo, defs: &[ParamDef], vals: &mut Params, height: f32, drawn: &mut dyn FnMut(usize, Rect)) -> Touched {
    let mut touched = Touched::default();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), height), Sense::hover());
    let area = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.bottom() - 16.0));
    let painter = ui.painter_at(rect);
    painter.rect_filled(area, 3.0, p.bgv);
    let (fmin, fmax) = (1.0 / info.w.max(info.h).max(4) as f64, 0.5f64);
    let span = (fmax / fmin).ln();
    let to_x = |f: f64| area.left() + area.width() * ((f / fmin).ln() / span) as f32;
    let to_f = |x: f32| (fmin * (((x - area.left()) / area.width()) as f64 * span).exp()).clamp(fmin, fmax);
    // Dark where the filter removes.
    let columns = 120;
    for c in 0..columns {
        let (x0, x1) = (area.left() + area.width() * c as f32 / columns as f32, area.left() + area.width() * (c + 1) as f32 / columns as f32);
        let g = (plot.response)(to_f((x0 + x1) / 2.0));
        let a = ((1.0 - g) * 150.0) as u8;
        if a > 0 {
            painter.rect_filled(Rect::from_min_max(Pos2::new(x0, area.top()), Pos2::new(x1 + 0.5, area.bottom())), 0.0, Color32::from_black_alpha(a));
        }
    }
    if let Some(pr) = profile.filter(|q| !q.power.is_empty()) {
        let (lo, hi) = pr.power.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
        let h = (hi - lo).max(1e-3);
        let pts: Vec<Pos2> = pr.freq.iter().zip(&pr.power).filter(|(f, _)| **f as f64 >= fmin).map(|(f, v)| Pos2::new(to_x(*f as f64), area.bottom() - 2.0 - (v - lo) / h * (area.height() - 4.0))).collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.0, p.text2)));
    }
    let curve: Vec<Pos2> = (0..=160)
        .map(|i| {
            let x = area.left() + area.width() * i as f32 / 160.0;
            Pos2::new(x, area.bottom() - 2.0 - (plot.response)(to_f(x)) as f32 * (area.height() - 4.0))
        })
        .collect();
    painter.add(egui::Shape::line(curve, Stroke::new(1.6, p.accent)));
    // Frequency axis.
    let (scale, unit) = match info.nm_per_px() {
        Some(nm) => (1.0 / nm, "/nm"),
        None => (1.0, "/px"),
    };
    let (a, b) = ((fmin * scale).log10().ceil() as i32, (fmax * scale).log10().floor() as i32);
    for e in a..=b {
        let v = 10f64.powi(e);
        let x = to_x(v / scale);
        painter.line_segment([Pos2::new(x, area.bottom()), Pos2::new(x, area.bottom() + 3.0)], Stroke::new(1.0, p.text3));
        let t = if e >= 0 { format!("{v:.0}") } else { format!("{v}") };
        painter.text(Pos2::new(x, area.bottom() + 4.0), egui::Align2::CENTER_TOP, t, egui::FontId::proportional(10.0), p.text3);
    }
    painter.text(Pos2::new(area.right(), area.bottom() + 4.0), egui::Align2::RIGHT_TOP, unit, egui::FontId::proportional(10.0), p.text3);
    // Cut-offs: drag them.
    let px = info.px_len();
    for &pi in &plot.cutoffs {
        let Kind::Num { min, max, .. } = defs[pi].kind else { continue };
        let f = px / vals[pi].num();
        let x = to_x(f);
        let hit = Rect::from_center_size(Pos2::new(x, area.center().y), egui::vec2(12.0, area.height()));
        let r = ui.interact(hit, ui.scope_id().with(("cutoff", id, pi)), Sense::drag()).on_hover_cursor(egui::CursorIcon::ResizeHorizontal).on_hover_text(defs[pi].label);
        drawn(pi, hit);
        let strong = r.hovered() || r.dragged();
        painter.line_segment([Pos2::new(x, area.top()), Pos2::new(x, area.bottom())], Stroke::new(if strong { 2.0 } else { 1.2 }, p.accent));
        painter.circle_filled(Pos2::new(x, area.top() + 5.0), if strong { 4.5 } else { 3.5 }, p.accent);
        if r.dragged() {
            if let Some(q) = r.interact_pointer_pos() {
                vals[pi] = Value::Num((px / to_f(q.x)).clamp(min, max));
                touched.changed = true;
            }
            touched.dragging = true;
        }
        touched.released |= r.drag_stopped();
    }
    if let Some(q) = resp.hover_pos().filter(|q| area.contains(*q)) {
        let f = to_f(q.x);
        let text = format!("{}  ·  keeps {:.0} %", show_period(px / f, info), (plot.response)(f) * 100.0);
        painter.text(area.left_top() + egui::vec2(4.0, 2.0), egui::Align2::LEFT_TOP, text, egui::FontId::proportional(10.5), p.text);
    }
    touched
}
