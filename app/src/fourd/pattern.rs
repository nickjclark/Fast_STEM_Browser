//! The pattern pane: the pattern, the detectors on it and their dragging, its right-click menu,
//! and the patterns' display settings.

use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use fsb_engine::fourd::profile::{self, PatternPolar};
use fsb_engine::fourd::reduce::Method;
use fsb_engine::fourd::session::Source;
use fsb_engine::task::{Poll, Task};

use super::detectors::{COLOURS, GRAB, Det, DetShape, NewDet, Part, det_at, next_colour, pattern_cells};
use super::full::{FullKey, FullOut};
use super::scan::outline;
use super::{PICKED, PatternFrom};
use crate::App;
use crate::picture::display::{FftLimits, Slot};
use crate::tools::overlays::shapes::{self, ShapeKind, outline_colour};
use crate::picture::polar_view::{linear_ticks, strip_draw, strip_input, strip_parts};

impl App {
    /// The pattern pane, in `rect`: the pattern, the detectors on it, and their dragging.
    pub(crate) fn fourd_pattern(&mut self, ui: &mut egui::Ui, rect: Rect) {
        // The profiles in a strip under it, when asked for and there is room.
        let (rect, strip) = if self.fourd.profiles && self.fourd.s.held.is_some() { crate::picture::fft_pane::picture_and_strip(rect, true) } else { (rect, None) };
        if let Some(s) = strip {
            self.fourd_profiles(ui, s);
        }
        let p = self.pal;
        let (look, map) = (self.disp.pattern, self.disp.shown(Slot::Pattern));
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);
        let f = &mut self.fourd;
        let Some(held) = f.s.held.clone() else {
            // While the patterns are read, one clicked on the scan image comes from the file.
            if f.s.note.is_none() && self.fourd_early_pattern(ui, &resp, rect) {
                return;
            }
            let f = &mut self.fourd;
            let text = match (&f.s.note, &f.s.reading) {
                (Some(e), _) => format!("Can't read the patterns: {e}"),
                // How far, in the bar at the bottom left.
                (None, Some(_)) if f.pick.is_some() => "A rectangle's sum shows once the patterns are read".to_string(),
                (None, Some(_)) => "Click the scan image".to_string(),
                _ => String::new(),
            };
            painter.text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(13.0), p.text2);
            return;
        };
        let full = [held.det[0] * held.bin, held.det[1] * held.bin];
        f.pz.apply_fit(rect, full[1] as f32, full[0] as f32);
        // The pattern: under the pointer on the scan image, or the chosen component's, or the mean.
        let comp = match (f.s.source, &f.s.comps) {
            // The components themselves, not a copy of the pattern every frame.
            (Source::Component(c), Some(r)) if f.pick.is_none() && c < r.patterns.len() => Some((r.clone(), c)),
            _ => None,
        };
        let lim = look.limits();
        let look_key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (look.log, lim.lo.to_bits(), lim.hi.to_bits(), lim.gamma.to_bits(), map).hash(&mut h);
            h.finish()
        };
        // A rectangle of scan positions: their patterns' sum, made off the window's thread; the
        // last picture stays until it is ready.
        let several = f.pick.filter(|r| comp.is_none() && r[2].saturating_sub(r[0]) * r[3].saturating_sub(r[1]) > 1);
        let summed = several.and_then(|r| f.pick_pattern(&held, r, ui.ctx()));
        let waiting = several.is_some() && summed.is_none() && f.tex.is_some();
        // At full size when the held copy is binned: one pattern and the mean at once (a pattern
        // is one frame unpacked), a rectangle's sum once it has been still a moment.
        let twin = f.s.twin().filter(|_| comp.is_none());
        // Read from the file (the packed frames didn't fit), one pattern comes off the window's
        // thread too, like a rectangle's sum: a slow share would freeze the window.
        let from_file = twin.as_ref().is_some_and(|t| t.full_from_file() == Some(true));
        let one = f.pick.filter(|r| comp.is_none() && from_file && r[2].saturating_sub(r[0]) * r[3].saturating_sub(r[1]) == 1);
        let full_sum = match (several.or(one), &twin, several.is_none() || summed.is_some()) {
            (Some(r), Some(t), true) => {
                let t2 = t.clone();
                f.full_result(1, FullKey::Sum { r, data: t.id() }, ui.ctx(), move |st| t2.patterns_sum_while(r, &st).map(FullOut::Sum))
            }
            _ => None,
        };
        let full_sum = full_sum.filter(|o| matches!(**o, FullOut::Sum(_)));
        let src = PatternFrom::Data { held: held.id(), comp: comp.as_ref().map(|(r, c)| (r.id, *c)), twin: twin.as_ref().map(|t| t.id()), full_sum: full_sum.is_some() };
        let key = (f.pick, src, look_key);
        if (f.tex_for != Some(key) || f.tex.is_none()) && !waiting {
            let (pat, det, spread) = match comp {
                Some((r, c)) => (r.patterns[c].clone(), r.det, if r.method == Method::Pca { Spread::Signed } else { Spread::Unsigned }),
                None => {
                    let (pat, det) = match (f.pick, full_sum.as_deref(), summed, &twin) {
                        (_, Some(FullOut::Sum(s)), _, Some(t)) => (s.iter().map(|v| *v as f32).collect(), t.det),
                        (_, _, Some(s), _) => (s.iter().map(|v| *v as f32).collect(), held.det),
                        (Some([y, x, ..]), _, None, Some(t)) if !from_file => (t.pattern(y, x), t.det),
                        (Some([y, x, ..]), _, None, _) => (held.pattern(y, x), held.det),
                        (None, _, _, Some(t)) => (t.mean.clone(), t.det),
                        (None, _, _, None) => (held.mean.clone(), held.det),
                    };
                    (pat, det, Spread::Counts { log: look.log })
                }
            };
            let (img, hist) = pattern_picture(&pat, det, spread, lim, map);
            f.shown_pat = Some((Arc::new(pat), det, matches!(spread, Spread::Signed), (f.pick, src)));
            // The profiles, drawn before the pattern, follow on the next frame.
            if f.profiles {
                ui.ctx().request_repaint();
            }
            f.pat_hist = hist;
            match &mut f.tex {
                Some(t) => t.set(img, egui::TextureOptions::NEAREST),
                None => f.tex = Some(ui.ctx().load_texture("4d pattern", img, egui::TextureOptions::NEAREST)),
            }
            f.tex_for = Some(key);
        }
        let pz = f.pz;
        let to_scr = |q: [f64; 2]| pz.to_screen(rect, Vec2::new(q[0] as f32, q[1] as f32));
        let to_pat = |q: Pos2| {
            let v = pz.to_image(rect, q);
            [v.x as f64, v.y as f64]
        };
        if let Some(t) = &f.tex {
            let r = Rect::from_min_max(to_scr([0.0, 0.0]), to_scr([full[1] as f64, full[0] as f64]));
            painter.image(t.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        // The detectors.
        for (i, d) in f.dets.iter().enumerate() {
            let c = COLOURS[d.colour % COLOURS.len()];
            let w = if i == f.active { 2.2 } else { 1.3 };
            match &d.shape {
                DetShape::Ring { c: cen, r0, r1 } => {
                    for r in [*r0, *r1].into_iter().filter(|r| *r > 0.0) {
                        let rs = r as f32 * pz.zoom;
                        painter.circle_stroke(to_scr(*cen), rs, Stroke::new(w + 2.0, outline_colour(c)));
                        painter.circle_stroke(to_scr(*cen), rs, Stroke::new(w, c));
                    }
                    let q = to_scr(*cen);
                    painter.line_segment([q - Vec2::new(4.0, 0.0), q + Vec2::new(4.0, 0.0)], Stroke::new(1.2, c));
                    painter.line_segment([q - Vec2::new(0.0, 4.0), q + Vec2::new(0.0, 4.0)], Stroke::new(1.2, c));
                }
                DetShape::Region(k, pts) => shapes::draw(&painter, *k, pts, &to_scr, c, w, f.open_poly == Some(i), i == f.active),
            }
        }
        if let (PICKED, Some([x0, y0, x1, y1])) = (f.active, f.pat_pick) {
            outline(&painter, Rect::from_min_max(to_scr([x0, y0]), to_scr([x1, y1])));
        }
        let label = match (f.pick, f.s.source, &f.s.comps) {
            (Some([y, x, y1, x1]), _, _) if y1.saturating_sub(y) * x1.saturating_sub(x) == 1 => format!("({x}, {y})"),
            (Some([y, x, y1, x1]), _, _) => format!("Sum of {x}–{}, {y}–{}", x1.saturating_sub(1), y1.saturating_sub(1)),
            (None, Source::Component(c), Some(r)) => format!("{} {}", if r.method == Method::Pca { "PCA" } else { "NMF" }, c + 1),
            _ => "Sum".into(),
        };
        painter.text(rect.left_top() + Vec2::new(8.0, 30.0), egui::Align2::LEFT_TOP, label, egui::FontId::proportional(12.0), Color32::WHITE);
        // Measuring, as on the image: the pattern's own measurements, and a measuring tool out
        // takes presses before the detectors do.
        let zoom = pz.zoom;
        self.measure_draw_pattern(ui, rect, zoom, &to_scr);
        if self.measure_input_pattern(ui, &resp, &to_pat, &to_scr) {
            if !self.measure.took_right {
                self.fourd_pattern_menu(&resp);
            }
            return;
        }
        let f = &mut self.fourd;
        let (det, bin) = (held.det, held.bin);
        // What a press can take hold of: a detector's rim or handle, or the inside of the one
        // making the image. Anywhere else a click or drag picks pattern pixels.
        let grabbable = |hit: Option<(usize, Part)>, source: Source, active: usize| {
            hit.filter(|(i, part)| !matches!(part, Part::Move(_)) || (matches!(source, Source::Detector | Source::Com(_) | Source::Dpc(_)) && active == *i))
        };
        // A right-click on one of those takes the detector away; anywhere else it opens the menu.
        let right_hit = resp.interact_pointer_pos().filter(|_| resp.secondary_clicked()).and_then(|q| grabbable(det_at(&f.dets, q, &to_scr, pz.zoom), f.s.source, f.active));
        // Dragging.
        let press = ui.input(|i| i.pointer.press_origin());
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(q) = press.filter(|q| rect.contains(*q)) {
                let at = to_pat(q);
                f.grab = match f.tool {
                    Some(NewDet::Polygon) | None => grabbable(det_at(&f.dets, q, &to_scr, pz.zoom), f.s.source, f.active).map(|(i, part)| {
                        // The centre of mass, or DPC, follows its detector while it is dragged.
                        if !(matches!(f.s.source, Source::Com(_) | Source::Dpc(_)) && f.active == i) {
                            f.s.source = Source::Detector;
                        }
                        f.active = i;
                        (i, if let Part::Move(_) = part { Part::Move(at) } else { part })
                    }),
                    Some(t) => {
                        let shape = match t {
                            NewDet::Disc => DetShape::Ring { c: at, r0: 0.0, r1: 1.0 },
                            NewDet::Ring => DetShape::Ring { c: at, r0: 0.5, r1: 1.0 },
                            _ => DetShape::Region(ShapeKind::Rect, vec![at, at]),
                        };
                        let part = match t {
                            NewDet::Disc => Part::Outer,
                            NewDet::Ring => Part::NewRing,
                            _ => Part::Handle(2),
                        };
                        f.dets.push(Det { shape, colour: next_colour(&f.dets), preset: None });
                        f.active = f.dets.len() - 1;
                        f.s.source = Source::Detector;
                        f.tool = None;
                        Some((f.dets.len() - 1, part))
                    }
                };
                if f.grab.is_none() && f.tool.is_none() && f.open_poly.is_none() {
                    f.pat_drag = Some(at);
                }
            }
        }
        if let Some(a) = f.pat_drag {
            // A rectangle of pattern pixels being dragged out: its image follows.
            if let Some(q) = resp.interact_pointer_pos() {
                f.pat_pick = Some(pattern_cells(a, to_pat(q), det, bin));
                f.active = PICKED;
                f.s.source = Source::Detector;
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.pat_drag = None;
            }
        } else if let Some((i, part)) = f.grab {
            if let (Some(q), Some(d)) = (resp.interact_pointer_pos(), f.dets.get_mut(i)) {
                let at = to_pat(q);
                match (&mut d.shape, part) {
                    (DetShape::Ring { c, .. }, Part::Move(last)) => {
                        *c = [c[0] + at[0] - last[0], c[1] + at[1] - last[1]];
                        f.grab = Some((i, Part::Move(at)));
                    }
                    (DetShape::Ring { c, r0, r1 }, Part::Outer) => {
                        let r = (at[0] - c[0]).hypot(at[1] - c[1]).max(0.5);
                        *r0 = r0.min(r - 0.5).max(0.0);
                        *r1 = r;
                    }
                    (DetShape::Ring { c, r0, r1 }, Part::NewRing) => {
                        let r = (at[0] - c[0]).hypot(at[1] - c[1]).max(1.0);
                        (*r0, *r1) = (r * 0.5, r);
                    }
                    (DetShape::Ring { c, r0, r1 }, Part::Inner) => *r0 = (at[0] - c[0]).hypot(at[1] - c[1]).min(*r1 - 0.5).max(0.0),
                    (DetShape::Region(_, pts), Part::Move(last)) => {
                        shapes::translate(pts, [at[0] - last[0], at[1] - last[1]]);
                        f.grab = Some((i, Part::Move(at)));
                    }
                    (DetShape::Region(k, pts), Part::Handle(h)) => shapes::move_handle(*k, pts, h, at),
                    _ => {}
                }
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.grab = None;
            }
        } else if resp.clicked() {
            if let Some(q) = resp.interact_pointer_pos() {
                let at = to_pat(q);
                match (f.tool, f.open_poly) {
                    (Some(NewDet::Polygon), None) => {
                        f.dets.push(Det { shape: DetShape::Region(ShapeKind::Polygon, vec![at]), colour: next_colour(&f.dets), preset: None });
                        f.open_poly = Some(f.dets.len() - 1);
                    }
                    (_, Some(i)) => {
                        if let Some(DetShape::Region(_, pts)) = f.dets.get_mut(i).map(|d| &mut d.shape) {
                            let closes = pts.len() >= 3 && to_scr(pts[0]).distance(q) <= GRAB * 1.5;
                            if closes {
                                f.open_poly = None;
                                f.tool = None;
                                f.active = i;
                                f.s.source = Source::Detector;
                            } else {
                                pts.push(at);
                            }
                        }
                    }
                    _ => {
                        // A detector's rim chooses it; elsewhere on the pattern a click picks that
                        // pixel, and off the pattern the whole of it.
                        match det_at(&f.dets, q, &to_scr, pz.zoom) {
                            Some((i, part)) if !matches!(part, Part::Move(_)) => f.active = i,
                            _ => {
                                let on = at[0] >= 0.0 && at[1] >= 0.0 && at[0] < full[1] as f64 && at[1] < full[0] as f64;
                                f.pat_pick = on.then(|| pattern_cells(at, at, det, bin));
                                f.active = PICKED;
                            }
                        }
                        f.s.source = Source::Detector;
                    }
                }
            }
        } else if let Some((i, _)) = right_hit {
            f.remove_det(i);
        }
        if resp.double_clicked() && f.open_poly.is_some() {
            f.open_poly = None;
            f.tool = None;
        }
        // Wheel to zoom, a right or middle drag to pan (a left drag picks), double-click to fit.
        if f.grab.is_none() && f.tool.is_none() {
            f.pz.input(ui, &resp, rect, false);
        }
        let over = resp.hover_pos().and_then(|q| grabbable(det_at(&f.dets, q, &to_scr, pz.zoom), f.s.source, f.active));
        match over.map(|o| o.1) {
            Some(Part::Inner | Part::Outer | Part::NewRing | Part::Handle(_)) => ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal),
            Some(Part::Move(_)) => ui.ctx().set_cursor_icon(egui::CursorIcon::Grab),
            None if resp.hovered() => ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair),
            None => {}
        }
        if right_hit.is_none() && !self.measure.took_right {
            self.fourd_pattern_menu(&resp);
        }
    }

    /// The radial and angle profiles of the pattern shown, in `strip`, about the bright disc's
    /// centre: against mrad once the convergence angle is known, else pattern pixels. As under the
    /// FFT, a drag on one chooses the band the other averages over, a double-click goes back to
    /// all of it, and a right-click offers Save CSV…. Pixels left out of the detectors are left
    /// out here too.
    fn fourd_profiles(&mut self, ui: &egui::Ui, strip: Rect) {
        let p = self.pal;
        let k = self.fourd_mrad_per_px();
        let log = self.disp.pattern.log;
        let f = &mut self.fourd;
        ui.painter_at(strip).rect_filled(strip, 0.0, p.bg);
        let (Some((pat, det, signed, from)), Some(held)) = (f.shown_pat.clone(), f.s.held.clone()) else { return };
        let full = [held.det[0] * held.bin, held.det[1] * held.bin];
        // Each pixel of this pattern is this many full pattern pixels across (binned, or a
        // component of patterns binned further).
        let scale = full[1] as f64 / det[1].max(1) as f64;
        let centre = f.disc_c.unwrap_or([full[1] as f64 / 2.0, full[0] as f64 / 2.0]);
        let key = (from, [centre[0].to_bits(), centre[1].to_bits()], (f.s.cross, f.s.cross_width, f.s.hot));
        if f.prof.as_ref().is_none_or(|(had, _)| *had != key) {
            let mask = f.s.mask(scale.round().max(1.0) as usize).filter(|m| m.len() == det[0] * det[1]);
            f.prof = Some((key, Arc::new(profile::polar(&pat, det, scale, centre, mask.as_deref()))));
        }
        let Some((_, polar)) = f.prof.clone() else { return };
        // The radial axis in mrad, or full pattern pixels; its band is kept in pixels.
        let unit = k.unwrap_or(1.0);
        let unit_name = if k.is_some() { "mrad" } else { "px" };
        let r1 = polar.rings as f64 * polar.ring * unit;
        let parts = strip_parts(strip);
        let input = strip_input(ui, &parts, ui.scope_id().with("pattern profiles"), (0.0, r1), 360.0);
        if let Some(b) = input.radius_band {
            f.prof_bands[1] = b.map(|(a, b)| (a / unit, b / unit));
        }
        if let Some(b) = input.angle_band {
            f.prof_bands[0] = b;
        }
        if input.pressed {
            f.on_pattern = true;
        }
        let radial = polar.radial_profile(f.prof_bands[0]);
        let angle = polar.angle_profile(f.prof_bands[1]);
        if input.save {
            let mut rows: Vec<Vec<String>> = radial.iter().enumerate().filter_map(|(j, x)| x.map(|q| vec!["radial".into(), (polar.radius_of(j) * unit).to_string(), q.to_string()])).collect();
            rows.extend(angle.iter().enumerate().filter_map(|(a, x)| x.map(|q| vec!["angle".into(), PatternPolar::angle_of(a).to_string(), q.to_string()])));
            let text = crate::out::csv_out::csv(&["profile", &format!("radius ({unit_name}) or angle (degrees)"), "mean"], &rows);
            self.save_csv("pattern_profiles", text);
            return;
        }
        // On the pattern's own scale: Log as the pattern pane shows it.
        let height = |q: f64| if log && !signed { q.max(0.0).ln_1p() } else { q };
        let rpts: Vec<(f64, f64)> = radial.iter().enumerate().filter_map(|(j, x)| x.map(|q| (polar.radius_of(j) * unit, height(q)))).collect();
        let apts: Vec<(f64, f64)> = angle.iter().enumerate().filter_map(|(a, x)| x.map(|q| (PatternPolar::angle_of(a), q))).collect();
        let ticks = linear_ticks(0.0, r1);
        let last = ticks.len().saturating_sub(1);
        let ticks: Vec<(f64, String)> = ticks.into_iter().enumerate().map(|(i, t)| (t, if i == last { format!("{t} {unit_name}") } else { format!("{t}") })).collect();
        let bands = [f.prof_bands[0], f.prof_bands[1].map(|(a, b)| (a * unit, b * unit))];
        strip_draw(ui, &p, &parts, (0.0, r1), &rpts, &ticks, 360.0, &apts, bands);
    }

    /// While the patterns are being read: the pattern at the one scan position picked, read
    /// from the file off the window's thread. False when there is none to show yet.
    fn fourd_early_pattern(&mut self, ui: &mut egui::Ui, resp: &egui::Response, rect: Rect) -> bool {
        let (look, map) = (self.disp.pattern, self.disp.shown(Slot::Pattern));
        let f = &mut self.fourd;
        let (Some(cube), Some([y, x, y1, x1])) = (f.s.cube.clone(), f.pick) else { return false };
        if y1.saturating_sub(y) * x1.saturating_sub(x) != 1 {
            return false;
        }
        if let Some((at, t)) = &mut f.early_job {
            match t.poll() {
                Poll::Done(r) => {
                    if let Ok(pat) = r {
                        f.early = Some((*at, pat));
                    }
                    f.early_job = None;
                }
                Poll::Running => ui.ctx().request_repaint_after(std::time::Duration::from_millis(16)),
                Poll::Lost => f.early_job = None,
            }
        }
        if f.early.as_ref().is_none_or(|e| e.0 != [y, x]) && f.early_job.is_none() {
            let c2 = cube.clone();
            let t = Task::spawn(crate::repaint(ui.ctx()), move |_| c2.pattern(y, x));
            f.early_job = Some(([y, x], t));
        }
        let Some((at, pat)) = &f.early else { return false };
        let lim = look.limits();
        let look_key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (look.log, lim.lo.to_bits(), lim.hi.to_bits(), lim.gamma.to_bits(), map).hash(&mut h);
            h.finish()
        };
        // Keyed apart from any held data's, which replaces it once read.
        let key = (Some([at[0], at[1], at[0] + 1, at[1] + 1]), PatternFrom::File, look_key);
        if f.tex_for != Some(key) || f.tex.is_none() {
            let (img, hist) = pattern_picture(pat, cube.det, Spread::Counts { log: look.log }, lim, map);
            f.pat_hist = hist;
            match &mut f.tex {
                Some(t) => t.set(img, egui::TextureOptions::NEAREST),
                None => f.tex = Some(ui.ctx().load_texture("4d pattern", img, egui::TextureOptions::NEAREST)),
            }
            f.tex_for = Some(key);
        }
        f.pz.apply_fit(rect, cube.det[1] as f32, cube.det[0] as f32);
        f.pz.input(ui, resp, rect, false);
        let pz = f.pz;
        let painter = ui.painter_at(rect);
        if let Some(t) = &f.tex {
            let r = Rect::from_min_max(pz.to_screen(rect, Vec2::ZERO), pz.to_screen(rect, Vec2::new(cube.det[1] as f32, cube.det[0] as f32)));
            painter.image(t.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        painter.text(rect.left_top() + Vec2::new(8.0, 30.0), egui::Align2::LEFT_TOP, format!("({}, {})", at[1], at[0]), egui::FontId::proportional(12.0), Color32::WHITE);
        true
    }

    /// The pattern's right-click menu: its contrast, colour map and view.
    fn fourd_pattern_menu(&mut self, resp: &egui::Response) {
        let config = egui::Popup::context_menu(resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        config.show(|ui| {
            ui.set_min_width(210.0);
            ui.set_max_width(270.0);
            let p = self.pal;
            ui.label(RichText::new("Contrast").size(11.0).color(p.text3));
            self.pattern_display(ui, true, false);
            ui.label(RichText::new("Colour map").size(11.0).color(p.text3));
            let now = self.disp.pattern.cmap;
            egui::ComboBox::from_id_salt("pattern colour map").selected_text(now.name()).show_ui(ui, |ui| {
                for (group, maps) in fsb_engine::Colormap::grouped(Slot::Pattern.family()) {
                    ui.label(RichText::new(group).size(11.0).color(p.text3));
                    for m in maps {
                        let m = m.with_reversed(now.is_reversed());
                        if ui.selectable_label(m == now, m.name()).clicked() {
                            self.disp.pattern.cmap = m;
                        }
                    }
                }
            });
            let mut inverted = self.disp.inverted(Slot::Pattern);
            if ui.checkbox(&mut inverted, "Reverse").changed() {
                self.disp.toggle_reverse(Slot::Pattern);
            }
            ui.separator();
            if ui.button("Reset view").clicked() {
                self.fourd.pz.fit = true;
                ui.close();
            }
        });
    }

    /// The patterns' display settings, in the Display section and the pattern's right-click menu.
    /// Short, only the histogram with its handles; full, also Normal or Log and gamma; with
    /// `with_map`, the colour map first.
    pub(crate) fn pattern_display(&mut self, ui: &mut egui::Ui, full: bool, with_map: bool) {
        let p = self.pal;
        if with_map {
            crate::picture::cmap_picker::show(ui, &p, &mut self.picker, &mut self.disp, Slot::Pattern);
            ui.add_space(4.0);
        }
        if full {
            ui.horizontal(|ui| {
                if ui.selectable_label(!self.disp.pattern.log, "Normal").clicked() {
                    self.disp.pattern.log = false;
                }
                if ui.selectable_label(self.disp.pattern.log, "Log").clicked() {
                    self.disp.pattern.log = true;
                }
            });
        }
        if !self.fourd.pat_hist.is_empty() {
            let l = self.disp.pattern.limits();
            let strip = crate::picture::display::Strip { map: self.disp.shown(Slot::Pattern), gamma: l.gamma, value: crate::picture::display::even };
            let id = if self.disp.pattern.log { "pattern log" } else { "pattern" };
            let e = crate::picture::display::histogram(ui, &p, id, &self.fourd.pat_hist, [l.lo, l.hi], Some(strip));
            let t = self.disp.pattern.limits_mut();
            if e.reset {
                (t.lo, t.hi) = (0.0, 1.0);
            } else if let Some(q) = e.moved {
                (t.lo, t.hi) = (q[0], q[1]);
            }
        }
        if !full {
            return;
        }
        let t = self.disp.pattern.limits_mut();
        let inverted = if t.hi < t.lo { "  ·  inverted" } else { "" };
        ui.label(RichText::new(format!("Black {:.3}  ·  white {:.3}{inverted}", t.lo, t.hi)).size(11.0).color(p.text3));
        crate::picture::display::gamma_row(ui, &p, &mut t.gamma, 0.1..=3.0);
    }
}

/// How a pattern's values make its automatic range, 0 to 1, before black and white are set.
#[derive(Clone, Copy, Debug)]
pub(super) enum Spread {
    /// Counts: 0 to the 99.9th percentile, of their log if asked.
    Counts { log: bool },
    /// A PCA component's: minus to plus its largest size, zero in the middle.
    Signed,
    /// An NMF component's: its lowest to its highest.
    Unsigned,
}

/// Bars in a pattern's histogram.
const PATTERN_BARS: usize = 128;

/// A pattern as a picture: its values on their automatic range (`spread`), black and white at
/// `lim`'s fractions of it, bent by its gamma, through `map`. Also the histogram of the values
/// over the automatic range, for the contrast control.
pub(super) fn pattern_picture(pat: &[f32], det: [usize; 2], spread: Spread, lim: FftLimits, map: fsb_engine::Colormap) -> (egui::ColorImage, Vec<u32>) {
    let t: Vec<f32> = match spread {
        Spread::Counts { log } => {
            let v: Vec<f32> = pat.iter().map(|x| if log { x.max(0.0).ln_1p() } else { *x }).collect();
            let mut s: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
            let top = if s.is_empty() {
                1.0
            } else {
                let k = ((s.len() - 1) as f64 * 0.999) as usize;
                *s.select_nth_unstable_by(k, f32::total_cmp).1
            };
            let top = if top > 0.0 { top } else { 1.0 };
            v.iter().map(|x| x / top).collect()
        }
        Spread::Signed => {
            let m = pat.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-30);
            pat.iter().map(|v| 0.5 + 0.5 * v / m).collect()
        }
        Spread::Unsigned => {
            let (lo, hi) = pat.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
            let span = (hi - lo).max(1e-30);
            pat.iter().map(|v| (v - lo) / span).collect()
        }
    };
    // Black to white through the map, as a table: the same steps as the histogram's strip.
    const STEPS: usize = 1024;
    let lut: Vec<Color32> = (0..STEPS)
        .map(|i| {
            let f = (i as f32 / (STEPS - 1) as f32).powf(lim.gamma.max(0.01));
            let c = map.rgb((f * (map.len() - 1) as f32).round() as usize);
            Color32::from_rgb(c[0], c[1], c[2])
        })
        .collect();
    let span = lim.hi - lim.lo;
    let span = if span >= 0.0 { span.max(1e-6) } else { span.min(-1e-6) };
    let mut hist = vec![0u32; PATTERN_BARS];
    let pixels = t
        .iter()
        .map(|x| {
            if x.is_finite() {
                hist[((x.clamp(0.0, 1.0) * PATTERN_BARS as f32) as usize).min(PATTERN_BARS - 1)] += 1;
            }
            let f = (x - lim.lo) / span;
            let f = if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) };
            lut[(f * (STEPS - 1) as f32) as usize]
        })
        .collect();
    (egui::ColorImage::new([det[1], det[0]], pixels), hist)
}

/// A component's pattern as a grey picture: from its lowest to its highest value, or for a
/// signed (PCA) one, zero in the middle grey.
pub(super) fn component_picture(pat: &[f32], det: [usize; 2], signed: bool) -> egui::ColorImage {
    let (lo, hi) = pat.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
    let gray: Vec<u8> = if signed {
        let m = lo.abs().max(hi.abs()).max(1e-30);
        pat.iter().map(|v| (128.0 + v / m * 127.0).clamp(0.0, 255.0) as u8).collect()
    } else {
        let span = (hi - lo).max(1e-30);
        pat.iter().map(|v| ((v - lo) / span * 255.0).clamp(0.0, 255.0) as u8).collect()
    };
    egui::ColorImage::from_gray([det[1], det[0]], &gray)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pattern_is_coloured_between_its_black_and_white() {
        // 1000 pixels 0 to 999: the automatic white is the 99.9th percentile, 998.
        let pat: Vec<f32> = (0..1000).map(|v| v as f32).collect();
        let grey = fsb_engine::Colormap::GREY;
        let full = FftLimits { lo: 0.0, hi: 1.0, gamma: 1.0 };
        let (img, hist) = pattern_picture(&pat, [10, 100], Spread::Counts { log: false }, full, grey);
        assert_eq!(hist.iter().sum::<u32>(), 1000);
        assert_eq!(img.pixels[0], Color32::from_rgb(grey.rgb(0)[0], grey.rgb(0)[1], grey.rgb(0)[2]));
        let top = grey.rgb(grey.len() - 1);
        assert_eq!(img.pixels[999], Color32::from_rgb(top[0], top[1], top[2]));
        // White at half the range: everything above it is white; inverted, black.
        let (img, _) = pattern_picture(&pat, [10, 100], Spread::Counts { log: false }, FftLimits { lo: 0.0, hi: 0.5, gamma: 1.0 }, grey);
        assert_eq!(img.pixels[600], img.pixels[999]);
        let (img, _) = pattern_picture(&pat, [10, 100], Spread::Counts { log: false }, FftLimits { lo: 1.0, hi: 0.0, gamma: 1.0 }, grey);
        assert_eq!(img.pixels[999], Color32::from_rgb(grey.rgb(0)[0], grey.rgb(0)[1], grey.rgb(0)[2]));
        // A PCA component: zero in the middle of the map.
        let (img, _) = pattern_picture(&[-2.0, 0.0, 2.0], [1, 3], Spread::Signed, full, grey);
        let mid = grey.rgb(((grey.len() - 1) as f32 * 0.5).round() as usize);
        let d = (img.pixels[1].r() as i32 - mid[0] as i32).abs();
        assert!(d <= 1, "{:?} vs {mid:?}", img.pixels[1]);
    }
}
