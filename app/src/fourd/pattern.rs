//! The pattern pane: the pattern, the detector of the box in hand drawn on it and dragged there,
//! its right-click menu, and the patterns' display settings.

use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use fsb_engine::fourd::boxes::VirtualDetector;
use fsb_engine::fourd::profile::{self, PatternPolar};
use fsb_engine::graph::{BoxId, Scan};
use fsb_engine::filters::{Params, Value};
use fsb_engine::task::{Poll, Task};

use super::detectors::{COLOURS, Det, DetShape, GRAB, NewDet, Part, RegionKind, det_at, drawn, pattern_cells};
use super::full::FullKey;
use super::{Around, Disc, Event, FourDUi, Measuring, PatternFrom};
use crate::picture::panel::Picture;
use crate::picture::display::{FftLimits, Slot};
use crate::tools::overlays::shapes::{self, outline_colour};
use crate::picture::polar_view::{linear_ticks, strip_draw, strip_input, strip_parts};

/// The detector a Detector and Shape setting hold on the patterns of `scan`: a ready-made one is
/// placed on the bright disc, a drawn one is where it was drawn; None for Sum and for what has no
/// shape (no disc, beyond the pattern).
fn shape_of(v: &Params, scan: &Scan, disc: Option<Disc>) -> Option<DetShape> {
    let choice = VirtualDetector::choice(v);
    if let Some(pr) = VirtualDetector::preset(choice) {
        let d = disc?;
        d.found?;
        let full = [scan.held.det[0] * scan.held.bin, scan.held.det[1] * scan.held.bin];
        return pr.shape(d.placed.0, d.placed.1, full);
    }
    VirtualDetector::drawn(choice, VirtualDetector::points(v))
}

/// The look of the pattern as a number: whatever changes it changes the texture.
pub(super) fn look_key(log: bool, lim: FftLimits, map: fsb_engine::Colormap) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (log, lim.lo.to_bits(), lim.hi.to_bits(), lim.gamma.to_bits(), map).hash(&mut h);
    h.finish()
}

/// What a drag on a detector's part does to its shape at pattern point `at`: the new shape and the
/// part as it is held now.
fn dragged(shape: &DetShape, part: Part, at: [f64; 2]) -> (DetShape, Part) {
    let mut shape = shape.clone();
    let mut part = part;
    match (&mut shape, part) {
        (DetShape::Ring { c, .. }, Part::Move(last)) => {
            *c = [c[0] + at[0] - last[0], c[1] + at[1] - last[1]];
            part = Part::Move(at);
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
            part = Part::Move(at);
        }
        (DetShape::Region(k, pts), Part::Handle(h)) => shapes::move_handle(drawn(*k), pts, h, at),
        _ => {}
    }
    (shape, part)
}

impl FourDUi {
    /// The pattern pane, in `rect`: the pattern, the detector in hand on it, and its dragging.
    pub(super) fn pattern(&mut self, env: &Around, pic: &mut Picture, meas: &mut Measuring, ui: &mut egui::Ui, rect: Rect) {
        let Some(view) = env.layers.scan_view() else { return };
        let Some((file, _)) = env.layers.file_on_screen() else { return };
        if self.component_pattern(env, pic, ui, rect) {
            return;
        }
        let now = env.layers.scan_now().cloned();
        let scan = now.as_ref().and_then(|n| n.scan()).cloned();
        // The profiles in a strip under it, when asked for and there is room.
        let (rect, strip) = if self.profiles && scan.is_some() { crate::picture::fft_pane::picture_and_strip(rect, true) } else { (rect, None) };
        if let (Some(s), Some(scan)) = (strip, &scan) {
            self.draw_profiles(env, pic, ui, s, scan);
        }
        let p = env.pal;
        let (look, map) = (pic.disp.pattern, pic.disp.shown(Slot::Pattern));
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);
        let Some(scan) = scan else {
            // While the patterns are read, one clicked on the scan image comes from the file.
            if self.early_pattern(env, pic, ui, &resp, rect) {
                return;
            }
            let f = &*self;
            let text = match &now {
                Some(n) if n.reading.is_empty() => "",
                Some(_) if f.pick.is_some() => "A rectangle's sum shows once the patterns are read",
                Some(_) => "Click the scan image",
                None => "",
            };
            painter.text(rect.center(), egui::Align2::CENTER_CENTER, text, egui::FontId::proportional(13.0), p.text2);
            return;
        };
        let held = scan.held.clone();
        let f = &mut *self;
        let full = [held.det[0] * held.bin, held.det[1] * held.bin];
        f.pz.apply_fit(rect, full[1] as f32, full[0] as f32);
        let lim = look.limits();
        let look_key = look_key(look.log, lim, map);
        // A rectangle of scan positions: their patterns' sum, made off the window's thread; the
        // last picture stays until it is ready.
        let cells = |r: [usize; 4]| r[2].saturating_sub(r[0]) * r[3].saturating_sub(r[1]);
        let several = f.pick.filter(|r| cells(*r) > 1);
        let summed = several.and_then(|r| f.pick_pattern(&held, r, ui.ctx()));
        let waiting = several.is_some() && summed.is_none() && f.tex.is_some();
        // At full size when the held copy is binned: one pattern and the mean at once (a pattern
        // is one frame unpacked), a rectangle's sum once it has been still a moment.
        let twin = scan.full.clone().filter(|t| t.det != held.det);
        // Read from the file (the packed frames didn't fit), one pattern comes off the window's
        // thread too, like a rectangle's sum: a slow share would freeze the window.
        let from_file = twin.as_ref().is_some_and(|t| t.full_from_file() == Some(true));
        let one = f.pick.filter(|r| from_file && cells(*r) == 1);
        let full_sum = match (several.or(one), &twin, several.is_none() || summed.is_some()) {
            (Some(r), Some(t), true) => {
                let t2 = t.clone();
                f.full_result(FullKey { r, data: t.id() }, ui.ctx(), move |st| t2.patterns_sum_while(r, &st))
            }
            _ => None,
        };
        let src = PatternFrom::Data { held: held.id(), twin: twin.as_ref().map(|t| t.id()), full_sum: full_sum.is_some() };
        let key = (f.pick, src, look_key);
        if (f.tex_for != Some(key) || f.tex.is_none()) && !waiting {
            let (pat, det) = match (f.pick, full_sum.as_deref(), summed, &twin) {
                (_, Some(s), _, Some(t)) => (s.iter().map(|v| *v as f32).collect(), t.det),
                (_, _, Some(s), _) => (s.iter().map(|v| *v as f32).collect(), held.det),
                (Some([y, x, ..]), _, None, Some(t)) if !from_file => (t.pattern(y, x), t.det),
                (Some([y, x, ..]), _, None, _) => (held.pattern(y, x), held.det),
                (None, _, _, Some(t)) => (t.mean.clone(), t.det),
                (None, _, _, None) => (held.mean.clone(), held.det),
            };
            let (img, hist) = pattern_picture(&pat, det, Spread::Counts { log: look.log }, lim, map);
            f.shown_pat = Some((Arc::new(pat), det, (f.pick, src)));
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
        // The detectors: the one in hand first, thick, then the others reading this scan, thin.
        let disc = f.disc.filter(|d| d.held == held.id());
        let hand = env.layers.detector_in_hand(file, &view);
        let mut dets: Vec<Det> = Vec::new();
        let mut ids: Vec<BoxId> = Vec::new();
        let hand_shape = hand.as_ref().and_then(|(_, v)| shape_of(v, &scan, disc));
        if let (Some((id, _)), Some(shape)) = (&hand, &hand_shape) {
            dets.push(Det { shape: shape.clone(), colour: 0 });
            ids.push(*id);
        }
        let mine = hand_shape.is_some() as usize;
        for (k, (id, v)) in env.layers.detectors_of(file, &view.scan).into_iter().filter(|d| Some(d.0) != hand.as_ref().map(|h| h.0)).enumerate() {
            if let Some(shape) = shape_of(&v, &scan, disc) {
                dets.push(Det { shape, colour: 1 + k % (COLOURS.len() - 1) });
                ids.push(id);
            }
        }
        let f = &mut *self;
        for (i, d) in dets.iter().enumerate() {
            let c = COLOURS[d.colour % COLOURS.len()];
            let (w, active) = if i < mine { (2.2, true) } else { (1.0, false) };
            match &d.shape {
                DetShape::Ring { c: cen, r0, r1 } => {
                    for r in [*r0, *r1].into_iter().filter(|r| *r > 0.0) {
                        let rs = r as f32 * pz.zoom;
                        painter.circle_stroke(to_scr(*cen), rs, Stroke::new(w + 2.0, outline_colour(c)));
                        painter.circle_stroke(to_scr(*cen), rs, Stroke::new(w, c));
                    }
                    if active {
                        let q = to_scr(*cen);
                        painter.line_segment([q - Vec2::new(4.0, 0.0), q + Vec2::new(4.0, 0.0)], Stroke::new(1.2, c));
                        painter.line_segment([q - Vec2::new(0.0, 4.0), q + Vec2::new(0.0, 4.0)], Stroke::new(1.2, c));
                    }
                }
                DetShape::Region(k, pts) => shapes::draw(&painter, drawn(*k), pts, &to_scr, c, w, false, active),
            }
        }
        if let Some(pts) = &f.poly {
            shapes::draw(&painter, drawn(RegionKind::Polygon), pts, &to_scr, COLOURS[0], 2.2, true, true);
        }
        let label = match f.pick {
            Some([y, x, y1, x1]) if y1.saturating_sub(y) * x1.saturating_sub(x) == 1 => format!("({x}, {y})"),
            Some([y, x, y1, x1]) => format!("Sum of {x}–{}, {y}–{}", x1.saturating_sub(1), y1.saturating_sub(1)),
            None => "Sum".into(),
        };
        painter.text(rect.left_top() + Vec2::new(8.0, 30.0), egui::Align2::LEFT_TOP, label, egui::FontId::proportional(12.0), Color32::WHITE);
        // Measuring, as on the image: the pattern's own measurements, and a measuring tool out
        // takes presses before the detectors do.
        let zoom = pz.zoom;
        meas.tools.on_pattern = self.on_pattern;
        meas.draw(ui, rect, zoom, &to_scr);
        if meas.input(ui, &resp, &to_pat, &to_scr) {
            if !meas.took_right() {
                self.pattern_menu(env, pic, &resp);
            }
            return;
        }
        let (det, bin) = (held.det, held.bin);
        // What a press can take hold of: a rim or handle of any detector, or the inside of the one
        // in hand.
        let grabbable = |hit: Option<(usize, Part)>| hit.filter(|(i, part)| !matches!(part, Part::Move(_)) || *i < mine);
        let hit_at = |q: Pos2| grabbable(det_at(&dets, q, &to_scr, pz.zoom));
        let choice = hand.as_ref().map_or(0, |(_, v)| VirtualDetector::choice(v));
        let draws = hand.is_some() && matches!(choice, 0 | 7);
        // The change to the box in hand this frame: its new shape.
        let mut change: Option<DetShape> = None;
        let mut released = false;
        let f = &mut *self;
        let on_pattern = |at: [f64; 2]| at[0] >= 0.0 && at[1] >= 0.0 && at[0] < full[1] as f64 && at[1] < full[0] as f64;
        let press = ui.input(|i| i.pointer.press_origin());
        if resp.drag_started_by(egui::PointerButton::Primary) && f.poly.is_none() {
            if let Some(q) = press.filter(|q| rect.contains(*q)) {
                let at = to_pat(q);
                match (f.tool, hand_shape.is_some()) {
                    (None, true) => {
                        if let Some((0, part)) = hit_at(q).filter(|h| h.0 < mine) {
                            f.grab = Some(if let Part::Move(_) = part { Part::Move(at) } else { part });
                        } else if hit_at(q).is_none() && draws {
                            f.pat_drag = Some(at);
                        }
                    }
                    (None, false) if draws => f.pat_drag = Some(at),
                    (Some(t), _) if t != NewDet::Polygon && hand.is_some() => {
                        let (shape, part) = match t {
                            NewDet::Disc => (DetShape::Ring { c: at, r0: 0.0, r1: 1.0 }, Part::Outer),
                            NewDet::Ring => (DetShape::Ring { c: at, r0: 0.5, r1: 1.0 }, Part::NewRing),
                            _ => (DetShape::Region(RegionKind::Rect, vec![at, at]), Part::Handle(1)),
                        };
                        change = Some(shape);
                        f.grab = Some(part);
                        f.tool = None;
                    }
                    _ => {}
                }
            }
        }
        if let Some(a) = f.pat_drag {
            // A rectangle of pattern pixels being dragged out: its image follows.
            if let Some(q) = resp.interact_pointer_pos() {
                let [x0, y0, x1, y1] = pattern_cells(a, to_pat(q), det, bin);
                change = Some(DetShape::Region(RegionKind::Rect, vec![[x0, y0], [x1, y1]]));
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.pat_drag = None;
                released = true;
            }
        } else if let Some(part) = f.grab {
            if let (Some(q), Some(shape)) = (resp.interact_pointer_pos(), change.clone().or_else(|| hand_shape.clone())) {
                let (new, part) = dragged(&shape, part, to_pat(q));
                if new != shape || change.is_some() {
                    change = Some(new);
                }
                f.grab = Some(part);
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
                f.grab = None;
                released = true;
            }
        } else if resp.clicked() {
            if let Some(q) = resp.interact_pointer_pos() {
                let at = to_pat(q);
                match (f.tool, f.poly.is_some()) {
                    (Some(NewDet::Polygon), false) if hand.is_some() => f.poly = Some(vec![at]),
                    (_, true) => {
                        let closes = f.poly.as_ref().is_some_and(|pts| pts.len() >= 3 && to_scr(pts[0]).distance(q) <= GRAB * 1.5);
                        if closes {
                            change = f.poly.take().map(|pts| DetShape::Region(RegionKind::Polygon, pts));
                            f.tool = None;
                            released = true;
                        } else if let Some(pts) = &mut f.poly {
                            pts.push(at);
                        }
                    }
                    _ => match hit_at(q) {
                        // Another detector's rim chooses its box.
                        Some((i, _)) if i >= mine => {
                            if let Some(out) = ids.get(i).and_then(|id| env.layers.output_of(file, *id)) {
                                f.tell(Event::LookAt(file, Some(out)));
                            }
                        }
                        // On the detector in hand, nothing; elsewhere on the pattern a click picks that pixel.
                        Some(_) => {}
                        None if draws && on_pattern(at) => {
                            let [x0, y0, x1, y1] = pattern_cells(at, at, det, bin);
                            change = Some(DetShape::Region(RegionKind::Rect, vec![[x0, y0], [x1, y1]]));
                            released = true;
                        }
                        None => {}
                    },
                }
            }
        }
        if resp.double_clicked() && f.poly.is_some() {
            if f.poly.as_ref().is_some_and(|pts| pts.len() >= 3) {
                change = f.poly.take().map(|pts| DetShape::Region(RegionKind::Polygon, pts));
                released = true;
            } else {
                f.poly = None;
            }
            f.tool = None;
        }
        // Wheel to zoom, a right or middle drag to pan (a left drag picks), double-click to fit.
        if f.grab.is_none() && f.pat_drag.is_none() && f.tool.is_none() {
            f.pz.input(ui, &resp, rect, false);
        }
        let dragging = f.grab.is_some() || f.pat_drag.is_some();
        let over = resp.hover_pos().and_then(hit_at);
        match over.map(|o| o.1) {
            Some(Part::Inner | Part::Outer | Part::NewRing | Part::Handle(_)) => ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal),
            Some(Part::Move(_)) => ui.ctx().set_cursor_icon(egui::CursorIcon::Grab),
            None if resp.hovered() => ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair),
            None => {}
        }
        // The change is made to the box's settings: the picture follows through the engine, and a
        // drag is one step of Undo.
        if let (Some(shape), Some((id, mut params))) = (change, hand) {
            let (choice, pts) = VirtualDetector::settings_of(&shape);
            let (kind, points) = (Value::Choice(choice), Value::Weights(pts));
            if params[VirtualDetector::DETECTOR] != kind || params[VirtualDetector::SHAPE] != points {
                params[VirtualDetector::DETECTOR] = kind;
                params[VirtualDetector::SHAPE] = points;
                self.tell(Event::SetBox(file, id.0, params));
                self.tell(Event::PaneChanged { dragging, released });
                released = false;
            }
        }
        if released {
            self.tell(Event::PaneChanged { dragging: false, released: true });
        }
        if !meas.took_right() {
            self.pattern_menu(env, pic, &resp);
        }
    }

    /// The radial and angle profiles of the pattern shown, in `strip`, about the bright disc's
    /// centre: against mrad once the convergence angle is known, else pattern pixels. As under the
    /// FFT, a drag on one chooses the band the other averages over, a double-click goes back to
    /// all of it, and a right-click offers Save CSV…. Pixels left out of the detectors are left
    /// out here too.
    fn draw_profiles(&mut self, env: &Around, pic: &Picture, ui: &egui::Ui, strip: Rect, scan: &Scan) {
        let p = env.pal;
        let k = self.mrad_per_px(env);
        let log = pic.disp.pattern.log;
        let f = &mut *self;
        ui.painter_at(strip).rect_filled(strip, 0.0, p.bg);
        let Some((pat, det, from)) = f.shown_pat.clone() else { return };
        let held = &scan.held;
        let full = [held.det[0] * held.bin, held.det[1] * held.bin];
        // Each pixel of this pattern is this many full pattern pixels across (binned).
        let scale = full[1] as f64 / det[1].max(1) as f64;
        let centre = f.disc.and_then(|d| d.found).map_or([full[1] as f64 / 2.0, full[0] as f64 / 2.0], |d| d.0);
        let mask = [scan.left_out.as_ref(), scan.left_out_full.as_ref()].into_iter().flatten().find(|m| m.len() == det[0] * det[1]).cloned();
        let key = (from, [centre[0].to_bits(), centre[1].to_bits()], mask.as_ref().map_or(0, |m| m.len()));
        if f.prof.as_ref().is_none_or(|(had, _)| *had != key) {
            f.prof = Some((key, Arc::new(profile::polar(&pat, det, scale, centre, mask.as_ref().map(|m| m.as_slice())))));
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
            self.tell(Event::SaveCsv("pattern_profiles", text));
            return;
        }
        // On the pattern's own scale: Log as the pattern pane shows it.
        let height = |q: f64| if log { q.max(0.0).ln_1p() } else { q };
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
    fn early_pattern(&mut self, env: &Around, pic: &Picture, ui: &mut egui::Ui, resp: &egui::Response, rect: Rect) -> bool {
        let (look, map) = (pic.disp.pattern, pic.disp.shown(Slot::Pattern));
        let Some((_, path)) = env.layers.file_on_screen() else { return false };
        let f = &mut *self;
        let Some([y, x, y1, x1]) = f.pick else { return false };
        if y1.saturating_sub(y) * x1.saturating_sub(x) != 1 {
            return false;
        }
        if let Some((at, t)) = &mut f.early_job {
            match t.poll() {
                Poll::Done(r) => {
                    if let Ok((cube, pat)) = r {
                        f.early = Some((*at, cube.det, pat));
                        f.early_cube = Some(cube);
                    }
                    f.early_job = None;
                }
                Poll::Running => ui.ctx().request_repaint_after(std::time::Duration::from_millis(16)),
                Poll::Lost => f.early_job = None,
            }
        }
        if f.early.as_ref().is_none_or(|e| e.0 != [y, x]) && f.early_job.is_none() {
            let had = f.early_cube.clone();
            let t = Task::spawn(crate::repaint(ui.ctx()), move |_| {
                let cube = match had {
                    Some(c) => c,
                    None => Arc::new(fsb_engine::fourd::open(&path)?),
                };
                let pat = cube.pattern(y, x)?;
                Ok((cube, pat))
            });
            f.early_job = Some(([y, x], t));
        }
        let Some((at, det, pat)) = &f.early else { return false };
        let lim = look.limits();
        // Keyed apart from any held data's, which replaces it once read.
        let key = (Some([at[0], at[1], at[0] + 1, at[1] + 1]), PatternFrom::File, look_key(look.log, lim, map));
        if f.tex_for != Some(key) || f.tex.is_none() {
            let (img, hist) = pattern_picture(pat, *det, Spread::Counts { log: look.log }, lim, map);
            f.pat_hist = hist;
            match &mut f.tex {
                Some(t) => t.set(img, egui::TextureOptions::NEAREST),
                None => f.tex = Some(ui.ctx().load_texture("4d pattern", img, egui::TextureOptions::NEAREST)),
            }
            f.tex_for = Some(key);
        }
        f.pz.apply_fit(rect, det[1] as f32, det[0] as f32);
        f.pz.input(ui, resp, rect, false);
        let pz = f.pz;
        let painter = ui.painter_at(rect);
        if let Some(t) = &f.tex {
            let r = Rect::from_min_max(pz.to_screen(rect, Vec2::ZERO), pz.to_screen(rect, Vec2::new(det[1] as f32, det[0] as f32)));
            painter.image(t.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        painter.text(rect.left_top() + Vec2::new(8.0, 30.0), egui::Align2::LEFT_TOP, format!("({}, {})", at[1], at[0]), egui::FontId::proportional(12.0), Color32::WHITE);
        true
    }

    /// The pattern's right-click menu: its contrast, colour map and view, and the convergence angle.
    pub(super) fn pattern_menu(&mut self, env: &Around, pic: &mut Picture, resp: &egui::Response) {
        let config = egui::Popup::context_menu(resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        let mut converge = None;
        config.show(|ui| {
            ui.set_min_width(210.0);
            ui.set_max_width(270.0);
            let p = env.pal;
            ui.label(RichText::new("Contrast").size(11.0).color(p.text3));
            self.pattern_display(env, pic, ui, true, false);
            ui.label(RichText::new("Colour map").size(11.0).color(p.text3));
            let now = pic.disp.pattern.cmap;
            egui::ComboBox::from_id_salt("pattern colour map").selected_text(now.name()).show_ui(ui, |ui| {
                for (group, maps) in fsb_engine::Colormap::grouped(Slot::Pattern.family()) {
                    ui.label(RichText::new(group).size(11.0).color(p.text3));
                    for m in maps {
                        let m = m.with_reversed(now.is_reversed());
                        if ui.selectable_label(m == now, m.name()).clicked() {
                            pic.disp.pattern.cmap = m;
                        }
                    }
                }
            });
            let mut inverted = pic.disp.inverted(Slot::Pattern);
            if ui.checkbox(&mut inverted, "Reverse").changed() {
                pic.disp.toggle_reverse(Slot::Pattern);
            }
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Convergence");
                let mut mrad = FourDUi::convergence(env).unwrap_or(0.0);
                let r = ui.add(egui::DragValue::new(&mut mrad).range(0.0..=100.0).speed(0.1).fixed_decimals(2).suffix(" mrad").update_while_editing(false));
                if r.changed() && mrad > 0.0 {
                    converge = Some(mrad);
                }
            });
            if ui.button("Reset view").clicked() {
                self.pz.fit = true;
                ui.close();
            }
        });
        if let Some(mrad) = converge {
            self.tell(Event::SetConvergence(mrad));
        }
    }

    /// The patterns' display settings, in the Display section and the pattern's right-click menu.
    /// Short, only the histogram with its handles; full, also Normal or Log and gamma; with
    /// `with_map`, the colour map first.
    pub(super) fn pattern_display(&mut self, env: &Around, pic: &mut Picture, ui: &mut egui::Ui, full: bool, with_map: bool) {
        let p = env.pal;
        if with_map {
            crate::picture::cmap_picker::show(ui, &p, &mut pic.picker, &mut pic.disp, Slot::Pattern);
            ui.add_space(4.0);
        }
        if full {
            ui.horizontal(|ui| {
                if ui.selectable_label(!pic.disp.pattern.log, "Normal").clicked() {
                    pic.disp.pattern.log = false;
                }
                if ui.selectable_label(pic.disp.pattern.log, "Log").clicked() {
                    pic.disp.pattern.log = true;
                }
            });
        }
        if !self.pat_hist.is_empty() {
            let l = pic.disp.pattern.limits();
            let strip = crate::picture::display::Strip { map: pic.disp.shown(Slot::Pattern), gamma: l.gamma, value: crate::picture::display::even };
            let id = if pic.disp.pattern.log { "pattern log" } else { "pattern" };
            let e = crate::picture::display::histogram(ui, &p, id, &self.pat_hist, [l.lo, l.hi], Some(strip));
            let t = pic.disp.pattern.limits_mut();
            if e.reset {
                (t.lo, t.hi) = (0.0, 1.0);
            } else if let Some(q) = e.moved {
                (t.lo, t.hi) = (q[0], q[1]);
            }
        }
        if !full {
            return;
        }
        let t = pic.disp.pattern.limits_mut();
        let inverted = if t.hi < t.lo { "  ·  inverted" } else { "" };
        ui.label(RichText::new(format!("Black {:.3}  ·  white {:.3}{inverted}", t.lo, t.hi)).size(11.0).color(p.text3));
        crate::picture::display::gamma_row(ui, &p, &mut t.gamma, 0.1..=3.0);
    }
}

/// How a pattern's values make its automatic range, 0 to 1, before black and white are set.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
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
    // Black to white through the map, as an image is coloured.
    let look = fsb_engine::Look { map, lo: lim.lo, hi: lim.hi, gamma: lim.gamma.max(0.01), mode: fsb_engine::Mode::Plain };
    let mut hist = vec![0u32; PATTERN_BARS];
    let pixels = t
        .iter()
        .map(|x| {
            if x.is_finite() {
                hist[((x.clamp(0.0, 1.0) * PATTERN_BARS as f32) as usize).min(PATTERN_BARS - 1)] += 1;
            }
            let c = look.rgb(*x);
            Color32::from_rgb(c[0], c[1], c[2])
        })
        .collect();
    (egui::ColorImage::new([det[1], det[0]], pixels), hist)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dragging_a_detector_moves_or_reshapes_it() {
        let ring = DetShape::Ring { c: [50.0, 50.0], r0: 10.0, r1: 30.0 };
        // The outer rim goes where the pointer is, the inner one keeps clear of it.
        let (out, part) = dragged(&ring, Part::Outer, [50.0 + 40.0, 50.0]);
        assert_eq!(out, DetShape::Ring { c: [50.0, 50.0], r0: 10.0, r1: 40.0 });
        assert_eq!(part, Part::Outer);
        let (inner, _) = dragged(&ring, Part::Inner, [50.0 + 45.0, 50.0]);
        assert_eq!(inner, DetShape::Ring { c: [50.0, 50.0], r0: 29.5, r1: 30.0 });
        // The whole detector moves by how far the pointer has moved since the last frame.
        let (moved, part) = dragged(&ring, Part::Move([60.0, 60.0]), [63.0, 58.0]);
        assert_eq!(moved, DetShape::Ring { c: [53.0, 48.0], r0: 10.0, r1: 30.0 });
        assert_eq!(part, Part::Move([63.0, 58.0]));
        // A rectangle's corner.
        let rect = DetShape::Region(RegionKind::Rect, vec![[10.0, 10.0], [20.0, 20.0]]);
        let (r, _) = dragged(&rect, Part::Handle(2), [30.0, 40.0]);
        assert_ne!(r, rect);
        // A drawn detector is the settings of a virtual detector, and back.
        for shape in [ring, rect] {
            let (choice, pts) = VirtualDetector::settings_of(&shape);
            assert_eq!(VirtualDetector::drawn(choice, &pts), Some(shape));
        }
    }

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
