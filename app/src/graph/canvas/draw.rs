//! Drawing one box, its ports and its picture, and the wires between boxes.

use super::*;

/// The dots of a box's inputs: one for each, wired or not, and for an input that takes many wires
/// one for each wire and a free one after them.
pub(super) fn input_slots(graph: &Graph, node: BoxId, inputs: &[InputDef]) -> Vec<Slot> {
    let mut slots = Vec::new();
    for (def, input) in inputs.iter().enumerate() {
        let wires = graph.wires_into(InRef { node, input: input.key }).len();
        let count = if input.many { wires + 1 } else { wires.max(1) };
        slots.extend((0..count).map(|place| Slot { def, place, wired: place < wires }));
    }
    slots
}

/// The curve of a wire between two points: it leaves and arrives level.
pub(super) fn curve(a: Pos2, b: Pos2) -> [Pos2; 4] {
    let dx = ((b.x - a.x).abs() * 0.5).max(40.0);
    [a, a + vec2(dx, 0.0), b - vec2(dx, 0.0), b]
}

pub(super) fn curve_at(c: &[Pos2; 4], t: f32) -> Pos2 {
    let u = 1.0 - t;
    (c[0].to_vec2() * (u * u * u) + c[1].to_vec2() * (3.0 * u * u * t) + c[2].to_vec2() * (3.0 * u * t * t) + c[3].to_vec2() * (t * t * t)).to_pos2()
}

/// A wire, whole or dashed.
pub(super) fn draw_wire(painter: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke, dashed: bool) {
    if dashed {
        let c = curve(a, b);
        let points: Vec<Pos2> = (0..=24).map(|i| curve_at(&c, i as f32 / 24.0)).collect();
        painter.extend(egui::Shape::dashed_line(&points, stroke, 6.0, 4.0));
    } else {
        painter.add(egui::epaint::CubicBezierShape::from_points_stroke(curve(a, b), false, Color32::TRANSPARENT, stroke));
    }
}

/// A small picture coloured as the main picture would be: the image's colour map, or the signed
/// map of an output that is centred on zero; limits at the 0.5 and 99.5 per cent points of the
/// picture itself.
pub(super) fn colour(i: &Image, map: Colormap) -> egui::ColorImage {
    let plane = i.frame(0);
    let mut v: Vec<f32> = plane.data.iter().copied().filter(|x| x.is_finite()).collect();
    v.sort_by(|a, b| a.total_cmp(b));
    let (lo, hi) = (fsb_engine::contrast::percentile(&v, 0.5), fsb_engine::contrast::percentile(&v, 99.5));
    let look = match i.values.look {
        Shading::Image => Look::plain(map, lo, hi),
        Shading::Signed(signed) => Look { map: signed, lo: -lo.abs().max(hi.abs()), hi: lo.abs().max(hi.abs()), gamma: 1.0, mode: Mode::Diverging },
    };
    let mut rgba = vec![0u8; plane.w * plane.h * 4];
    look.rgba_into(&plane.data, &mut rgba);
    egui::ColorImage::from_rgba_unmultiplied([plane.w, plane.h], &rgba)
}

impl Canvas {
    /// One box: its frame, title with the arrow, eye and ×, its inputs and outputs, and the
    /// reason it can't run, or that an input has no wire, where its picture goes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_box(&self, cui: &egui::Ui, painter: &egui::Painter, input: &CanvasInput, b: &Placed, base: egui::Id, body: Option<&Response>, to_global: TSTransform, aim: Option<&Aim>, broken: &HashSet<usize>, gest: &mut Gestures, events: &mut Vec<CanvasEvent>) {
        let p = *input.pal;
        let (n, r) = (b.node, b.rect);
        let id = n.id;
        let title = Rect::from_min_size(r.min, vec2(BOX_W, TITLE_H));
        let round = 5;
        let selected = input.selected.contains(&id);
        painter.rect_filled(r, round, p.bg2);
        let bar = if b.size == 0 { CornerRadius::same(round) } else { CornerRadius { nw: round, ne: round, sw: 0, se: 0 } };
        painter.rect_filled(title, bar, p.bg3);
        let edge = if selected {
            Stroke::new(2.5, p.accent)
        } else if input.also.contains(&id) {
            Stroke::new(1.5, p.accent)
        } else if input.second.is_some_and(|o| o.node == id) || input.more.iter().any(|o| o.node == id) {
            Stroke::new(2.0, p.accent.gamma_multiply(0.6))
        } else if body.is_some_and(|r| r.hovered()) {
            Stroke::new(1.0, p.text3)
        } else {
            Stroke::new(1.0, p.line2)
        };
        painter.rect_stroke(r, round, edge, StrokeKind::Outside);

        // A thin bar along the foot of the title while the box is being worked out: how far, or
        // a stretch that runs along when that isn't known.
        if let Some(f) = input.looks.get(&id).and_then(|l| l.working) {
            let track = Rect::from_min_max(pos2(r.left() + 4.0, title.bottom() - 3.0), pos2(r.right() - 4.0, title.bottom()));
            painter.rect_filled(track, 0.0, p.line2);
            let width = track.width();
            let (a, z) = if f > 0.0 { (0.0, f.min(1.0)) } else { let t = (cui.input(|i| i.time) as f32 * 0.8).fract(); ((t - 0.25).max(0.0), t) };
            painter.rect_filled(Rect::from_min_max(pos2(track.left() + width * a, track.top()), pos2(track.left() + width * z, track.bottom())), 0.0, p.accent);
            cui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
        }

        // The arrow that steps a box between its title only and its picture.
        let arrow = Rect::from_center_size(pos2(r.left() + 13.0, title.center().y), vec2(20.0, 20.0));
        let step = cui.interact(arrow, base.with(("size", id.0)), Sense::click());
        // Title only, then with its picture, then opened out with its settings (the file's box has none).
        let most = if matches!(n.what, What::File(_)) { 1 } else { OPEN };
        if step.clicked() {
            events.push(CanvasEvent::Size(id, if n.size >= most { 0 } else { n.size + 1 }));
        }
        let c = arrow.center();
        let points = if b.size == 0 {
            vec![c + vec2(-3.0, -5.0), c + vec2(4.0, 0.0), c + vec2(-3.0, 5.0)]
        } else if b.open {
            vec![c + vec2(-5.0, 3.0), c + vec2(5.0, 3.0), c + vec2(0.0, -4.0)]
        } else {
            vec![c + vec2(-5.0, -3.0), c + vec2(5.0, -3.0), c + vec2(0.0, 4.0)]
        };
        painter.add(egui::Shape::convex_polygon(points, if step.hovered() { p.text } else { p.text2 }, Stroke::NONE));

        // The eye, on a box with a main input, and the ×, on every box but the file's own.
        let is_file = matches!(n.what, What::File(_));
        let has_eye = input.graph.main_in(id).is_some();
        let has_delete = !matches!(n.what, What::File(FileSpec::Follow));
        let mut right = r.right() - 4.0;
        if has_delete {
            let del = Rect::from_center_size(pos2(right - 9.0, title.center().y), vec2(18.0, 18.0));
            let del_r = cui.interact(del, base.with(("delete", id.0)), Sense::click()).on_hover_text("Delete");
            if del_r.hovered() {
                painter.rect_filled(del, 3.0, p.line2);
            }
            painter.text(del.center(), egui::Align2::CENTER_CENTER, "×", egui::FontId::proportional(14.0), if del_r.hovered() { p.text } else { p.text2 });
            if del_r.clicked() {
                events.push(CanvasEvent::Delete(id));
            }
            right = del.left() - 2.0;
        }
        if has_eye {
            let eye = Rect::from_center_size(pos2(right - 11.0, title.center().y), vec2(22.0, 20.0));
            let eye_r = cui.interact(eye, base.with(("eye", id.0)), Sense::click()).on_hover_text(if n.on { "Hide" } else { "Show" });
            draw_eye(painter, eye.center(), n.on, if eye_r.hovered() { p.text } else if n.on { p.text2 } else { p.text3 });
            if eye_r.clicked() {
                events.push(CanvasEvent::Switch(id, !n.on));
            }
            right = eye.left() - 2.0;
        }
        let name = match &n.what {
            What::Box(def) => def.name().to_string(),
            What::File(FileSpec::Follow) => short_name(input.file_name),
            What::File(FileSpec::Fixed(_)) if !gives_outputs(input, id) => FILE_NOT_FOUND.to_string(),
            What::File(FileSpec::Fixed(f)) => short_name(&f.path.file_name().map_or_else(String::new, |s| s.to_string_lossy().into_owned())),
        };
        let name = match (is_file, (input.summary)(id)) {
            (true, s) if !s.is_empty() => format!("{name} · {s}"),
            _ => name,
        };
        // A second file's box has a small lock: it stays on its file.
        let locked = matches!(n.what, What::File(FileSpec::Fixed(_)));
        let name_x = if locked { r.left() + 38.0 } else { r.left() + 26.0 };
        if locked {
            let c = pos2(r.left() + 31.0, title.center().y + 1.0);
            let lock = if n.on { p.text2 } else { p.text3 };
            painter.rect_filled(Rect::from_center_size(c + vec2(0.0, 2.0), vec2(8.0, 6.0)), 1.0, lock);
            painter.add(egui::Shape::line(vec![c + vec2(-2.5, -0.5), c + vec2(-2.5, -3.0), c + vec2(2.5, -3.0), c + vec2(2.5, -0.5)], Stroke::new(1.3, lock)));
        }
        let text_rect = Rect::from_min_max(pos2(name_x, title.top()), pos2(right, title.bottom()));
        painter.with_clip_rect(text_rect.intersect(cui.clip_rect())).text(pos2(name_x, title.center().y), egui::Align2::LEFT_CENTER, name, egui::FontId::proportional(TITLE_FONT), if n.on { p.text } else { p.text3 });
        if let (Some(resp), What::File(FileSpec::Fixed(f))) = (body, &n.what) {
            if resp.hovered() && cui.input(|i| i.pointer.latest_pos()).is_some_and(|q| title.contains(screen_back(to_global, q))) {
                resp.clone().on_hover_text(f.path.to_string_lossy());
            }
        }
        if let Some(resp) = body {
            resp.context_menu(|ui| {
                if ui.add_enabled(n.size > 0, egui::Button::new("Smaller")).clicked() {
                    events.push(CanvasEvent::Size(id, n.size - 1));
                    ui.close();
                }
                if ui.add_enabled(n.size < most, egui::Button::new("Larger")).clicked() {
                    events.push(CanvasEvent::Size(id, n.size + 1));
                    ui.close();
                }
                let lost = match &n.what {
                    What::File(FileSpec::Fixed(_)) => !gives_outputs(input, id),
                    What::Box(def) => def.as_filter().is_some_and(|f| f.file_lost()),
                    _ => false,
                };
                if lost && ui.button("Find file…").clicked() {
                    events.push(CanvasEvent::FindFile(id));
                    ui.close();
                }
                if input.second.is_some() && ui.button("Add Compare").clicked() {
                    events.push(CanvasEvent::AddCompare);
                    ui.close();
                }
            });
        }
        if let Some(resp) = body.filter(|_| !is_file) {
            if resp.hovered() && cui.input(|i| i.pointer.latest_pos()).is_some_and(|q| title.contains(screen_back(to_global, q))) {
                let summary = (input.summary)(id);
                if !summary.is_empty() {
                    resp.clone().on_hover_text(summary);
                }
            }
        }

        // Inputs down the left, outputs down the right. Boxes showing their title only have the
        // first of each, as a dot on their edge.
        let font = egui::FontId::proportional(PORT_FONT);
        let shown_rows = |count: usize| if b.size == 0 { count.min(1) } else { count };
        // What the box is wired to: an input that has no wire, or only wires from outputs that
        // are not there, is not wired. A channel the file lacks is said by its name.
        let mut unwired: Option<String> = None;
        for port in &b.inputs {
            let to = InRef { node: id, input: port.key };
            let wires: Vec<(usize, &fsb_engine::graph::Wire)> = input.graph.wires().iter().enumerate().filter(|(_, w)| w.to == to).collect();
            if port.optional || wires.iter().any(|(i, _)| !broken.contains(i)) {
                continue;
            }
            let lacked = wires.iter().find(|(_, w)| input.graph.node(w.from.node).is_some_and(|n| matches!(n.what, What::File(_))));
            let gone = lacked.is_some_and(|(_, w)| input.graph.node(w.from.node).is_some_and(|n| matches!(n.what, What::File(FileSpec::Fixed(_)))) && !gives_outputs(input, w.from.node));
            unwired.get_or_insert_with(|| if gone { format!("Not wired: {FILE_NOT_FOUND}") } else { lacked.map_or("Not wired".to_string(), |(_, w)| format!("{}: not in this file", w.from.output)) });
        }
        let aimed_in = |row: usize| aim.filter(|a| a.node == id && a.over == Some(Over::In(row)));
        let aimed_out = |row: usize| aim.filter(|a| a.node == id && a.over == Some(Over::Out(row)));
        let aimed_fill = |a: &Aim| if matches!(a.verdict, Some(Err(_))) { p.err } else { p.text };
        for (row, slot) in b.slots.iter().enumerate() {
            let port = &b.inputs[slot.def];
            if row >= shown_rows(b.slots.len()) {
                continue;
            }
            let (to, at) = (b.in_ref(row), b.input_at(row));
            let in_hand = matches!(&self.hand, Some(Hand::Held { was, place, .. }) if *was == to && *place == slot.place);
            let wired = slot.wired && !in_hand;
            // The dot and the name beside it; on a box showing its title only, just the dot, so that the
            // title can still be dragged and its arrow clicked.
            let hit = if b.size == 0 { Rect::from_min_max(pos2(at.x - 9.0, at.y - 9.0), pos2(at.x + 3.0, at.y + 9.0)) } else { Rect::from_min_max(pos2(at.x - 10.0, at.y - ROW_H * 0.5), pos2(at.x + BOX_W * 0.45, at.y + ROW_H * 0.5)) };
            let resp = cui.interact(hit, base.with(("in", id.0, row)), Sense::click_and_drag());
            if resp.drag_started_by(egui::PointerButton::Primary) {
                let wire = input.graph.wires_into(to).get(slot.place).copied().filter(|_| slot.wired);
                gest.start = Some(match wire {
                    // Pull a wire off its input: it is in hand again, from where it started.
                    Some(w) => Hand::Held { from: w.from.clone(), kind: input.shapes.iter().find(|s| s.0 == w.from).map_or(port.kind, |s| s.2.kind()), was: to, place: slot.place },
                    None => Hand::FromIn { to },
                });
            }
            if resp.clicked() {
                events.push(clicked_box(cui.input(|i| i.modifiers), id));
            }
            if resp.secondary_clicked() && slot.wired {
                events.push(CanvasEvent::Disconnect(to, slot.place));
            }
            let aimed = aimed_in(row);
            let fill = if let Some(a) = aimed { aimed_fill(a) } else if wired { p.kind(port.kind) } else { p.bg2 };
            painter.circle(at, if aimed.is_some() || resp.hovered() { 6.0 } else { 4.5 }, fill, Stroke::new(1.5, p.kind(port.kind)));
            if b.size != 0 && (slot.place == 0 || !port.many) {
                painter.text(at + vec2(9.0, 0.0), egui::Align2::LEFT_CENTER, port.name, font.clone(), p.text);
            }
        }
        for (row, (out, def, shape)) in b.outputs.iter().map(|o| (&o.0, &o.1, &o.2)).enumerate().take(shown_rows(b.outputs.len())) {
            let at = b.output_at(row);
            let hit = if b.size == 0 { Rect::from_center_size(at, vec2(18.0, 18.0)) } else { Rect::from_min_max(pos2(at.x - BOX_W * 0.5, at.y - ROW_H * 0.5), pos2(at.x + 10.0, at.y + ROW_H * 0.5)) };
            let resp = cui.interact(hit, base.with(("out", id.0, row)), Sense::click_and_drag());
            if resp.clicked() {
                let keys = cui.input(|i| i.modifiers);
                events.push(if keys.command { CanvasEvent::SecondOutput(out.clone()) } else if keys.shift { CanvasEvent::AddBox(out.node) } else { CanvasEvent::Output(out.clone()) });
            }
            if resp.drag_started_by(egui::PointerButton::Primary) {
                gest.start = Some(Hand::FromOut { from: out.clone(), kind: shape.kind() });
            }
            if resp.secondary_clicked() {
                events.push(CanvasEvent::DisconnectOutput(out.clone()));
            }
            let wired = input.graph.wires().iter().any(|w| w.from == *out);
            let kind = shape.kind();
            let aimed = aimed_out(row);
            painter.circle(at, if aimed.is_some() || resp.hovered() { 6.0 } else { 4.5 }, if let Some(a) = aimed { aimed_fill(a) } else if wired { p.kind(kind) } else { p.bg2 }, Stroke::new(1.5, p.kind(kind)));
            // A series of frames has a second ring.
            if matches!(shape, Shape::Image { frames, .. } if *frames > 1) {
                painter.circle_stroke(at, 7.5, Stroke::new(1.0, p.kind(kind)));
            }
            if b.size != 0 {
                let lit = input.shown == Some(out);
                painter.text(at - vec2(9.0, 0.0), egui::Align2::RIGHT_CENTER, &def.name, font.clone(), if lit { p.accent } else if resp.hovered() { p.text } else { p.text2 });
            }
        }

        // Where its picture goes: why it could not run, or that something is not wired.
        if b.size != 0 {
            let rows = b.slots.len().max(b.outputs.len()) as f32;
            let area = Rect::from_min_size(pos2(r.left() + 6.0, r.top() + TITLE_H + rows * ROW_H + 6.0), vec2(BOX_W - 12.0, PICTURE_H));
            painter.rect_filled(area, 3.0, p.bgv);
            let clip = painter.with_clip_rect(area.intersect(cui.clip_rect()));
            if let Some(e) = input.errors.get(&id.0) {
                let g = painter.layout(e.clone(), egui::FontId::proportional(PORT_FONT), p.err, area.width() - 8.0);
                clip.galley(area.min + vec2(4.0, 4.0), g, p.err);
            } else if let Some(message) = unwired {
                clip.text(area.center(), egui::Align2::CENTER_CENTER, message, egui::FontId::proportional(PORT_FONT), p.warn);
            } else if let Some(look) = input.looks.get(&id) {
                let held = self.small.get(&look.out);
                if let Some((tex, held)) = held.and_then(|h| Some((&h.tex.as_ref()?.1, h))) {
                    let size = tex.size_vec2();
                    let fit = (area.width() / size.x).min(area.height() / size.y);
                    // Dimmed when it is of an older result, or is the input of a box not yet run.
                    let tint = if held.name != look.name || look.not_run || look.waiting { Color32::from_gray(110) } else { Color32::WHITE };
                    clip.image(tex.id(), Rect::from_center_size(area.center(), size * fit), Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), tint);
                }
                if look.not_run || look.waiting {
                    clip.text(area.center(), egui::Align2::CENTER_CENTER, if look.waiting { "Waiting" } else { "Not run" }, egui::FontId::proportional(PORT_FONT), p.text);
                }
            }
        }
    }
}
