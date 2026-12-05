//! The canvas each frame: panning and zooming, dragging boxes and wires, the add menu, and
//! working out what the person did.

use super::*;

impl Canvas {
    /// Draws the graph in `rect`, with the strip of buttons along its top, and says what was done.
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, input: &CanvasInput, rect: Rect) -> CanvasOut {
        let p = *input.pal;
        let mut events = Vec::new();
        ui.allocate_rect(rect, Sense::hover());
        if self.small_file != input.file {
            self.small.clear();
            self.small_file = input.file;
        }
        self.small.retain(|o, _| input.graph.node(o.node).is_some());
        let (strip, area) = (Rect::from_min_size(rect.min, vec2(rect.width(), STRIP_H)), Rect::from_min_max(rect.min + vec2(0.0, STRIP_H), rect.max));
        ui.painter().rect_filled(area, 0.0, p.bgv);
        ui.painter().rect_filled(strip, 0.0, p.bg3);
        ui.painter().line_segment([strip.left_bottom(), strip.right_bottom()], Stroke::new(1.0, p.line));
        self.seen = Some((area, super::super::frame_nr(ui.ctx())));

        let mut strip_ui = ui.new_child(egui::UiBuilder::new().max_rect(strip.shrink2(vec2(6.0, 0.0))).layout(egui::Layout::left_to_right(egui::Align::Center)));
        let add = strip_ui.small_button("Add");
        let tidy = strip_ui.small_button("Tidy");
        let fit = strip_ui.small_button("Fit");
        if tidy.clicked() {
            events.push(CanvasEvent::Tidy);
        }
        if let Some(open) = input.window {
            let window = strip_ui.small_button(if open { "Dock" } else { "Window" });
            if window.clicked() {
                events.push(CanvasEvent::Window);
            }
        }
        if add.clicked() {
            self.strip = AddMenu { fresh: true, ..Default::default() };
        }
        if let Some((what, at)) = &self.notice {
            if ui.input(|i| i.time) - at < 5.0 {
                ui.painter().text(strip.right_center() - vec2(8.0, 0.0), egui::Align2::RIGHT_CENTER, what, egui::FontId::proportional(PORT_FONT), p.warn);
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(500));
            } else {
                self.notice = None;
            }
        }

        let view = self.views.entry(input.file).or_default();
        if fit.clicked() {
            view.fit_wanted = 3;
        }
        view.order.retain(|id| input.graph.node(*id).is_some());
        for n in input.graph.nodes() {
            if !view.order.contains(&n.id) {
                view.order.push(n.id);
            }
        }
        if view.fit_wanted > 0 && area.width() > 10.0 {
            view.fit_wanted -= 1;
            ui.ctx().request_repaint();
            let all = self.place(input).iter().fold(Rect::NOTHING, |all, b| all.union(b.rect));
            if all.is_finite() {
                self.views.entry(input.file).or_default().to_global = fit_to(all, area);
            }
        }
        let view = self.views.entry(input.file).or_default();

        // A layer of its own, which egui draws through the pan and zoom: a plain drag pans, and
        // so do the middle button and the wheel's zoom.
        let layer = egui::LayerId::new(ui.layer_id().order, ui.scope_id().with(("graph canvas", input.file)));
        ui.ctx().set_sublayer(ui.layer_id(), layer);
        let mut cui = ui.new_child(egui::UiBuilder::new().layer_id(layer).max_rect(Rect::EVERYTHING));
        // What is dragged, clicked and zoomed on is the canvas's area alone, not the strip over it.
        // Its clip, in the layer's own coordinates, first: the background is cut to it.
        cui.set_clip_rect(view.to_global.inverse() * area.intersect(ui.clip_rect()));
        let mut bg = cui.interact(view.to_global.inverse() * area, ui.scope_id().with(("graph canvas background", input.file)), Sense::click_and_drag());
        use egui::containers::DragPanButtons;
        // Shift and a drag on empty canvas draws a rectangle round boxes, and does not pan.
        let band_begins = bg.drag_started_by(egui::PointerButton::Primary) && cui.input(|i| i.modifiers.shift);
        let held_view = view.to_global;
        egui::Scene::new().zoom_range(0.1..=2.0).scroll_zooms(true).drag_pan_buttons(DragPanButtons::PRIMARY | DragPanButtons::MIDDLE).register_pan_and_zoom(&cui, &mut bg, &mut view.to_global);
        if band_begins || self.band.is_some() {
            view.to_global = held_view;
        }
        let to_global = view.to_global;
        let from_global = to_global.inverse();
        if band_begins {
            self.band = cui.input(|i| i.pointer.press_origin()).map(|q| (from_global * q, from_global * q));
        }
        if let Some(b) = self.band.as_mut() {
            if let Some(q) = cui.input(|i| i.pointer.latest_pos()) {
                b.1 = from_global * q;
            }
        }
        let viewport = from_global * area;
        cui.set_clip_rect(from_global * area.intersect(ui.clip_rect()));
        cui.expand_to_include_rect(viewport);
        ui.ctx().set_transform_layer(layer, to_global);
        if bg.double_clicked() {
            view.fit_wanted = 1;
        }
        let painter = cui.painter().clone();
        let base = ui.scope_id().with(("graph canvas", input.file));
        let order = view.order.clone();

        // The boxes' bodies: clicked, or dragged to another place.
        let placed = self.place(input);
        let at = |id: BoxId| placed.iter().find(|b| b.node.id == id);
        let mut raise = None;
        let mut bodies: HashMap<BoxId, Response> = HashMap::new();
        for id in &order {
            let Some(b) = at(*id) else { continue };
            if !viewport.expand(60.0).intersects(b.rect) {
                continue;
            }
            let resp = cui.interact(b.rect, base.with(("box", id.0)), Sense::click_and_drag());
            if resp.drag_started_by(egui::PointerButton::Primary) {
                self.moving = Some((*id, b.node.pos));
                // A box among several selected takes the others with it.
                let together = input.selected.iter().chain(input.also).any(|s| s == id) && input.selected.len() + input.also.len() > 1;
                self.moving_with = if together { input.selected.iter().chain(input.also).filter(|s| *s != id).filter_map(|s| at(*s).map(|o| (*s, o.node.pos))).collect() } else { Vec::new() };
                raise = Some(*id);
            }
            if resp.dragged_by(egui::PointerButton::Primary) {
                let d = resp.drag_delta();
                if let Some(m) = self.moving.as_mut().filter(|m| m.0 == *id) {
                    m.1 = [m.1[0] + d.x, m.1[1] + d.y];
                    if self.moving_with.is_empty() {
                        events.push(CanvasEvent::Moved(*id, m.1));
                    } else {
                        let mut all = vec![(*id, m.1)];
                        for w in self.moving_with.iter_mut() {
                            w.1 = [w.1[0] + d.x, w.1[1] + d.y];
                            all.push(*w);
                        }
                        events.push(CanvasEvent::MovedAll(all));
                    }
                }
            }
            if resp.drag_stopped() && self.moving.is_some_and(|m| m.0 == *id) {
                self.moving = None;
                self.moving_with.clear();
                if let Some((to, place)) = self.drop_on.take() {
                    events.push(CanvasEvent::PutOn(*id, to, place));
                }
            }
            if resp.clicked() {
                events.push(clicked_box(cui.input(|i| i.modifiers), *id));
                raise = Some(*id);
            }
            bodies.insert(*id, resp);
        }
        // Where they are drawn: a box just dragged is where the pointer has it now.
        let placed = self.place(input);
        let at = |id: BoxId| placed.iter().find(|b| b.node.id == id);

        // A rectangle let go: the boxes it touches, the one on top last.
        if bg.drag_stopped() {
            if let Some((a, z)) = self.band.take() {
                let sweep = Rect::from_two_pos(a, z);
                let touched: Vec<BoxId> = order.iter().copied().filter(|id| at(*id).is_some_and(|b| b.rect.intersects(sweep))).collect();
                if !touched.is_empty() {
                    events.push(CanvasEvent::Boxes(touched));
                }
            }
        }

        // The wires, and which of them is under the pointer.
        let broken: HashSet<usize> = input.graph.broken(input.shapes).into_iter().collect();
        let views = wire_views(&placed, input);
        let (global_pointer, released, escape, delete) = ui.ctx().input(|i| (i.pointer.latest_pos(), i.pointer.any_released(), i.key_pressed(egui::Key::Escape), i.key_pressed(egui::Key::Delete)));
        let pointer = global_pointer.map(|q| from_global * q);
        self.reason = None;
        if escape && self.hand.is_some() {
            self.hand = None;
        }
        let near = NEAR / to_global.scaling.max(0.2);
        let hovered = pointer.filter(|_| bg.hovered() && self.hand.is_none() && self.moving.is_none()).and_then(|p| views.iter().enumerate().map(|(i, w)| (i, distance_to_wire(w.a, w.b, p))).filter(|(_, d)| *d < near).min_by(|x, y| x.1.total_cmp(&y.1)).map(|(i, _)| i));
        if bg.clicked() {
            self.wire = hovered.map(|i| (views[i].to, views[i].place));
        }
        if bg.secondary_clicked() {
            match (hovered, pointer.zip(global_pointer)) {
                (Some(i), _) => events.push(CanvasEvent::Disconnect(views[i].to, views[i].place)),
                (None, Some((p, g))) => self.menu = Some(AddMenu { screen: g, at: [p.x, p.y], from: None, search: String::new(), fresh: true }),
                _ => {}
            }
        }
        // A box with no wires being dragged over a wire it can go in: the wire lights up.
        let target = match (self.moving, pointer) {
            (Some((id, _)), Some(p)) if self.moving_with.is_empty() => views.iter().enumerate().filter(|(_, w)| !w.dead && goes_in_wire(input.graph, id, w.kind)).map(|(i, w)| (i, distance_to_wire(w.a, w.b, p))).filter(|(_, d)| *d < near).min_by(|x, y| x.1.total_cmp(&y.1)).map(|(i, _)| i),
            _ => None,
        };
        self.drop_on = target.map(|i| (views[i].to, views[i].place));
        if self.wire.is_some_and(|w| !views.iter().any(|v| (v.to, v.place) == w)) {
            self.wire = None;
        }
        let held = match &self.hand {
            Some(Hand::Held { was, place, .. }) => Some((*was, *place)),
            _ => None,
        };

        // Where a wire in hand would land.
        let aim = match (&self.hand, pointer) {
            (Some(hand), Some(p)) => aim_at(hand, &placed, &order, input.graph, p),
            _ => None,
        };

        // Wires first, under the boxes.
        for (i, w) in views.iter().enumerate() {
            if held == Some((w.to, w.place)) {
                continue;
            }
            let selected = self.wire == Some((w.to, w.place));
            let lit = [w.from.node, w.to.node].iter().any(|n| input.selected.contains(n) || input.also.contains(n));
            let (colour, width) = if w.dead { (p.warn, 2.0) } else { (p.kind(w.kind), 2.0) };
            let (colour, width) = if selected || target == Some(i) { (p.text, 3.5) } else if hovered == Some(i) { (colour, 4.0) } else { (colour, if lit { width + 1.0 } else { width }) };
            draw_wire(&painter, w.a, w.b, Stroke::new(width, colour), w.dead);
        }

        // The boxes' pictures made into textures, for those in view.
        for id in &order {
            let Some(look) = input.looks.get(id).filter(|_| at(*id).is_some_and(|b| b.size != 0 && viewport.expand(60.0).intersects(b.rect))) else { continue };
            if let Some(h) = self.small.get_mut(&look.out).filter(|h| h.tex.as_ref().is_none_or(|t| h.colour.is_none() && t.0 != input.map)) {
                let made = match &h.colour {
                    Some(c) => egui::ColorImage::from_rgba_unmultiplied([c.w, c.h], &c.px),
                    None => colour(&h.image, input.map),
                };
                h.tex = Some((input.map, ui.ctx().load_texture(format!("graph small {}:{}", look.out.node.0, look.out.output), made, egui::TextureOptions::LINEAR)));
            }
        }

        // The boxes.
        let mut gestures = Gestures::default();
        for id in &order {
            let Some(b) = at(*id) else { continue };
            if !viewport.expand(60.0).intersects(b.rect) {
                continue;
            }
            self.draw_box(&cui, &painter, input, b, base, bodies.get(id), to_global, aim.as_ref(), &broken, &mut gestures, &mut events);
        }
        if let Some(id) = raise {
            let view = self.views.entry(input.file).or_default();
            view.order.retain(|x| *x != id);
            view.order.push(id);
        }
        if events.iter().any(|e| matches!(e, CanvasEvent::Box(_) | CanvasEvent::Output(_) | CanvasEvent::SecondBox(_) | CanvasEvent::SecondOutput(_))) {
            self.wire = None;
        }
        if gestures.start.is_some() {
            self.hand = gestures.start;
            self.wire = None;
        }

        // The wire in hand: red with the reason beside the pointer where it would be refused.
        if let (Some(hand), Some(hp)) = (self.hand.clone(), pointer) {
            let fixed = match &hand {
                Hand::FromOut { from, .. } | Hand::Held { from, .. } => at(from.node).map(|b| b.leaves_at(from).0),
                Hand::FromIn { to } => at(to.node).map(|b| b.input_at(b.row_of(*to, input.graph.wires_into(*to).len()).unwrap_or(0))),
            };
            let refused = aim.as_ref().and_then(|a| a.verdict.clone()).and_then(|v| v.err());
            if let Some(q) = fixed {
                let (a, z) = if matches!(hand, Hand::FromIn { .. }) { (hp, q) } else { (q, hp) };
                draw_wire(&painter, a, z, Stroke::new(2.5, if refused.is_some() { p.err } else { p.text }), false);
            }
            if let Some(why) = refused.map(|r| r.reason()) {
                let g = painter.layout_no_wrap(why.clone(), egui::FontId::proportional(12.0), Color32::WHITE);
                let corner = hp + vec2(14.0, 14.0);
                painter.rect_filled(Rect::from_min_size(corner, g.size()).expand(4.0), 3.0, p.err.gamma_multiply(0.85));
                painter.galley(corner, g, Color32::WHITE);
                self.reason = Some(why);
            }
            ui.ctx().request_repaint();
            if released {
                self.hand = None;
                let inside = global_pointer.is_some_and(|q| area.contains(q));
                events.extend(let_go(&hand, aim.as_ref(), &placed, inside, input.graph));
                // A new wire let go on empty canvas: the menu of boxes that take it.
                if let (Hand::FromOut { from, kind }, None, Some(g), true) = (&hand, &aim, global_pointer, inside) {
                    self.menu = Some(AddMenu { screen: g, at: [hp.x, hp.y], from: Some((from.clone(), *kind)), search: String::new(), fresh: true });
                }
            }
        } else if released {
            self.hand = None;
        }

        // The wire a menu was opened with stays drawn to where it was let go.
        if let Some(AddMenu { at, from: Some((from, _)), .. }) = &self.menu {
            if let Some(b) = at_box(&placed, from.node) {
                draw_wire(&painter, b.leaves_at(from).0, pos2(at[0], at[1]), Stroke::new(2.5, p.text), false);
            }
        }

        // Delete: the wire clicked, else the boxes selected. The pointer is on the canvas, and no
        // text is being typed.
        if delete && self.hand.is_none() && self.menu.is_none() && global_pointer.is_some_and(|q| area.contains(q)) && !ui.ctx().text_edit_focused() {
            match self.wire.take() {
                Some((to, place)) => events.push(CanvasEvent::Disconnect(to, place)),
                None => events.extend(input.selected.iter().chain(input.also).filter(|id| input.graph.node(**id).is_some_and(|n| matches!(n.what, What::Box(_)))).map(|id| CanvasEvent::Delete(*id))),
            }
        }

        // Ctrl+C, Ctrl+V and Ctrl+D, when the pointer is on the canvas and no text is being typed.
        if self.hand.is_none() && self.menu.is_none() && global_pointer.is_some_and(|q| area.contains(q)) && !ui.ctx().text_edit_focused() {
            let (copy, paste, duplicate) = ui.ctx().input(|i| {
                let with_command = |k: egui::Key| i.events.iter().any(|e| matches!(e, egui::Event::Key { key, pressed: true, modifiers, .. } if *key == k && modifiers.command));
                (i.events.iter().any(|e| matches!(e, egui::Event::Copy)) || with_command(egui::Key::C), i.events.iter().any(|e| matches!(e, egui::Event::Paste(_))) || with_command(egui::Key::V), with_command(egui::Key::D))
            });
            if copy {
                events.push(CanvasEvent::Copy);
            }
            if paste {
                events.push(CanvasEvent::Paste(pointer.map(|q| [q.x, q.y])));
            }
            if duplicate {
                events.push(CanvasEvent::Duplicate);
            }
        }

        // The rectangle being dragged.
        if let Some((a, z)) = self.band {
            let sweep = Rect::from_two_pos(a, z);
            painter.rect_filled(sweep, 0.0, p.accent.gamma_multiply(0.12));
            painter.rect_stroke(sweep, 0.0, Stroke::new(1.0 / to_global.scaling.max(0.1), p.accent), StrokeKind::Inside);
            ui.ctx().request_repaint();
        }

        // Boxes opened out: where the caller draws their settings, and how far the boxes under one
        // have to move for the height they came to.
        let opened: Vec<Opened> = order
            .iter()
            .filter_map(|id| at(*id).filter(|b| b.open && viewport.expand(60.0).intersects(b.rect)))
            .map(|b| Opened { id: b.node.id, space: Rect::from_min_size(pos2(b.rect.left() + 8.0, b.rect.top() + box_size(1, b.slots.len(), b.outputs.len())[1]), vec2(BOX_W - 16.0, 2000.0)), clip: cui.clip_rect(), layer })
            .collect();
        let view = self.views.entry(input.file).or_default();
        view.heights.retain(|id, _| input.graph.node(*id).is_some());
        view.applied.retain(|id, _| input.graph.node(*id).is_some());
        for n in input.graph.nodes() {
            let target = if n.size == OPEN { view.heights.get(&n.id).copied().unwrap_or(0.0) } else { 0.0 };
            let was = view.applied.get(&n.id).copied().unwrap_or(0.0);
            if (target - was).abs() > 0.5 {
                view.applied.insert(n.id, target);
                events.push(CanvasEvent::Grew(n.id, target - was));
                ui.ctx().request_repaint();
            }
        }
        // A tile from the browser is over the canvas: the edge lights, and a box's place shows.
        if let Some((at, frame)) = self.dropping.filter(|d| d.1 + 1 >= super::super::frame_nr(ui.ctx()) && area.contains(d.0)) {
            let _ = frame;
            let scale = self.views.get(&input.file).map_or(1.0, |v| v.to_global.scaling);
            ui.painter().rect_stroke(area, 0.0, Stroke::new(2.0, p.accent), egui::StrokeKind::Inside);
            ui.painter().rect_filled(Rect::from_min_size(at, vec2(BOX_W, TITLE_H) * scale), 4.0, p.accent.gamma_multiply(0.5));
        }
        CanvasOut { events, opened, add: Some(add) }
    }
}
