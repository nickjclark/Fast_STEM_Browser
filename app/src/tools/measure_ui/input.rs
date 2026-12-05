//! Mouse and keys while measuring: drawing a new measurement, dragging ends, picking one.

use super::*;

impl Measure {
    /// A press or drag on the image. True if it was used, so that the image doesn't pan.
    pub(crate) fn input(&mut self, a: &Around, ui: &egui::Ui, resp: &egui::Response, pane: &ImagePane) -> bool {
        if !pane.main || a.on_fft {
            return false;
        }
        let to_img = |q: Pos2| {
            let v = pane.view.to_image(pane.rect, q);
            [v.x.clamp(0.0, pane.w as f32) as f64, v.y.clamp(0.0, pane.h as f32) as f64]
        };
        let to_scr = |p: [f64; 2]| pane.view.to_screen(pane.rect, Vec2::new(p[0] as f32, p[1] as f32));
        self.input_on(a, ui, resp, false, &to_img, &to_scr)
    }

    /// A press or drag on the FFT in the main area. True if it was used, so that it doesn't pan.
    /// `unit`: the FFT's reciprocal units (1/nm, or 1/px) in a cycle per pixel.
    pub(crate) fn input_fft(&mut self, a: &Around, ui: &egui::Ui, resp: &egui::Response, rect: Rect, v: &FftView, unit: f64) -> bool {
        if !a.on_fft {
            return false;
        }
        let to_c = |q: Pos2| {
            let g = v.to_g(rect, q);
            [g[0] / unit, g[1] / unit]
        };
        let to_scr = |c: [f64; 2]| v.to_screen(rect, [c[0] * unit, c[1] * unit]);
        self.input_on(a, ui, resp, true, &to_c, &to_scr)
    }

    /// Measuring with the pointer, in points that `to_pt` and `to_scr` convert: image pixels, or
    /// spatial frequencies on the FFT (`recip`).
    pub(super) fn input_on(&mut self, a: &Around, ui: &egui::Ui, resp: &egui::Response, fft: bool, to_img: &dyn Fn(Pos2) -> [f64; 2], to_scr: &dyn Fn([f64; 2]) -> Pos2) -> bool {
        if (self.tool.is_some() || self.open_poly.is_some()) && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            // Esc drops a polygon being drawn; with none, it puts the tool away.
            if !self.drop_open_poly(a) {
                self.tool = None;
            }
            self.drop_open_angle(a);
        }
        let Some(key) = self.key(a) else { return false };
        self.follow_image(key);
        // Profiles and regions read pixels, so only Distance and Angle work on the FFT and on a
        // 4D file's patterns.
        let tool = self.tool.filter(|t| (!fft && key.1 != ON_PATTERN) || matches!(t, Tool::Distance | Tool::Angle));
        let list = self.sets.entry(key).or_default();
        // Right-click: on a measurement, pick it and open its menu; elsewhere, put the tool away.
        if resp.secondary_clicked() {
            if let Some(q) = resp.interact_pointer_pos() {
                if let Some(i) = hit(list, q, to_scr) {
                    self.chosen = Some(i);
                    self.menu = Some((i, q));
                    self.took_right = true;
                } else if self.tool.is_some() || self.open_angle.is_some() || self.open_poly.is_some() {
                    self.tool = None;
                    self.took_right = true;
                    self.drop_open_angle(a);
                    self.drop_open_poly(a);
                    return true;
                }
            }
        }
        // An angle waiting for its second arm follows the pointer until a click places it.
        if let Some(i) = self.open_angle {
            if let (Some(item), Some(q)) = (list.get_mut(i), resp.hover_pos()) {
                if item.pts.len() == 3 {
                    item.pts[2] = to_img(q);
                }
            }
            if resp.clicked() {
                self.open_angle = None;
                return true;
            }
        }
        let list = self.sets.entry(key).or_default();
        // A polygon being clicked out: its last corner follows the pointer; a click adds a corner,
        // and a click on the first corner or a double-click closes it.
        if let Some(i) = self.open_poly {
            let Some(item) = list.get_mut(i) else {
                self.open_poly = None;
                return true;
            };
            if let Some(q) = resp.hover_pos() {
                if let Some(last) = item.pts.last_mut() {
                    *last = to_img(q);
                }
            }
            if resp.clicked() {
                let q = resp.interact_pointer_pos().unwrap_or_default();
                let on_first = item.pts.len() >= 4 && to_scr(item.pts[0]).distance(q) <= GRAB;
                if resp.double_clicked() || on_first {
                    item.pts.pop();
                    // The double-click's first click left a corner on the same spot.
                    if resp.double_clicked() && item.pts.len() >= 2 && to_scr(item.pts[item.pts.len() - 1]).distance(to_scr(item.pts[item.pts.len() - 2])) < MIN_DRAG {
                        item.pts.pop();
                    }
                    self.open_poly = None;
                    if item.pts.len() < 3 {
                        list.remove(i);
                        self.chosen = None;
                    }
                } else {
                    item.pts.push(to_img(q));
                }
            }
            return true;
        }
        if tool == Some(Tool::Region(ShapeKind::Polygon)) && resp.clicked() {
            if let Some(q) = resp.interact_pointer_pos() {
                if let Some(i) = hit(list, q, to_scr) {
                    self.chosen = Some(i);
                } else {
                    let a = to_img(q);
                    list.push(Item { tool: Tool::Region(ShapeKind::Polygon), pts: vec![a, a], colour: None, width: 1, result: None, other: None, fft, spans: Vec::new() });
                    self.open_poly = Some(list.len() - 1);
                    self.chosen = Some(list.len() - 1);
                }
            }
            return true;
        }
        if resp.drag_started_by(egui::PointerButton::Primary) {
            let start = ui.input(|i| i.pointer.press_origin()).unwrap_or_default();
            // A handle of an existing measurement is picked up first.
            let mut best: Option<(f32, usize, usize)> = None;
            for (i, it) in list.iter().enumerate() {
                let grips = match it.tool {
                    Tool::Region(k) => shapes::handles(k, &it.pts),
                    _ => it.pts.clone(),
                };
                for (j, p) in grips.iter().enumerate() {
                    let d = to_scr(*p).distance(start);
                    if d <= GRAB && best.is_none_or(|b| d < b.0) {
                        best = Some((d, i, j));
                    }
                }
            }
            // Then a region the drag starts inside, which moves whole.
            let inside = || list.iter().rposition(|it| matches!(it.tool, Tool::Region(k) if shapes::contains(k, &it.pts, to_img(start))));
            if let Some((_, i, j)) = best {
                self.drag = Some((i, j));
                self.chosen = Some(i);
            } else if let Some(i) = inside() {
                self.moving = Some((i, to_img(start)));
                self.chosen = Some(i);
            } else if let Some(t) = tool.filter(|t| *t != Tool::Region(ShapeKind::Polygon)) {
                let a = to_img(start);
                let pts = if t == Tool::Angle { vec![a, a, a] } else { vec![a, a] };
                list.push(Item { tool: t, pts, colour: None, width: 1, result: None, other: None, fft, spans: Vec::new() });
                self.drawing_angle = t == Tool::Angle;
                self.creating = true;
                // The handle the drag pulls: a rectangle's far corner, a circle's rim, a line's end.
                let j = match t {
                    Tool::Region(ShapeKind::Rect) => 2,
                    Tool::Region(_) => 0,
                    _ => 1,
                };
                self.drag = Some((list.len() - 1, j));
                self.chosen = Some(list.len() - 1);
            }
        }
        if let Some((i, from)) = self.moving {
            if let (Some(item), Some(q)) = (list.get_mut(i), resp.interact_pointer_pos()) {
                if resp.dragged_by(egui::PointerButton::Primary) {
                    let p = to_img(q);
                    shapes::translate(&mut item.pts, [p[0] - from[0], p[1] - from[1]]);
                    self.moving = Some((i, p));
                }
            }
            if resp.drag_stopped() {
                self.moving = None;
            }
            return true;
        }
        let Some((i, j)) = self.drag else { return tool.is_some() || self.open_angle.is_some() };
        if let (Some(item), Some(q)) = (list.get_mut(i).filter(|it| matches!(it.tool, Tool::Region(_)) || j < it.pts.len()), resp.interact_pointer_pos()) {
            if resp.dragged_by(egui::PointerButton::Primary) {
                match item.tool {
                    Tool::Region(k) => shapes::move_handle(k, &mut item.pts, j, to_img(q)),
                    _ => item.pts[j] = to_img(q),
                }
                if self.drawing_angle {
                    // Still drawing the first arm: the second lies along it until released.
                    item.pts[2] = item.pts[1];
                }
            }
        }
        if resp.drag_stopped() {
            self.drag = None;
            if let Some(item) = list.get(i) {
                let size = to_scr(item.pts[0]).distance(to_scr(item.pts[1]));
                if size < MIN_DRAG && self.creating {
                    // A click, not a drag: no measurement.
                    list.remove(i);
                    self.chosen = None;
                } else if self.drawing_angle {
                    self.open_angle = Some(i);
                }
            }
            self.drawing_angle = false;
            self.creating = false;
        }
        true
    }

    /// A press or drag on a 4D file's pattern pane, measuring there: points in pattern pixels.
    /// True if it was used, so that the pane doesn't take it.
    pub(crate) fn input_pattern(&mut self, a: &Around, ui: &egui::Ui, resp: &egui::Response, to_pt: &dyn Fn(Pos2) -> [f64; 2], to_scr: &dyn Fn([f64; 2]) -> Pos2) -> bool {
        if self.key(a).is_none_or(|k| k.1 != ON_PATTERN) {
            return false;
        }
        self.input_on(a, ui, resp, false, to_pt, to_scr)
    }

    /// Drop a polygon being drawn. Returns whether there was one.
    pub(super) fn drop_open_poly(&mut self, a: &Around) -> bool {
        let (Some(i), Some(k)) = (self.open_poly.take(), self.key(a)) else { return false };
        if let Some(list) = self.sets.get_mut(&k) {
            if i < list.len() {
                list.remove(i);
            }
        }
        self.chosen = None;
        true
    }

    pub(super) fn drop_open_angle(&mut self, a: &Around) {
        if let (Some(i), Some(k)) = (self.open_angle.take(), self.key(a)) {
            if let Some(list) = self.sets.get_mut(&k) {
                if i < list.len() {
                    list.remove(i);
                }
            }
            self.chosen = None;
        }
    }
}
