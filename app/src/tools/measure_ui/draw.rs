//! The measurements drawn on the image and the FFT, and finding which one is under the pointer.

use super::*;

/// What a measurement draws, in screen points: measuring works its shapes out on screen from
/// one another. `to_scr` puts its points on screen and `zoom` is screen points per unit of them
/// (for a profile's band). Its handles are for the screen only, and so are a profile's spans,
/// which belong with the plot in the panel; the rest is kept for pictures.
pub(super) fn marks_of(out: &mut Marks, m: &Drawn, zoom: f32, to_scr: &dyn Fn([f64; 2]) -> Pos2) {
    let c = m.colour;
    let width = if m.chosen { 2.2 } else { 1.6 };
    let pen = Pen::outlined(width, c);
    let q: Vec<Pos2> = m.pts.iter().map(|p| to_scr(*p)).collect();
    let label_at;
    match m.tool {
        Tool::Distance | Tool::Profile => {
            out.keep(Mark::Line { a: point(q[0]), b: point(q[1]), pen });
            if m.tool == Tool::Profile && m.width > 1 {
                // The band averaged across.
                let d = q[1] - q[0];
                let len = d.length().max(1e-3);
                let n = Vec2::new(-d.y, d.x) / len * (m.width as f32 * zoom / 2.0);
                for e in [n, -n] {
                    out.keep(Mark::Line { a: point(q[0] + e), b: point(q[1] + e), pen: Pen::outlined(1.0, c.gamma_multiply(0.6)) });
                }
            }
            if m.tool == Tool::Profile {
                spans_on_line(out, q[0], q[1], m.spans, c);
            }
            label_at = q[0].lerp(q[1], 0.5);
        }
        Tool::Angle => {
            for k in [1, 2] {
                out.keep(Mark::Line { a: point(q[0]), b: point(q[k]), pen });
            }
            // An arc at the corner.
            let (a1, a2) = ((q[1] - q[0]).angle(), (q[2] - q[0]).angle());
            let mut d = a2 - a1;
            while d > std::f32::consts::PI {
                d -= std::f32::consts::TAU;
            }
            while d < -std::f32::consts::PI {
                d += std::f32::consts::TAU;
            }
            let r = 22.0f32.min((q[1] - q[0]).length() * 0.5).min((q[2] - q[0]).length() * 0.5).max(6.0);
            let arc = (0..=16).map(|k| point(q[0] + Vec2::angled(a1 + d * k as f32 / 16.0) * r)).collect();
            out.keep(Mark::Poly { pts: arc, closed: false, pen: Pen::outlined(width, c) });
            label_at = q[0] + Vec2::angled(a1 + d / 2.0) * (r + 14.0);
        }
        Tool::Region(k) => {
            // As `shapes::draw` draws it with its handles, from where its points are on screen.
            let on = |p: &[f64; 2]| point(to_scr(*p));
            match k {
                ShapeKind::Circle => out.add(true, scene::shape(k, &[on(&m.pts[0]), on(&m.pts[1])], c, width, m.open)),
                _ => out.add(true, scene::shape(ShapeKind::Polygon, &shapes::outline(k, m.pts).iter().map(on).collect::<Vec<_>>(), c, width, m.open)),
            }
            out.add(false, shapes::handles(k, m.pts).iter().map(|h| Mark::Handle { between: [on(h), on(h)], colour: c }));
            let b = shapes::bounds(k, m.pts);
            label_at = to_scr([b[0], b[1]]) + Vec2::new(4.0, -10.0);
        }
    }
    // A region has its own handles.
    for h in q.iter().filter(|_| !matches!(m.tool, Tool::Region(_))) {
        out.live(Mark::Dot { at: point(*h), radius: if m.chosen { 4.0 } else { 3.0 }, colour: c });
    }
    let frame = LabelBox { inset: [4.0, 1.5], grow: [8.0, 3.0], rounding: 3.0, shade: 170 };
    out.keep(Mark::Label { at: point(label_at), text: m.label.to_string(), size: 12.0, colour: on_dark(c), place: Place::Right { by: 6.0 }, frame });
}

/// The measurements over a pane, in screen points: `to_scr` puts their points on screen, `zoom`
/// is screen points per unit of their points, `side` the half of a split, `open` a polygon
/// still being drawn. `map` is the colour map the pictures are in, which Auto colours stand out
/// from.
pub(super) fn items_marks(list: &[Item], map: Colormap, chosen: Option<usize>, open: Option<usize>, zoom: f32, s: &Scale, side: usize, to_scr: &dyn Fn([f64; 2]) -> Pos2) -> Marks {
    let mut out = Marks::default();
    let colours = item_colours(list, map);
    for (n, it) in list.iter().enumerate() {
        let label = format!("{}  {}", n + 1, it.value_on(s, side));
        marks_of(&mut out, &Drawn { tool: it.tool, pts: &it.pts, colour: colours[n], width: it.width, spans: &it.spans, label: &label, chosen: chosen == Some(n), open: open == Some(n) }, zoom, to_scr);
    }
    out
}

/// The colour each measurement is drawn in: the one chosen for it, else, for Auto, the k-th of
/// the colours that stand out from the colour map `map` and from each other.
pub(super) fn item_colours(list: &[Item], map: Colormap) -> Vec<Color32> {
    let auto = contrast_colours(map, list.len());
    list.iter().zip(auto).map(|(it, a)| it.colour.map_or(a, rgb)).collect()
}

/// The measurements of a picture, as `items_marks` gives them for the screen, with none chosen:
/// `to_pane` puts their points on a pane the picture's size, `zoom` is its points per image pixel.
pub(crate) fn shot_marks(shots: &[MeasureShot], zoom: f32, to_pane: &dyn Fn([f64; 2]) -> Pos2) -> Marks {
    let mut out = Marks::default();
    for m in shots {
        let colour = Color32::from_rgb(m.colour[0], m.colour[1], m.colour[2]);
        marks_of(&mut out, &Drawn { tool: m.tool, pts: &m.pts, colour, width: m.width, spans: &[], label: &m.label, chosen: false, open: false }, zoom, to_pane);
    }
    out
}

/// A ring on the line in the image where the pointer is on the plotted profile, at `q` on screen.
pub(super) fn pointer_ring(q: Pos2) -> Mark {
    Mark::Circle { centre: point(q), radius: Radius::Points(6.0), pen: Pen { width: 1.6, colour: Color32::WHITE, outline: Some((3.0, Color32::from_black_alpha(170))) } }
}

/// The measurement under the screen point `q`: a handle, or a line or edge, within `GRAB`.
pub(super) fn hit(list: &[Item], q: Pos2, to_scr: &dyn Fn([f64; 2]) -> Pos2) -> Option<usize> {
    let near_seg = |a: Pos2, b: Pos2| {
        let d = b - a;
        let t = if d.length_sq() > 0.0 { ((q - a).dot(d) / d.length_sq()).clamp(0.0, 1.0) } else { 0.0 };
        (a + d * t).distance(q)
    };
    let mut best: Option<(f32, usize)> = None;
    for (i, it) in list.iter().enumerate() {
        let s: Vec<Pos2> = it.pts.iter().map(|p| to_scr(*p)).collect();
        let d = match it.tool {
            Tool::Distance | Tool::Profile => near_seg(s[0], s[1]),
            Tool::Angle => near_seg(s[0], s[1]).min(near_seg(s[0], s[2])),
            Tool::Region(k) => {
                // Anywhere inside counts, as well as near the edge.
                let on_screen: Vec<[f64; 2]> = s.iter().map(|p| [p.x as f64, p.y as f64]).collect();
                if shapes::contains(k, &on_screen, [q.x as f64, q.y as f64]) { 0.0 } else { shapes::edge_distance(k, &it.pts, q, to_scr) }
            }
        };
        if d <= GRAB && best.is_none_or(|b| d < b.0) {
            best = Some((d, i));
        }
    }
    best.map(|b| b.1)
}

/// A profile's spans on its line in the image, from `a` to `b` on screen: the stretch drawn wide,
/// a tick across the line at each end, and the span's letter. For the screen only.
pub(super) fn spans_on_line(out: &mut Marks, a: Pos2, b: Pos2, spans: &[[f64; 2]], c: Color32) {
    let d = b - a;
    let len = d.length();
    if len < 1.0 {
        return;
    }
    let n = Vec2::new(-d.y, d.x) / len * 6.0;
    for (k, sp) in spans.iter().enumerate() {
        let (p0, p1) = (a + d * sp[0] as f32, a + d * sp[1] as f32);
        out.live(Mark::Line { a: point(p0), b: point(p1), pen: Pen::plain(6.0, c.gamma_multiply(0.45)) });
        for q in [p0, p1] {
            out.live(Mark::Line { a: point(q - n), b: point(q + n), pen: Pen::over(1.6, c, 3.2) });
        }
        let at = p0.lerp(p1, 0.5) + n * 2.0;
        out.live(Mark::Text { at: point(at), anchor: Align2::CENTER_CENTER, text: span_letter(k).to_string(), size: 12.0, colour: c });
    }
}

impl Measure {
    /// What the measurements draw over the image, in screen points. The first main pane works
    /// out profiles and statistics from its own pixels.
    pub(crate) fn marks(&mut self, a: &Around, ctx: &egui::Context, pane: &ImagePane, shown: Option<&Shown>) -> Marks {
        let Some(image) = a.line else { return Marks::default() };
        let s = scale_of(pane.nm_per_px);
        // The chosen one is picked out only where measuring happens.
        let here = self.key(a) == Some((image, ON_IMAGE));
        let map = a.image_map;
        let Some(list) = self.sets.get_mut(&(image, ON_IMAGE)) else { return Marks::default() };
        let side = shown.map_or(0, |sh| sh.side);
        if let Some(sh) = shown.filter(|sh| sh.side < 2) {
            for (i, it) in list.iter_mut().enumerate() {
                ask(&mut self.asked, ((image, ON_IMAGE), i, sh.side), it, sh.plane, sh.pixels, &s, ctx);
            }
            self.scale = Some(s.clone());
        }
        let to_scr = |p: [f64; 2]| pane.view.to_screen(pane.rect, Vec2::new(p[0] as f32, p[1] as f32));
        let chosen = self.chosen.filter(|_| here);
        let mut out = items_marks(list, map, chosen, self.open_poly.filter(|_| here), pane.view.zoom, &s, side, &to_scr);
        // Where the pointer is on the plotted profile.
        if let (Some(t), Some(it)) = (self.hover, self.plotted.filter(|_| here).and_then(|i| list.get(i)).filter(|it| it.tool == Tool::Profile)) {
            let p = [it.pts[0][0] + (it.pts[1][0] - it.pts[0][0]) * t, it.pts[0][1] + (it.pts[1][1] - it.pts[0][1]) * t];
            out.live(pointer_ring(to_scr(p)));
        }
        out
    }

    /// The FFT's measurements, over the FFT in the main area.
    /// `unit` as for `input_fft`.
    pub(crate) fn draw_fft(&self, a: &Around, ui: &egui::Ui, rect: Rect, v: &FftView, unit: f64) {
        let Some(image) = a.line else { return };
        let Some(list) = self.sets.get(&(image, ON_FFT)) else { return };
        let to_scr = |c: [f64; 2]| v.to_screen(rect, [c[0] * unit, c[1] * unit]);
        let chosen = self.chosen.filter(|_| self.key(a) == Some((image, ON_FFT)));
        let s = if unit != 1.0 { Scale::square(1.0 / unit, "nm") } else { Scale::pixels() };
        scene::paint_on_screen(&ui.painter_at(rect), &OnScreen::points(rect), items_marks(list, a.fft_map, chosen, None, 1.0, &s, 0, &to_scr).all());
    }

    /// A 4D file's measurements on its patterns, over the pattern pane.
    /// `s` is the patterns' scale.
    pub(crate) fn draw_pattern(&self, a: &Around, ui: &egui::Ui, rect: Rect, zoom: f32, s: &Scale, to_scr: &dyn Fn([f64; 2]) -> Pos2) {
        let Some(image) = a.line else { return };
        let Some(list) = self.sets.get(&(image, ON_PATTERN)) else { return };
        let chosen = self.chosen.filter(|_| self.key(a) == Some((image, ON_PATTERN)));
        scene::paint_on_screen(&ui.painter_at(rect), &OnScreen::points(rect), items_marks(list, a.pattern_map, chosen, None, zoom, s, 0, to_scr).all());
    }
}
