//! A measurement's numbers: worked out on the image (in the background when slow), and the
//! text shown for lengths and spatial frequencies.

use super::*;

/// The pixel size, in nm, that makes a known length come out right: from an FFT spot (cycles per
/// pixel) and its spacing, or a line (pixels) and its length.
pub(super) fn pixel_size_from(how: usize, measured: Option<f64>, typed: f64) -> Option<f64> {
    let nm = match how {
        // A spot, or a lattice's finest spot: cycles per pixel.
        0 | 3 => typed * measured?,
        1 => typed / measured?,
        _ => typed,
    };
    (nm.is_finite() && nm > 0.0).then_some(nm)
}

pub(super) fn scale_of(nm: Option<f64>) -> Scale {
    match nm {
        Some(v) => Scale::square(v, "nm"),
        None => Scale::pixels(),
    }
}

/// A length in nm or pixels, in a readable unit.
pub(super) fn length_text(v: f64, s: &Scale) -> String {
    if s.unit == "mrad" {
        return format!("{v:.2} mrad");
    }
    if s.unit != "nm" {
        return format!("{v:.1} px");
    }
    if v < 1.0 {
        format!("{:.1} pm", v * 1000.0)
    } else if v < 1000.0 {
        format!("{v:.3} nm")
    } else {
        format!("{:.3} µm", v / 1000.0)
    }
}

impl Item {
    /// The box round a region, in whole pixels.
    pub(super) fn rect(&self) -> measure::Rect {
        let kind = if let Tool::Region(k) = self.tool { k } else { ShapeKind::Rect };
        let b = shapes::bounds(kind, &self.pts);
        measure::Rect { x0: b[0].floor() as isize, y0: b[1].floor() as isize, x1: b[2].ceil() as isize, y1: b[3].ceil() as isize }
    }

    /// The measurement's value in a few words, on the right half of a split (`side` 1) or
    /// elsewhere.
    pub(super) fn value_on(&self, s: &Scale, side: usize) -> String {
        if let (1, Tool::Region(_), Some(Worked::Stats(st))) = (side, self.tool, self.other_now()) {
            if let (Some(m), Some(sd)) = (st.mean, st.std) {
                return format!("mean {}  ·  sd {}", number(m), number(sd));
            }
        }
        self.value(s)
    }

    /// The measurement's value in a few words.
    pub(super) fn value(&self, s: &Scale) -> String {
        let p = &self.pts;
        if self.fft {
            return recip_value(self.tool, p, s);
        }
        match self.tool {
            Tool::Distance => {
                let d = measure::distance(p[0], p[1], s);
                let dir = measure::direction_deg(p[0], p[1], s).map_or(String::new(), |a| format!("  ·  {:.1}°", a.rem_euclid(180.0)));
                format!("{}{dir}", length_text(d, s))
            }
            Tool::Angle if p.len() == 3 => measure::angle_at(p[0], p[1], p[2], s).map_or("–".into(), |a| format!("{a:.1}°")),
            Tool::Angle => "click where the second arm goes".into(),
            Tool::Profile => format!("{} long", length_text(measure::distance(p[0], p[1], s), s)),
            Tool::Region(k) => match &self.result {
                Some((_, _, _, Ok(Worked::Stats(st)))) => match (st.mean, st.std) {
                    (Some(m), Some(sd)) => format!("mean {}  ·  sd {}", number(m), number(sd)),
                    _ => "no pixels".into(),
                },
                _ => match k {
                    ShapeKind::Rect => format!("{} × {}", length_text(((p[1][0] - p[0][0]) * s.x).abs(), s), length_text(((p[1][1] - p[0][1]) * s.y).abs(), s)),
                    ShapeKind::Circle => format!("r {}", length_text((p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) * s.x, s)),
                    ShapeKind::Polygon => format!("{} corners", p.len()),
                },
            },
        }
    }

    /// The measurement as numbers for a table: each quantity's name, value and unit, unrounded.
    pub(super) fn quantities(&self, s: &Scale) -> Vec<(&'static str, f64, String)> {
        let p = &self.pts;
        let deg = || "degrees".to_string();
        let unit = s.unit.clone();
        let mut q = Vec::new();
        if self.fft {
            let (calibrated, per_cycle) = recip_unit(s);
            let per = if calibrated { "1/nm" } else { "1/px" };
            match self.tool {
                Tool::Angle if p.len() == 3 => q.extend(measure::angle_at(p[0], p[1], p[2], &Scale::pixels()).map(|a| ("angle", a, deg()))),
                Tool::Angle => {}
                _ => {
                    let g = (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) * per_cycle;
                    q.push(("|g|", g, per.to_string()));
                    if g > 0.0 {
                        q.push(("spacing", 1.0 / g, if calibrated { "nm" } else { "px" }.to_string()));
                    }
                    q.extend(measure::direction_deg(p[0], p[1], &Scale::pixels()).map(|a| ("direction", a.rem_euclid(180.0), deg())));
                }
            }
            return q;
        }
        match self.tool {
            Tool::Distance | Tool::Profile => {
                q.push(("length", measure::distance(p[0], p[1], s), unit));
                q.extend(measure::direction_deg(p[0], p[1], s).map(|a| ("direction", a.rem_euclid(180.0), deg())));
            }
            Tool::Angle if p.len() == 3 => q.extend(measure::angle_at(p[0], p[1], p[2], s).map(|a| ("angle", a, deg()))),
            Tool::Angle => {}
            Tool::Region(k) => match &self.result {
                Some((_, _, _, Ok(Worked::Stats(st)))) => {
                    q.extend(st.mean.map(|m| ("mean", m, String::new())));
                    q.extend(st.std.map(|sd| ("sd", sd, String::new())));
                }
                _ => match k {
                    ShapeKind::Rect => {
                        q.push(("width", ((p[1][0] - p[0][0]) * s.x).abs(), unit.clone()));
                        q.push(("height", ((p[1][1] - p[0][1]) * s.y).abs(), unit));
                    }
                    ShapeKind::Circle => q.push(("radius", (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) * s.x, unit)),
                    ShapeKind::Polygon => q.push(("corners", p.len() as f64, String::new())),
                },
            },
        }
        q
    }

    /// The second half's result, if it is for the measurement's present shape.
    pub(super) fn other_now(&self) -> Option<&Worked> {
        self.other.as_ref().filter(|r| r.1 == self.pts && r.2 == self.width).and_then(|r| r.3.as_ref().ok())
    }

    /// Work out the profile or statistics on one half (`side`) if the pixels or the shape changed.
    /// The measurement without what was worked out from the pixels (a profile can be a few
    /// hundred kB), which is worked out again when it is next drawn: for the undo history.
    pub(super) fn bare(&self) -> Item {
        Item { tool: self.tool, pts: self.pts.clone(), colour: self.colour, width: self.width, result: None, other: None, fft: self.fft, spans: self.spans.clone() }
    }

    /// Whether what side `side` shows of it is out of date for the pixels `plane`.
    pub(super) fn stale(&self, side: usize, plane: u64) -> bool {
        let slot = if side == 0 { &self.result } else { &self.other };
        matches!(self.tool, Tool::Profile | Tool::Region(_)) && !slot.as_ref().is_some_and(|r| r.0 == plane && r.1 == self.pts && r.2 == self.width)
    }

    pub(super) fn put(&mut self, side: usize, made: Done) {
        if side == 0 {
            self.result = Some(made);
        } else {
            self.other = Some(made);
        }
    }

    /// Work out the profile or statistics now, on this thread.
    pub(super) fn update(&mut self, side: usize, plane: u64, pixels: &Pixels, s: &Scale) {
        if self.stale(side, plane) {
            let done = self.work(pixels, s);
            self.put(side, (plane, self.pts.clone(), self.width, done));
        }
    }

    pub(super) fn work(&self, pixels: &Pixels, s: &Scale) -> Result<Worked, String> {
        let k = pixels.step.max(1) as f64;
        let Some(frame) = pixels.frame() else { return Err("no pixels".into()) };
        match self.tool {
            Tool::Profile => {
                let mut req = ProfileRequest::new([self.pts[0][0] / k, self.pts[0][1] / k], [self.pts[1][0] / k, self.pts[1][1] / k]);
                req.width = self.width.max(1);
                let coarse = Scale { x: s.x * k, y: s.y * k, unit: s.unit.clone() };
                measure::line_profile(frame, pixels.w, pixels.h, &coarse, &req).map(|p| {
                    let repeat = measure::strongest_repeat(&p);
                    Worked::Profile(p, repeat)
                })
            }
            _ => {
                let r = self.rect();
                let sr = measure::Rect { x0: (r.x0 as f64 / k).floor() as isize, y0: (r.y0 as f64 / k).floor() as isize, x1: (r.x1 as f64 / k).ceil() as isize, y1: (r.y1 as f64 / k).ceil() as isize };
                match self.tool {
                    // A circle or polygon counts the pixels whose centres are inside it.
                    Tool::Region(kind @ (ShapeKind::Circle | ShapeKind::Polygon)) => {
                        let pts = &self.pts;
                        let inside = |x: usize, y: usize| shapes::contains(kind, pts, [(x as f64 + 0.5) * k, (y as f64 + 0.5) * k]);
                        measure::stats_where(frame, pixels.w, pixels.h, sr, &inside).map(Worked::Stats)
                    }
                    _ => measure::stats(frame, pixels.w, pixels.h, Some(sr)).map(Worked::Stats),
                }
            }
        }
    }
}

/// Bring `it`'s side `side` up to date with the pixels `plane`: take in an answer that has come,
/// and ask again, off the window's thread, if it is still out of date and nothing is on its way.
/// What was worked out last stays on show meanwhile.
pub(super) fn ask(asked: &mut HashMap<(SetKey, usize, usize), Asked>, at: (SetKey, usize, usize), it: &mut Item, plane: u64, pixels: &Pixels, s: &Scale, ctx: &egui::Context) {
    let side = at.2;
    if let Some(a) = asked.get(&at) {
        let answer = a.answer.lock().unwrap().take();
        match answer {
            Some(done) => {
                let a = asked.remove(&at).unwrap();
                it.put(side, (a.plane, a.pts, a.width, done));
            }
            None => return,
        }
    }
    if !it.stale(side, plane) {
        return;
    }
    let answer = Arc::new(std::sync::Mutex::new(None));
    let (job, px, sc, out, c) = (it.bare(), pixels.clone(), s.clone(), answer.clone(), ctx.clone());
    rayon::spawn(move || {
        *out.lock().unwrap() = Some(job.work(&px, &sc));
        c.request_repaint();
    });
    asked.insert(at, Asked { plane, pts: it.pts.clone(), width: it.width, answer });
}

/// A measurement on the FFT in a few words: a distance as |g|, the spacing 1/|g| and its
/// direction; an angle in degrees.
/// Whether the image `s` is of has a pixel size, and the reciprocal units (1/nm, or 1/px) in a
/// cycle per pixel.
pub(super) fn recip_unit(s: &Scale) -> (bool, f64) {
    match s.unit == "nm" && s.x > 0.0 {
        true => (true, 1.0 / s.x),
        false => (false, 1.0),
    }
}

/// A measurement on the FFT (points in cycles per pixel) in words, for an image of scale `s`.
pub(super) fn recip_value(tool: Tool, p: &[[f64; 2]], s: &Scale) -> String {
    let (calibrated, per_cycle) = recip_unit(s);
    let unit = if calibrated { "nm" } else { "px" };
    match tool {
        Tool::Angle if p.len() == 3 => measure::angle_at(p[0], p[1], p[2], &Scale::pixels()).map_or("–".into(), |a| format!("{a:.1}°")),
        Tool::Angle => "–".into(),
        _ => {
            let g = (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1]) * per_cycle;
            if g <= 0.0 {
                return format!("|g| 0 /{unit}");
            }
            let dir = measure::direction_deg(p[0], p[1], &Scale::pixels()).map_or(String::new(), |a| format!("  ·  {:.1}°", a.rem_euclid(180.0)));
            let d = if calibrated { length_text(1.0 / g, &Scale::square(1.0, "nm")) } else { format!("{:.2} px", 1.0 / g) };
            format!("|g| {g:.3} /{unit}  ·  d {d}{dir}")
        }
    }
}
