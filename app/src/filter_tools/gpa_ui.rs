//! Strain (GPA) in the window: its two spots, picked on the FFT of its input, and its reference
//! area, drawn on the image. Both are hidden settings of the filter (`fsb_engine::filters::gpa`):
//! the spots in cycles per pixel of its input, the reference as fractions of the image (empty is
//! the whole image).
//!
//! On the FFT (the left half of the main area while the layer is selected), with the placing
//! shared with the FFT peak mask (`fft_spots.rs`):
//! - + Spots: two clicks, spot 1 then spot 2, each snapped to the spot under it;
//! - + Hexagon: one click, the hexagon fitted from that spot; its first two spots are used;
//! - + Rectangle: two clicks on any two of its spots; the shortest basis they make is used;
//! - dragging either spot moves it, and it snaps to the spot under it when let go;
//! - Fit snaps both onto the image's spots (after Keep filters brought them from another image,
//!   switched off, it switches the filter on).
//!
//! Area in the settings bar arms a drag on the image, which draws the reference rectangle; the
//! drag after that pans again. Whole image clears it.

use fsb_engine::lattice::{LatticeKind, Seed, spacing_and_angle};
use fsb_engine::filters::fft_view::FftImage;
use fsb_engine::filters::gpa::{self, MASK, REFERENCE, SPOTS};
use fsb_engine::filters::{Plane, Value};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Stroke};

use super::fft_spots::{self, CLICK_RATIO, Frame, HIT, MapState, SnapMap, fitted, spacing_text};
use crate::graph::filter_ui::FilterUi;
use crate::colours::contrast_colours;
use crate::graph::rows::OpenLayer;
use crate::graph::Touched;
use crate::App;
use crate::picture::display::Slot;
use crate::picture::fft_pane::{FftView, unit_of};
use crate::tools::overlays::ImagePane;
use crate::tools::overlays::scene::{self, LabelBox, Mark, Marks, Pen, Place, Radius};
use crate::tools::overlays::shapes::{ShapeKind, outline_colour};

/// What a click on the FFT places.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Tool {
    /// Two spots, one click each.
    #[default]
    Spots,
    Hexagon,
    Rectangle,
}

impl Tool {
    const ALL: [Tool; 3] = [Tool::Spots, Tool::Hexagon, Tool::Rectangle];
    fn name(self) -> &'static str {
        match self {
            Tool::Spots => "+ Spots",
            Tool::Hexagon => "+ Hexagon",
            Tool::Rectangle => "+ Rectangle",
        }
    }
}

#[derive(Default)]
pub(crate) struct GpaUi {
    /// The next drag on the image draws the reference area.
    armed: bool,
    /// The corners of the one being drawn, in image pixels.
    drawing: Option<([f64; 2], [f64; 2])>,
    /// The FFT of the layer's input, for snapping.
    pub(crate) fft: SnapMap,
    tool: Tool,
    /// + Spots or + Rectangle: the first spot, waiting for the second.
    first: Option<[f64; 2]>,
    /// Clicks made before the FFT was ready, with the tool they were made with.
    pending: Vec<([f64; 2], f64, Tool)>,
    /// The spot being dragged: 0 or 1.
    grab: Option<usize>,
    /// Why the last placing or Fit didn't go as asked, or what it waits for.
    note: Option<String>,
    /// The Strain layer and image what is half done is for.
    owner: Option<(u64, (u64, usize))>,
}

impl GpaUi {
    /// Each frame, the Strain layer selected and its image, if one is: when that changes, what
    /// is half done (a first spot, a drag, the reference area armed) is given up.
    fn follow(&mut self, owner: Option<(u64, (u64, usize))>) {
        if self.owner != owner {
            self.armed = false;
            self.drawing = None;
            self.first = None;
            self.pending.clear();
            self.grab = None;
            self.note = None;
            self.owner = owner;
        }
    }
}

/// The reference area set, as fractions [left, top, right, bottom].
fn area_of(vals: &[Value]) -> Option<[f64; 4]> {
    let Some(Value::Weights(r)) = vals.get(REFERENCE) else { return None };
    let [a, b, c, d] = r[..] else { return None };
    Some([a, b, c, d])
}

/// Corners in image pixels to fractions of a `w` x `h` image, in order, inside it.
fn fractions(a: [f64; 2], b: [f64; 2], w: usize, h: usize) -> [f64; 4] {
    let (fw, fh) = (w.max(1) as f64, h.max(1) as f64);
    let f = |v: f64, n: f64| (v / n).clamp(0.0, 1.0);
    [f(a[0].min(b[0]), fw), f(a[1].min(b[1]), fh), f(a[0].max(b[0]), fw), f(a[1].max(b[1]), fh)]
}

/// The spot under `q`, nearest first: within its mask's circle, or a few points of its centre
/// if that is small. `radius` is the mask's, in cycles per pixel.
fn hit(spots: &[[f64; 2]; 2], f: &Frame, radius: f64, q: Pos2) -> Option<usize> {
    let reach = ((radius * f.per_freq()) as f32).max(HIT);
    (0..2).map(|i| (i, q.distance(f.to_screen(spots[i])))).filter(|(_, d)| *d <= reach).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
}

/// What a second click on `b` makes with the first, `a`: two spots for + Spots, a rectangle's
/// shortest basis fitted to the FFT for + Rectangle (`fit`), or why not.
fn second_spot(tool: Tool, a: [f64; 2], b: [f64; 2], fit: impl FnOnce() -> Option<([[f64; 2]; 2], Option<String>)>) -> Result<([[f64; 2]; 2], Option<String>), String> {
    if fft_spots::in_line(a, b) {
        return Err("Second spot in line with the first".into());
    }
    match tool {
        Tool::Rectangle => fit().ok_or_else(|| "Second spot in line with the first".to_string()),
        _ => Ok(([a, b], None)),
    }
}

/// The two spots refitted to the FFT from where they are: as two spots of one lattice, fitted
/// from many of its spots; failing that, each snapped to the spot nearest it.
fn refit(map: &fsb_engine::lattice::FftMap, g: [[f64; 2]; 2]) -> Result<[[f64; 2]; 2], String> {
    // Any kind of lattice: no symmetry is held, and the spots keep their own indices.
    let seed = Seed::indexed(LatticeKind::Oblique, (g[0], (1, 0)), (g[1], (0, 1)));
    fitted(map, &seed, 1).or_else(|e| {
        let snap = |q: [f64; 2]| map.snap(q, 3.0, CLICK_RATIO).map(|p| p.freq);
        match (snap(g[0]), snap(g[1])) {
            (Some(a), Some(b)) if !fft_spots::in_line(a, b) => Ok([a, b]),
            _ => Err(e),
        }
    })
}

/// The window's extras for Strain (GPA).
pub(crate) const FILTER_UI: FilterUi = FilterUi {
    id: "gpa",
    edit: Some("Edit spots"),
    every_frame: Some(App::gpa_follow),
    step: Some(App::gpa_step),
    rows: Some(App::gpa_rows),
    fft_input: Some(App::gpa_input_fft),
    fft_marks: Some(App::gpa_marks),
    ..FilterUi::NONE
};

impl App {
    fn gpa_open(&self) -> Option<OpenLayer> {
        self.open_layer().filter(|o| o.filter.id() == "gpa")
    }

    /// Each frame: when the Strain layer selected or its image changes, what is half done is
    /// given up.
    fn gpa_follow(&mut self) {
        let owner = self.gpa_open().map(|o| (o.id, o.k));
        self.layers.extras.gpa.follow(owner);
    }

    /// Each frame: keep the FFT used for snapping up to date, and place clicks that were waiting
    /// for it.
    fn gpa_step(&mut self, ctx: &egui::Context, input: Option<&Plane>) {
        let g = &mut self.layers.extras.gpa;
        match g.fft.keep_up(ctx, input, "strain fft") {
            Some(MapState::Ready) => {
                for (at, rho, tool) in std::mem::take(&mut g.pending) {
                    self.gpa_place(at, rho, tool);
                }
            }
            Some(MapState::Gone) => g.pending.clear(),
            Some(MapState::Working) | None => {}
        }
    }

    /// Place what the tool places at the spot nearest `at` (within `rho` spot half-widths).
    fn gpa_place(&mut self, at: [f64; 2], rho: f64, tool: Tool) {
        let Some(mut o) = self.gpa_open() else { return };
        let Some(map) = self.layers.extras.gpa.fft.get() else {
            self.layers.extras.gpa.pending.push((at, rho, tool));
            return;
        };
        let Some(p) = map.snap(at, rho, CLICK_RATIO) else { return };
        let g = &mut self.layers.extras.gpa;
        g.note = None;
        let placed = match (tool, g.first.take()) {
            (Tool::Hexagon, _) => Some(fft_spots::hexagon_from(&map, p.freq)),
            (_, None) => {
                g.first = Some(p.freq);
                g.note = Some("Second spot".into());
                None
            }
            (_, Some(a)) => match second_spot(tool, a, p.freq, || fft_spots::lattice_from_pair(&map, a, p.freq).map(|(_, b, failed)| (b, failed))) {
                Ok(placed) => Some(placed),
                Err(why) => {
                    g.first = Some(a);
                    g.note = Some(why);
                    None
                }
            },
        };
        if let Some((spots, failed)) = placed {
            g.note = failed;
            g.tool = Tool::Spots;
            o.vals[SPOTS] = gpa::spots_value(spots);
            self.apply_settings(&o, Touched::SET);
        }
    }

    /// Refit the two spots to this image's FFT. True if they were.
    fn gpa_fit(&mut self, o: &mut OpenLayer) -> bool {
        let (Some(map), Some(g)) = (self.layers.extras.gpa.fft.get(), gpa::spots(&o.vals)) else { return false };
        match refit(&map, g) {
            Ok(g) => {
                o.vals[SPOTS] = gpa::spots_value(g);
                self.layers.extras.gpa.note = None;
                true
            }
            Err(e) => {
                self.layers.extras.gpa.note = Some(e);
                false
            }
        }
    }

    /// A press, drag or click on the FFT of the Strain layer's input. True if it was used, so
    /// that the FFT doesn't pan or take a mark.
    fn gpa_input_fft(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, m: &FftImage, v: &FftView) -> bool {
        let Some(mut o) = self.gpa_open() else { return false };
        let f = Frame { rect, view: v, unit: unit_of(m) };
        let spots = gpa::spots(&o.vals);
        let radius = spots.map_or(0.0, |g| gpa::mask_radius(g, o.vals[MASK].num()));
        let over = |q: Pos2| spots.and_then(|g| hit(&g, &f, radius, q));
        let press = ui.input(|i| i.pointer.press_origin());
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(i) = press.filter(|q| rect.contains(*q)).and_then(over) {
                self.layers.extras.gpa.grab = Some(i);
            }
        }
        if let Some(i) = self.layers.extras.gpa.grab {
            let ended = resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down());
            let q = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.hover_pos()));
            if let (Some(q), Some(mut g)) = (q, spots) {
                // Let go: onto the spot under it, if there is one.
                let snapped = ended.then(|| self.layers.extras.gpa.fft.get().and_then(|map| fft_spots::snap_under(&map, &f, q))).flatten();
                g[i] = snapped.map_or_else(|| f.at(q), |p| p.freq);
                o.vals[SPOTS] = gpa::spots_value(g);
            }
            self.apply_settings(&o, Touched { changed: q.is_some(), dragging: !ended, released: ended });
            if ended {
                self.layers.extras.gpa.grab = None;
            }
            return true;
        }
        if resp.clicked() {
            let Some(q) = resp.interact_pointer_pos() else { return true };
            if over(q).is_some() {
                return true;
            }
            let rho = fft_spots::reach(self.layers.extras.gpa.fft.get().as_deref(), &f);
            let tool = self.layers.extras.gpa.tool;
            self.gpa_place(f.at(q), rho, tool);
            return true;
        }
        // Over a spot, a press is the start of a drag: don't let it pan.
        press.is_some_and(|q| rect.contains(q) && over(q).is_some()) && resp.is_pointer_button_down_on()
    }

    /// What Strain draws over an FFT in the pane `rect`, in cycles per image pixel, while it is
    /// the selected layer: its two spots, each with the mask's circle round it and its number,
    /// kept for pictures. `pointer` is where the pointer is over the pane.
    fn gpa_marks(&self, rect: Rect, m: &FftImage, v: &FftView, pointer: Option<Pos2>) -> Option<Marks> {
        let o = self.gpa_open()?;
        let f = Frame { rect, view: v, unit: unit_of(m) };
        let mut out = Marks::default();
        let spots = gpa::spots(&o.vals);
        let radius = spots.map_or(0.0, |g| gpa::mask_radius(g, o.vals[MASK].num()));
        if let Some(g) = spots {
            let colours = contrast_colours(self.pic.disp.shown(Slot::Fft), 2);
            for (i, at) in g.iter().enumerate() {
                out.add(true, scene::shape(ShapeKind::Circle, &[*at, [at[0] + radius, at[1]]], colours[i], 1.4, false));
                // Its number, by the circle's upper right.
                let by = [at[0] + 0.7 * radius, at[1] - 0.7 * radius];
                out.keep(Mark::Label { at: by, text: format!("{}", i + 1), size: 11.5, colour: Color32::WHITE, place: Place::UpRight { by: 3.0 }, frame: LabelBox { inset: [3.0, 1.0], grow: [6.0, 2.0], rounding: 3.0, shade: 160 } });
            }
        }
        let white = |width: f32| Pen::plain(width, Color32::WHITE);
        // The first spot, waiting for the second.
        if let Some(a) = self.layers.extras.gpa.first {
            out.live(Mark::Circle { centre: a, radius: Radius::Points(6.0), pen: white(1.4) });
        }
        // Under the pointer: the spot and its spacing, or what a click would snap to.
        let Some(q) = pointer else { return Some(out) };
        let label = match spots.and_then(|g| hit(&g, &f, radius, q).map(|i| g[i])) {
            Some(at) => {
                let (d, ang) = spacing_and_angle(at);
                Some(fft_spots::spacing_label(at, d, ang, &o.info))
            }
            None => self.layers.extras.gpa.fft.get().and_then(|map| {
                let p = fft_spots::snap_under(&map, &f, q)?;
                out.live(Mark::Circle { centre: p.freq, radius: Radius::Points(((radius * f.per_freq()) as f32).max(4.0)), pen: white(1.0) });
                Some(fft_spots::spacing_label(p.freq, p.d, p.angle_deg, &o.info))
            }),
        };
        if let Some(label) = label {
            out.live(label);
        }
        Some(out)
    }

    /// The settings bar: the two spots, what a click on the FFT places, Fit, and the Reference
    /// row. Returns true if the settings changed.
    pub(crate) fn gpa_rows(&mut self, ui: &mut egui::Ui, o: &mut OpenLayer) -> bool {
        let p = self.pal;
        let small = |t: &str| RichText::new(t).size(12.0);
        let mut edited = false;
        let spots = gpa::spots(&o.vals);
        // Off with spots: carried from the last image, waiting for Fit on this one's.
        let off = self.layers.row(o.k, o.id).is_some_and(|l| !l.on);
        if let Some(g) = spots {
            let colours = contrast_colours(self.pic.disp.shown(Slot::Fft), 2);
            for (i, at) in g.iter().enumerate() {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 5.0, colours[i]);
                    ui.painter().circle_stroke(r.center(), 5.0, Stroke::new(1.0, outline_colour(colours[i])));
                    ui.label(small(&format!("{}", i + 1)).color(p.text));
                    let (d, ang) = spacing_and_angle(*at);
                    ui.label(small(&format!("{}  {:.1}°", spacing_text(d, &o.info), ang)).color(p.text2));
                });
            }
        }
        let mut fit = false;
        ui.horizontal(|ui| {
            for t in Tool::ALL {
                let g = &mut self.layers.extras.gpa;
                let r = ui.selectable_label(g.tool == t, small(t.name()));
                if r.clicked() {
                    g.tool = t;
                    g.first = None;
                    g.note = None;
                }
                self.layers.note_rect(format_args!("gpa_{}", t.name().trim_start_matches("+ ").to_lowercase()), r.rect);
            }
            ui.separator();
            let button = if off && spots.is_some() { egui::Button::new(small("Fit").color(Color32::WHITE)).fill(p.accent) } else { egui::Button::new(small("Fit")) };
            let r = ui.add_enabled(spots.is_some(), button);
            self.layers.note_rect("gpa_fit", r.rect);
            fit = r.clicked();
        });
        if fit && self.gpa_fit(o) {
            edited = true;
            // Fitted on this image: the filter goes on.
            if off && self.layers.row(o.k, o.id).is_some() {
                self.layers.switch_row(o.k, o.id, true);
                self.layers.dirty = true;
            }
        }
        if let Some(n) = &self.layers.extras.gpa.note {
            ui.label(small(n).color(p.text3));
        }
        let set = area_of(&o.vals);
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(small("Reference").color(p.text2));
            let g = &mut self.layers.extras.gpa;
            if ui.selectable_label(set.is_none() && !g.armed, small("Whole image")).clicked() {
                g.armed = false;
                g.drawing = None;
                if set.is_some() {
                    o.vals[REFERENCE] = Value::Weights(vec![]);
                    edited = true;
                }
            }
            if ui.selectable_label(set.is_some() || g.armed, small("Area")).clicked() {
                g.armed = true;
            }
            if g.armed {
                ui.label(small("Drag on the image").color(p.text3));
            } else if let Some(r) = set {
                ui.label(small(&format!("{:.0} × {:.0} px", (r[2] - r[0]) * o.info.w as f64, (r[3] - r[1]) * o.info.h as f64)).color(p.text2));
            }
        });
        edited
    }

    /// A drag on the image while Area is armed draws the reference area. True if it took the
    /// drag, so the image doesn't pan.
    pub(crate) fn gpa_reference_input(&mut self, ui: &egui::Ui, resp: &egui::Response, pane: &ImagePane) -> bool {
        if !pane.main || !self.layers.extras.gpa.armed {
            return false;
        }
        let Some(mut o) = self.gpa_open() else {
            let g = &mut self.layers.extras.gpa;
            g.armed = false;
            g.drawing = None;
            return false;
        };
        let at = |q: Pos2| {
            let v = pane.view.to_image(pane.rect, q);
            [v.x as f64, v.y as f64]
        };
        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(q) = ui.input(|i| i.pointer.press_origin()).filter(|q| pane.rect.contains(*q)) {
                self.layers.extras.gpa.drawing = Some((at(q), at(q)));
            }
        }
        let Some((a, _)) = self.layers.extras.gpa.drawing else {
            // Armed, not yet drawing: a press here is the start of the drag, not a pan.
            return resp.is_pointer_button_down_on();
        };
        if let Some(q) = resp.interact_pointer_pos() {
            self.layers.extras.gpa.drawing = Some((a, at(q)));
        }
        let ended = resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down());
        if ended {
            let g = &mut self.layers.extras.gpa;
            if let Some((a, b)) = g.drawing.take() {
                // At least a few pixels each way, or it was a click.
                if (a[0] - b[0]).abs() >= 4.0 && (a[1] - b[1]).abs() >= 4.0 {
                    g.armed = false;
                    o.vals[REFERENCE] = Value::Weights(fractions(a, b, pane.w, pane.h).to_vec());
                    self.apply_settings(&o, Touched::SET);
                }
            }
        }
        true
    }

    /// What Strain (GPA) draws over an image `w` by `h` pixels in the main area while it is the
    /// selected layer, in image pixels. The reference area set is kept for pictures; the one
    /// being drawn is not.
    pub(crate) fn gpa_reference_marks(&self, w: usize, h: usize) -> Option<Marks> {
        let o = self.gpa_open()?;
        let (w, h) = (w as f64, h as f64);
        let (corners, kept) = match (self.layers.extras.gpa.drawing, area_of(&o.vals)) {
            (Some((a, b)), _) => ([a, b], false),
            (None, Some(r)) => ([[r[0] * w, r[1] * h], [r[2] * w, r[3] * h]], true),
            (None, None) => return None,
        };
        let colour = crate::colours::contrast_colour(self.pic.disp.shown(Slot::Image));
        let mut out = Marks::default();
        out.add(kept, scene::shape(ShapeKind::Rect, &corners, colour, 1.4, false));
        // Its name, over the top-left corner.
        let at = [corners[0][0].min(corners[1][0]), corners[0][1].min(corners[1][1])];
        let frame = LabelBox { inset: [3.0, 1.0], grow: [6.0, 3.0], rounding: 2.0, shade: 170 };
        out.add(kept, [Mark::Label { at, text: "Reference".into(), size: 11.5, colour: Color32::WHITE, place: Place::Above { gap: 5.0, margin: 2.0 }, frame }]);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drawn_area_is_stored_in_order_and_inside_the_image() {
        // Drawn from the bottom right to the top left, partly off the image.
        assert_eq!(fractions([150.0, 90.0], [-20.0, 10.0], 100, 100), [0.0, 0.1, 1.0, 0.9]);
        assert_eq!(fractions([25.0, 50.0], [75.0, 100.0], 100, 200), [0.25, 0.25, 0.75, 0.5]);
        let vals = vec![Value::Choice(2), Value::Num(0.1), Value::Weights(vec![]), Value::Num(0.0), Value::Weights(vec![0.1, 0.2, 0.3, 0.4])];
        assert_eq!(area_of(&vals), Some([0.1, 0.2, 0.3, 0.4]));
        let none = vec![Value::Choice(2), Value::Num(0.1), Value::Weights(vec![]), Value::Num(0.0), Value::Weights(vec![])];
        assert_eq!(area_of(&none), None);
    }

    #[test]
    fn two_spots_come_from_two_clicks_not_in_line() {
        let (a, b) = ([0.1, 0.0], [0.03, 0.12]);
        let none = || -> Option<([[f64; 2]; 2], Option<String>)> { panic!("+ Spots fits nothing") };
        // + Spots: the two spots as clicked, in order.
        assert_eq!(second_spot(Tool::Spots, a, b, none), Ok(([a, b], None)));
        // In line with the first, or the first again: refused, for either tool.
        assert!(second_spot(Tool::Spots, a, [-0.2, 0.001], none).is_err());
        assert!(second_spot(Tool::Rectangle, a, a, || Some(([a, b], None))).is_err());
        // + Rectangle: what the fit gives.
        let fitted = [[0.1, 0.0], [0.0, 0.12]];
        assert_eq!(second_spot(Tool::Rectangle, a, b, || Some((fitted, None))), Ok((fitted, None)));
    }

    #[test]
    fn a_spot_is_held_within_its_mask_or_near_its_centre() {
        let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(400.0, 400.0));
        // One cycle per pixel from the centre to the pane's edge: 200 points per cycle per pixel.
        let view = FftView { span: 1.0, centre: [0.0, 0.0] };
        let f = Frame { rect, view: &view, unit: 1.0 };
        assert!((f.per_freq() - 200.0).abs() < 1e-9);
        let g = [[0.25, 0.0], [0.0, 0.25]];
        assert_eq!(hit(&g, &f, 0.05, f.to_screen([0.25, 0.0])), Some(0));
        // 8 points out, inside a mask of 10 points.
        assert_eq!(hit(&g, &f, 0.05, f.to_screen([0.0, 0.25]) + egui::vec2(8.0, 0.0)), Some(1));
        // With a small mask, a few points still do; further out, nothing.
        assert_eq!(hit(&g, &f, 0.001, f.to_screen([0.0, 0.25]) + egui::vec2(6.0, 0.0)), Some(1));
        assert_eq!(hit(&g, &f, 0.001, f.to_screen([0.0, 0.25]) + egui::vec2(9.0, 0.0)), None);
        // Its mirror is not a spot of Strain's.
        assert_eq!(hit(&g, &f, 0.05, f.to_screen([-0.25, 0.0])), None);
    }

    #[test]
    fn half_done_placing_is_given_up_on_another_layer_or_image() {
        let mut g = GpaUi::default();
        g.follow(Some((5, (1, 0))));
        g.first = Some([0.1, 0.0]);
        g.armed = true;
        g.follow(Some((5, (1, 0))));
        assert!(g.first.is_some() && g.armed, "the same layer and image keep it");
        g.follow(Some((5, (2, 0))));
        assert!(g.first.is_none() && !g.armed);
        g.grab = Some(1);
        g.follow(None);
        assert!(g.grab.is_none(), "deselected");
    }
}
