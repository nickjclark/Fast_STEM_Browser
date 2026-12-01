//! The views a selected layer offers of its own, beside Before and After (`Filter::views`). Each
//! is drawn here by code made for it:
//! - Peaks: the layer's input with the peaks ringed, in a colour that stands out against the
//!   colour map. The rings follow the peak settings as they move.
//! - Component maps: the image the patches are cut from, dimmed, with every patch centre coloured
//!   by how much of one component it has, as in the Python app. Arrows at the top left step
//!   through the components.
//! - Components: the components and example patches, large, with the variance plot. A click keeps
//!   the components up to the one clicked.

use fsb_engine::{Colormap, ResultId};
use fsb_engine::graph::BoxId;
use fsb_engine::layers::{ViewKind, pca_layer};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Stroke, Vec2};

use super::tool_plots;
use super::Touched;
use crate::App;
use crate::picture::compare::ViewMode;
use crate::picture::display::Slot;

/// Below this radius on screen, in points, peaks are drawn as dots instead of rings.
const RING_SMALLEST: f32 = 2.5;
/// At most this many marks are drawn; past it, every n-th.
const MOST_MARKS: usize = 8000;

/// Dots this small, often hundreds of thousands, painted into one picture of `rect` at `ppp`
/// pixels a point: each (centre, half its side in points, colour), later ones over earlier ones.
/// Drawn one by one they were up to 200,000 shapes a frame, and every n-th past that.
fn dots_picture(rect: Rect, ppp: f32, dots: &[(Pos2, f32, Color32)]) -> egui::ColorImage {
    let (w, h) = (((rect.width() * ppp).round() as usize).max(1), ((rect.height() * ppp).round() as usize).max(1));
    let mut rgba = vec![0u8; w * h * 4];
    for (q, half, c) in dots {
        let (cx, cy, r) = ((q.x - rect.min.x) * ppp, (q.y - rect.min.y) * ppp, (half * ppp).max(0.5));
        let span = |a: f32, n: usize| (((a - r).floor().max(0.0)) as usize, ((a + r).ceil().max(0.0) as usize).min(n));
        let ((x0, x1), (y0, y1)) = (span(cx, w), span(cy, h));
        for y in y0..y1 {
            for x in x0..x1 {
                rgba[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&c.to_array());
            }
        }
    }
    egui::ColorImage::from_rgba_premultiplied([w, h], &rgba)
}

/// What a dots picture shows, to keep it while that stays the same.
fn dots_key(parts: &[u64]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    parts.hash(&mut h);
    h.finish()
}

/// The key of the peaks' dots picture: which peaks (their number, never their address), in which
/// colour, seen how (`view`).
fn marks_dots_key(points: ResultId, colour: Color32, view: &[u64]) -> u64 {
    let mut parts = vec![0, points.get(), u32::from_ne_bytes(colour.to_array()) as u64];
    parts.extend(view);
    dots_key(&parts)
}

/// The key of a component map's dots picture: which maps (their number), which component, in which
/// colour map (which map it is, never where its table sits), seen how (`view`).
fn maps_dots_key(maps: ResultId, component: usize, map: Colormap, view: &[u64]) -> u64 {
    let mut parts = vec![1, maps.get(), component as u64, map.gpu_row() as u64];
    parts.extend(view);
    dots_key(&parts)
}

/// A colour for marks that stands out against every colour of `map`: of a few strong colours,
/// the one furthest (in OKLab) from the nearest colour of the map. Worked out once for each map
/// and direction, then kept: it is asked for every frame.
pub(crate) fn contrast_colour(map: Colormap) -> Color32 {
    static KEPT: std::sync::OnceLock<Vec<std::sync::OnceLock<Color32>>> = std::sync::OnceLock::new();
    let kept = KEPT.get_or_init(|| (0..Colormap::gpu_rows()).map(|_| std::sync::OnceLock::new()).collect());
    *kept[map.gpu_row() as usize].get_or_init(|| find_contrast_colour(map))
}

fn find_contrast_colour(map: Colormap) -> Color32 {
    let lut = map.lut();
    let samples: Vec<[f32; 3]> = (0..32).map(|i| oklab(lut[i * (lut.len() - 1) / 31])).collect();
    let candidates = [[0u8, 255, 255], [255, 0, 255], [60, 255, 60], [255, 255, 0], [255, 60, 40], [40, 130, 255], [255, 255, 255]];
    let best = candidates
        .iter()
        .map(|c| {
            let q = oklab(*c);
            let nearest = samples.iter().map(|s| ((s[0] - q[0]).powi(2) + (s[1] - q[1]).powi(2) + (s[2] - q[2]).powi(2)).sqrt()).fold(f32::INFINITY, f32::min);
            (nearest, *c)
        })
        .fold((f32::NEG_INFINITY, candidates[0]), |a, b| if b.0 > a.0 { b } else { a });
    Color32::from_rgb(best.1[0], best.1[1], best.1[2])
}

/// `n` colours for overlays drawn together, each as far as possible (in OKLab) from the colour map
/// and from the colours chosen before it. Chosen one at a time from a grid over the sRGB colours,
/// kept light enough to read, so the first colours don't change when more are asked for. Draw
/// each with a thin outline (`shapes::outline_colour`) for the contrast colour alone can't give.
/// The longest list asked for of each map and direction is kept, and a shorter one is its start.
pub(crate) fn contrast_colours(map: Colormap, n: usize) -> Vec<Color32> {
    static KEPT: std::sync::Mutex<Vec<Vec<Color32>>> = std::sync::Mutex::new(Vec::new());
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if kept.is_empty() {
        kept.resize(Colormap::gpu_rows() as usize, Vec::new());
    }
    let list = &mut kept[map.gpu_row() as usize];
    if list.len() < n {
        *list = find_contrast_colours(map, n);
    }
    list[..n].to_vec()
}

fn find_contrast_colours(map: Colormap, n: usize) -> Vec<Color32> {
    let lut = map.lut();
    let mut avoid: Vec<[f32; 3]> = (0..32).map(|i| oklab(lut[i * (lut.len() - 1) / 31])).collect();
    const STEPS: [u8; 5] = [0, 64, 128, 192, 255];
    let grid: Vec<([u8; 3], [f32; 3])> = (0..125)
        .map(|i| [STEPS[i / 25], STEPS[i / 5 % 5], STEPS[i % 5]])
        .map(|c| (c, oklab(c)))
        .filter(|(_, q)| q[0] > 0.55)
        .collect();
    let dist = |a: &[f32; 3], b: &[f32; 3]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let best = grid
            .iter()
            .map(|(c, q)| (avoid.iter().map(|a| dist(a, q)).fold(f32::INFINITY, f32::min), *c, *q))
            .fold((f32::NEG_INFINITY, [255u8, 255, 255], [1.0f32, 0.0, 0.0]), |a, b| if b.0 > a.0 { b } else { a });
        out.push(Color32::from_rgb(best.1[0], best.1[1], best.1[2]));
        avoid.push(best.2);
    }
    out
}

/// sRGB to OKLab.
fn oklab(c: [u8; 3]) -> [f32; 3] {
    let lin = |v: u8| {
        let x = v as f32 / 255.0;
        if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
    };
    let (r, g, b) = (lin(c[0]), lin(c[1]), lin(c[2]));
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s, 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s, 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s]
}

impl App {
    /// The selected layer is switched off, so its own views have nothing current to show.
    fn selected_off(&self) -> bool {
        let Some(id) = self.layers.selected_one() else { return false };
        self.layers.active_stack().is_some_and(|st| st.layers.iter().any(|l| l.id == id && !l.on))
    }

    /// The label over the main area in a view of the layer's own, if it is one.
    pub(crate) fn layer_view_label(&self) -> Option<String> {
        let ViewMode::Layer(k) = self.layers.cmp.mode else { return None };
        let id = self.layers.selected_one()?;
        if self.selected_off() {
            return Some("Filter off".to_string());
        }
        let data = self.layers.extras.shown_for(id, self.layers.source.as_ref().map(|x| x.id));
        Some(match k {
            ViewKind::Marks => match data.as_ref().and_then(|d| d.data.marks.as_ref()) {
                Some(m) => m.text.clone(),
                None => "Finding peaks…".to_string(),
            },
            ViewKind::Maps => "Component map".to_string(),
            ViewKind::Tiles => "Components".to_string(),
        })
    }

    /// Over the main area's Before picture: the peaks or a component map, in those views.
    pub(crate) fn layer_view_draw(&mut self, ui: &egui::Ui, rect: Rect, origin: Pos2, zoom: f32) {
        let ViewMode::Layer(kind) = self.layers.cmp.mode else { return };
        let Some(id) = self.layers.selected_one() else { return };
        if self.selected_off() {
            return;
        }
        let Some(shown) = self.layers.extras.shown_for(id, self.layers.source.as_ref().map(|x| x.id)) else { return };
        let painter = ui.painter_at(rect);
        let at = |p: [f32; 2]| origin + Vec2::new(p[0] * zoom, p[1] * zoom);
        let ppp = ui.ctx().pixels_per_point();
        let view = [origin.x.to_bits() as u64, origin.y.to_bits() as u64, zoom.to_bits() as u64, rect.min.x.to_bits() as u64, rect.min.y.to_bits() as u64, rect.max.x.to_bits() as u64, rect.max.y.to_bits() as u64, ppp.to_bits() as u64];
        let mut picture = |key: u64, dots: &dyn Fn() -> Vec<(Pos2, f32, Color32)>| {
            let cached = self.layers.extras.dots.as_ref().filter(|(k, _)| *k == key).map(|(_, t)| t.id());
            let tex = match cached {
                Some(t) => t,
                None => {
                    let t = ui.ctx().load_texture("layer view dots", dots_picture(rect, ppp, &dots()), egui::TextureOptions::NEAREST);
                    let id = t.id();
                    self.layers.extras.dots = Some((key, t));
                    id
                }
            };
            painter.image(tex, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        };
        match kind {
            ViewKind::Marks => {
                let Some(m) = &shown.data.marks else { return };
                let colour = contrast_colour(self.disp.shown(Slot::Image));
                let inside: Vec<Pos2> = m.points.iter().map(|p| at(*p)).filter(|q| rect.expand(20.0).contains(*q)).collect();
                let r = m.radius * zoom;
                if r < RING_SMALLEST {
                    // Zoomed out: rings would run into each other, so every peak is a dot, which
                    // still shows where there are peaks and where there are none.
                    picture(marks_dots_key(m.id, colour, &view), &|| {
                        let mut d: Vec<(Pos2, f32, Color32)> = inside.iter().map(|q| (*q, 2.0, Color32::from_black_alpha(170))).collect();
                        d.extend(inside.iter().map(|q| (*q, 1.1, colour)));
                        d
                    });
                } else {
                    let step = inside.len().div_ceil(MOST_MARKS).max(1);
                    for q in inside.iter().step_by(step) {
                        painter.circle_stroke(*q, r.min(40.0), Stroke::new(3.0, Color32::from_black_alpha(170)));
                        painter.circle_stroke(*q, r.min(40.0), Stroke::new(1.4, colour));
                    }
                }
                // What one patch covers, round the peak under the pointer.
                if let (Some(side), Some(ptr)) = (m.square, ui.input(|i| i.pointer.hover_pos()).filter(|q| rect.contains(*q))) {
                    let near = inside.iter().min_by(|a, b| a.distance_sq(ptr).total_cmp(&b.distance_sq(ptr)));
                    if let Some(c) = near.filter(|c| c.distance(ptr) < (side * zoom * 0.5).max(12.0)) {
                        let sq = Rect::from_center_size(*c, Vec2::splat(side * zoom));
                        if m.round {
                            painter.circle_stroke(*c, side * zoom * 0.5, Stroke::new(3.0, Color32::from_black_alpha(170)));
                            painter.circle_stroke(*c, side * zoom * 0.5, Stroke::new(1.2, Color32::WHITE));
                        } else {
                            painter.rect_stroke(sq, 0.0, Stroke::new(3.0, Color32::from_black_alpha(170)), egui::StrokeKind::Middle);
                            painter.rect_stroke(sq, 0.0, Stroke::new(1.2, Color32::WHITE), egui::StrokeKind::Middle);
                        }
                        let t = format!("one patch, {side:.0} px");
                        painter.text(sq.left_top() + Vec2::new(0.0, -3.0), egui::Align2::LEFT_BOTTOM, t, egui::FontId::proportional(11.0), Color32::WHITE);
                    }
                }
            }
            ViewKind::Maps => {
                let Some(maps) = &shown.data.maps else {
                    return;
                };
                let n = maps.weights.len();
                if n == 0 {
                    return;
                }
                let c = self.layers.extras.map_component.min(n - 1);
                let w = &maps.weights[c];
                let top = w.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-12);
                let map = self.disp.shown(Slot::ImageResidual);
                // Zero in the middle of the map, the largest weight at one end.
                let look = fsb_engine::Look { map, lo: -top, hi: top, gamma: 1.0, mode: fsb_engine::Mode::Diverging };
                painter.rect_filled(rect, 0.0, Color32::from_black_alpha(120));
                let r = (maps.dot * zoom).min(30.0);
                let inside: Vec<(Pos2, f32)> = maps.centres.iter().zip(w).map(|(p, v)| (at(*p), *v)).filter(|(q, _)| rect.expand(20.0).contains(*q)).collect();
                let colour_of = |v: f32| {
                    let k = look.rgb(v);
                    Color32::from_rgb(k[0], k[1], k[2])
                };
                if r < RING_SMALLEST {
                    // Zoomed out: a small square each, so that every patch still shows.
                    picture(maps_dots_key(maps.id, c, map, &view), &|| inside.iter().map(|(q, v)| (*q, (2.0 * r).max(1.6) / 2.0, colour_of(*v))).collect());
                } else {
                    let step = inside.len().div_ceil(MOST_MARKS).max(1);
                    for (q, v) in inside.iter().step_by(step) {
                        painter.circle_filled(*q, r, colour_of(*v));
                    }
                }
            }
            ViewKind::Tiles => {}
        }
    }

    /// The controls over a component map: which component, and its picture.
    pub(crate) fn map_controls(&mut self, ui: &mut egui::Ui, rect: Rect) {
        if self.layers.cmp.mode != ViewMode::Layer(ViewKind::Maps) {
            return;
        }
        let Some(id) = self.layers.selected_one() else { return };
        let Some(shown) = self.layers.extras.shown_for(id, self.layers.source.as_ref().map(|x| x.id)) else { return };
        let Some(maps) = &shown.data.maps else { return };
        let n = maps.weights.len();
        if n == 0 {
            return;
        }
        let c = self.layers.extras.map_component.min(n - 1);
        let picture = shown.tiles.first().and_then(|t| t.get(c)).map(|t| t.id());
        let area = Rect::from_min_size(rect.left_top() + Vec2::new(8.0, 58.0), Vec2::new(230.0, if picture.is_some() { 220.0 } else { 40.0 }));
        let mut chosen = c;
        ui.scope_builder(egui::UiBuilder::new().max_rect(area), |ui| {
            egui::Frame::NONE.fill(Color32::from_black_alpha(190)).corner_radius(4.0).inner_margin(6.0).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.small_button("◀").clicked() {
                        chosen = c.saturating_sub(1);
                    }
                    ui.label(RichText::new(format!("Component {} of {n}", c + 1)).size(12.0).color(Color32::WHITE));
                    if ui.small_button("▶").clicked() {
                        chosen = (c + 1).min(n - 1);
                    }
                });
                let share = maps.share.get(c).copied().unwrap_or(0.0) * 100.0;
                ui.label(RichText::new(format!("{share:.2} % of variance")).size(10.5).color(Color32::from_gray(210)));
                if let Some(t) = picture {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(150.0), egui::Sense::hover());
                    ui.painter().image(t, r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                }
            });
        });
        self.layers.extras.map_component = chosen;
    }

    /// The Components view: the variance plot, the components and example patches, large.
    pub(crate) fn tiles_view(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        ui.painter().rect_filled(rect, 0.0, p.bgv);
        let Some(mut o) = self.open_layer() else { return };
        let shown = self.layers.extras.shown_for(o.id, self.layers.source.as_ref().map(|x| x.id));
        let mut picked = None;
        ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink(14.0)), |ui| {
            egui::ScrollArea::vertical().id_salt("components view").auto_shrink([false, false]).show(ui, |ui| {
                if let Some((report, _, _)) = self.layers.engine.run_detail(BoxId(o.id)) {
                    if !report.scree.is_empty() {
                        if let Some(n) = crate::components::scree_plot(ui, &p, &report.scree, report.used, report.suggested, Vec2::new(ui.available_width(), 84.0)) {
                            picked = Some(tool_plots::TilePick::Keep(n));
                        }
                        ui.add_space(12.0);
                    }
                }
                let Some(shown) = shown else {
                    ui.label(RichText::new("Working…").size(12.0).color(p.text3));
                    return;
                };
                if let Some(n) = &shown.data.note {
                    ui.label(RichText::new(n).size(12.5).color(p.text2));
                    ui.add_space(8.0);
                }
                let kept = {
                    let chosen = o.vals.get(pca_layer::COMPONENTS_PARAM).map_or(f64::NAN, |v| v.num());
                    if chosen.is_nan() { self.layers.engine.run_detail(BoxId(o.id)).map_or(0, |d| d.0.used) } else { chosen as usize }
                };
                for (g, tex) in shown.data.tiles.iter().zip(&shown.tiles) {
                    if let Some(n) = tool_plots::tile_group_sized(ui, &p, g, tex, kept, 220.0) {
                        picked = Some(n);
                    }
                    ui.add_space(16.0);
                }
            });
        });
        if let Some(pick) = picked {
            pick.apply(&mut o.vals);
            self.apply_settings(&o, Touched::SET);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dots_are_painted_into_one_picture_later_ones_on_top() {
        let rect = Rect::from_min_size(Pos2::new(10.0, 10.0), Vec2::new(8.0, 4.0));
        let red = Color32::from_rgb(255, 0, 0);
        let im = dots_picture(rect, 2.0, &[(Pos2::new(12.0, 12.0), 1.0, Color32::BLACK), (Pos2::new(12.0, 12.0), 0.5, red), (Pos2::new(100.0, 100.0), 1.0, red)]);
        assert_eq!(im.size, [16, 8]);
        // The dot at (12, 12) is pixels 2 to 5; its middle is red, its edge black, the rest clear.
        assert_eq!(im.pixels[4 * 16 + 4], red);
        assert_eq!(im.pixels[2 * 16 + 2], Color32::BLACK);
        assert_eq!(im.pixels[7 * 16 + 15], Color32::TRANSPARENT);
    }

    #[test]
    fn several_overlay_colours_differ_from_the_map_and_each_other() {
        for m in Colormap::all() {
            let cs = contrast_colours(m, 4);
            assert_eq!(cs.len(), 4);
            // Asking for more keeps the first ones.
            assert_eq!(contrast_colours(m, 2), cs[..2]);
            let q: Vec<[f32; 3]> = cs.iter().map(|c| oklab([c.r(), c.g(), c.b()])).collect();
            for i in 0..4 {
                for j in 0..i {
                    let d = ((q[i][0] - q[j][0]).powi(2) + (q[i][1] - q[j][1]).powi(2) + (q[i][2] - q[j][2]).powi(2)).sqrt();
                    assert!(d > 0.1, "{}: colours {i} and {j} are close ({d})", m.name());
                }
            }
        }
    }

    #[test]
    fn kept_contrast_colours_are_the_ones_worked_out() {
        for m in Colormap::all().flat_map(|m| [m, m.with_reversed(true)]) {
            // Asked for twice, and in a longer list after a shorter one and the other way round.
            assert_eq!(contrast_colour(m), find_contrast_colour(m), "{}", m.key());
            assert_eq!(contrast_colour(m), find_contrast_colour(m), "{}", m.key());
            for n in [3, 1, 6, 0, 4] {
                assert_eq!(contrast_colours(m, n), find_contrast_colours(m, n), "{} {n}", m.key());
            }
        }
    }

    #[test]
    fn dots_pictures_are_kept_for_what_they_show_never_for_an_address() {
        let view = [1u64, 2, 3];
        let (maps, peaks) = (ResultId::fresh(), ResultId::fresh());
        // A change of colour map, or of its direction, draws the picture again: which map it is
        // counts, not where its table sits.
        assert_ne!(maps_dots_key(maps, 0, Colormap::ICEBURN, &view), maps_dots_key(maps, 0, Colormap::TORCH, &view));
        assert_ne!(maps_dots_key(maps, 0, Colormap::ICEBURN, &view), maps_dots_key(maps, 0, Colormap::ICEBURN.with_reversed(true), &view));
        // The same map asked for again keeps it, though asked for afresh.
        assert_eq!(maps_dots_key(maps, 0, Colormap::ICEBURN, &view), maps_dots_key(maps, 0, Colormap::from_key("Iceburn").unwrap(), &view));
        assert_ne!(maps_dots_key(maps, 0, Colormap::ICEBURN, &view), maps_dots_key(maps, 1, Colormap::ICEBURN, &view));
        // New maps or peaks, even with the same numbers in the same place in memory, are new.
        assert_ne!(maps_dots_key(maps, 0, Colormap::ICEBURN, &view), maps_dots_key(ResultId::fresh(), 0, Colormap::ICEBURN, &view));
        assert_ne!(marks_dots_key(peaks, Color32::RED, &view), marks_dots_key(ResultId::fresh(), Color32::RED, &view));
        assert_ne!(marks_dots_key(peaks, Color32::RED, &view), marks_dots_key(peaks, Color32::GREEN, &view));
        assert_ne!(marks_dots_key(peaks, Color32::RED, &view), marks_dots_key(peaks, Color32::RED, &[1, 2, 4]));
    }

    #[test]
    fn marks_stand_out_against_the_colour_map() {
        // Grey runs from black to white: a strong colour, not white.
        let grey = Colormap::all().find(|m| m.name().eq_ignore_ascii_case("gray") || m.name().eq_ignore_ascii_case("grey")).unwrap_or(Colormap::TORCH);
        assert_ne!(contrast_colour(grey), Color32::WHITE);
        // Every map gets some colour, and it is never one the map is made of.
        for m in Colormap::all() {
            let c = contrast_colour(m);
            let q = oklab([c.r(), c.g(), c.b()]);
            let nearest = m.lut().iter().map(|k| oklab(*k)).map(|s| ((s[0] - q[0]).powi(2) + (s[1] - q[1]).powi(2) + (s[2] - q[2]).powi(2)).sqrt()).fold(f32::INFINITY, f32::min);
            assert!(nearest > 0.05, "{}: {c:?} is close to the map ({nearest})", m.name());
        }
    }
}
