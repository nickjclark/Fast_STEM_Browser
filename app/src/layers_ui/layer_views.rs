//! The views a selected layer offers of its own, beside Before and After (`Filter::views`). Each
//! is drawn here by code made for it:
//! - Peaks: the layer's input with the peaks ringed, in a colour that stands out against the
//!   colour map. The rings follow the peak settings as they move.
//! - Component maps: the image the patches are cut from, dimmed, with every patch centre coloured
//!   by how much of one component it has, as in the Python app. Arrows at the top left step
//!   through the components.
//! - Components: the components and example patches, large, with the variance plot. A click keeps
//!   the components up to the one clicked.

use browse_core::Colormap;
use browse_core::layers::{ViewKind, pca_layer};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Stroke, Vec2};

use super::tool_plots;
use crate::App;
use crate::compare::ViewMode;
use crate::display::Slot;

/// Below this radius on screen, in points, peaks are drawn as dots instead of rings.
const RING_SMALLEST: f32 = 2.5;
/// At most this many dots are drawn; past it, every n-th.
const MOST_DOTS: usize = 200_000;
/// At most this many marks are drawn; past it, every n-th.
const MOST_MARKS: usize = 8000;

/// A colour for marks that stands out against every colour of `map`: of a few strong colours,
/// the one furthest (in OKLab) from the nearest colour of the map.
pub(crate) fn contrast_colour(map: Colormap) -> Color32 {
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
pub(crate) fn contrast_colours(map: Colormap, n: usize) -> Vec<Color32> {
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
        self.layers.active_stack().and_then(|st| st.layers.iter().find(|l| l.id == id)).is_some_and(|l| !l.on)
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
        match kind {
            ViewKind::Marks => {
                let Some(m) = &shown.data.marks else { return };
                let colour = contrast_colour(self.disp.shown(Slot::Image));
                let inside: Vec<Pos2> = m.points.iter().map(|p| at(*p)).filter(|q| rect.expand(20.0).contains(*q)).collect();
                let r = m.radius * zoom;
                if r < RING_SMALLEST {
                    // Zoomed out: rings would run into each other, so every peak is a dot, which
                    // still shows where there are peaks and where there are none.
                    let step = inside.len().div_ceil(MOST_DOTS).max(1);
                    for q in inside.iter().step_by(step) {
                        painter.rect_filled(Rect::from_center_size(*q, Vec2::splat(4.0)), 0.0, Color32::from_black_alpha(170));
                        painter.rect_filled(Rect::from_center_size(*q, Vec2::splat(2.2)), 0.0, colour);
                    }
                    if step > 1 {
                        let t = format!("1 in {step} drawn");
                        painter.text(rect.left_top() + Vec2::new(8.0, 56.0), egui::Align2::LEFT_TOP, t, egui::FontId::proportional(11.5), Color32::WHITE);
                    }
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
                let lut = self.disp.shown(Slot::ImageResidual).lut();
                painter.rect_filled(rect, 0.0, Color32::from_black_alpha(120));
                let r = (maps.dot * zoom).min(30.0);
                let inside: Vec<(Pos2, f32)> = maps.centres.iter().zip(w).map(|(p, v)| (at(*p), *v)).filter(|(q, _)| rect.expand(20.0).contains(*q)).collect();
                let small = r < RING_SMALLEST;
                let step = inside.len().div_ceil(if small { MOST_DOTS } else { MOST_MARKS }).max(1);
                for (q, v) in inside.iter().step_by(step) {
                    let t = (0.5 + 0.5 * v / top).clamp(0.0, 1.0);
                    let k = lut[(t * (lut.len() - 1) as f32).round() as usize];
                    let c = Color32::from_rgb(k[0], k[1], k[2]);
                    if small {
                        // Zoomed out: a small square each, so that every patch still shows.
                        painter.rect_filled(Rect::from_center_size(*q, Vec2::splat((2.0 * r).max(1.6))), 0.0, c);
                    } else {
                        painter.circle_filled(*q, r, c);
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
                if let Some((report, _, _)) = self.layers.engine.slow_detail(o.id) {
                    if !report.scree.is_empty() {
                        if let Some(n) = super::scree_plot(ui, &p, &report.scree, report.used, report.suggested) {
                            picked = Some(tool_plots::TilePick::Keep(n));
                        }
                        ui.add_space(12.0);
                    }
                }
                let Some(shown) = shown else {
                    ui.label(RichText::new("Working out…").size(12.0).color(p.text3));
                    return;
                };
                if let Some(n) = &shown.data.note {
                    ui.label(RichText::new(n).size(12.5).color(p.text2));
                    ui.add_space(8.0);
                }
                let kept = {
                    let chosen = o.vals.get(pca_layer::COMPONENTS_PARAM).map_or(f64::NAN, |v| v.num());
                    if chosen.is_nan() { self.layers.engine.slow_detail(o.id).map_or(0, |d| d.0.used) } else { chosen as usize }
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
            self.apply_settings(&o, (true, false, true));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
