//! Components found by PCA or NMF, drawn the same way wherever they are shown: the scree plot
//! (each component's share on a log scale; Patch-PCA and the spectrum view) and the strip of the
//! components' pictures to pick from (the 4D and spectrum views).

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};

use crate::style::Pal;

/// The scree plot, `size` big: each component's share as a bar on a log scale, the first `used`
/// in the accent colour, a line after the `suggested` count (0: none). The count up to the bar
/// clicked, if one was.
pub(crate) fn scree_plot(ui: &mut egui::Ui, p: &Pal, scree: &[f64], used: usize, suggested: usize, size: Vec2) -> Option<usize> {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let area = Rect::from_min_max(rect.min + Vec2::new(0.0, 2.0), rect.max - Vec2::new(0.0, 2.0));
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, p.bgv);
    let n = scree.len();
    if n == 0 {
        return None;
    }
    let logs: Vec<f64> = scree.iter().map(|v| v.max(1e-12).log10()).collect();
    let (lo, hi) = logs.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let span = (hi - lo).max(1e-6);
    let bw = area.width() / n as f32;
    for (i, v) in logs.iter().enumerate() {
        let t = (((v - lo) / span) as f32 * 0.92 + 0.08) * area.height();
        let x = area.left() + i as f32 * bw;
        let bar = Rect::from_min_max(Pos2::new(x + 0.5, area.bottom() - t), Pos2::new(x + bw.max(1.5) - 0.5, area.bottom()));
        painter.rect_filled(bar, 0.0, if i < used { p.accent } else { p.text3 });
    }
    if suggested > 0 && suggested <= n {
        let x = area.left() + suggested as f32 * bw;
        painter.line_segment([Pos2::new(x, area.top()), Pos2::new(x, area.bottom())], Stroke::new(1.0, p.text2));
    }
    let at = |q: Pos2| (((q.x - area.left()) / bw).floor().max(0.0) as usize + 1).min(n);
    let resp = match resp.hover_pos() {
        Some(q) => {
            let c = at(q);
            resp.on_hover_text(format!("Component {c}: {:.3} %", scree[c - 1] * 100.0))
        }
        None => resp,
    };
    if resp.clicked() { resp.interact_pointer_pos().map(at) } else { None }
}

/// The components' pictures in a row across `rect`, scrolling left and right, each with its
/// number and share (a fraction): the one `shown` outlined, the first `marked` (those used)
/// outlined thinly in the accent colour. The one clicked, if one was.
#[allow(dead_code)]
pub(crate) fn strip(ui: &mut egui::Ui, rect: Rect, p: &Pal, id: &str, tex: &[egui::TextureHandle], share: &[f64], shown: Option<usize>, marked: usize) -> Option<usize> {
    let side = (rect.height() - 22.0).max(24.0);
    let mut clicked = None;
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink2(egui::vec2(8.0, 3.0))), |ui| {
        egui::ScrollArea::horizontal().id_salt(id).auto_shrink([false, false]).show(ui, |ui| {
            ui.horizontal(|ui| {
                for (i, t) in tex.iter().enumerate() {
                    let on = shown == Some(i);
                    ui.vertical(|ui| {
                        let (sq, resp) = ui.allocate_exact_size(egui::vec2(side, side), Sense::click());
                        ui.painter().image(t.id(), sq, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                        if on || i < marked {
                            ui.painter().rect_stroke(sq, 0.0, Stroke::new(if on { 2.0 } else { 1.0 }, if on { p.text } else { p.accent }), egui::StrokeKind::Outside);
                        }
                        if resp.clicked() {
                            clicked = Some(i);
                        }
                        let pc = share.get(i).copied().unwrap_or(0.0) * 100.0;
                        ui.label(RichText::new(format!("{}  {pc:.1} %", i + 1)).size(10.5).color(if on { p.text } else { p.text2 }));
                    });
                }
            });
        });
    });
    clicked
}
