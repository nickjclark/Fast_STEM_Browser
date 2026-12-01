//! The stack as nodes: the same filters as the list, from the image at the bottom to the result
//! at the top, with a wire on the left from each level a filter also reads (Mask, Blend,
//! Patch-PCA's patches) to that filter. Clicking a box selects its filter, as a row does; the
//! eye switches it on or off and × removes it. A first step towards the node tree:
//! a stack is a tree with no branches, shown another way.

use fsb_engine::layers::{ImageInfo, Layer};
use eframe::egui::{self, Pos2, Rect, Sense, Stroke, Vec2};

use super::{ORIGINAL, draw_eye};
use crate::App;
use crate::routing::click_row;

const BOX_H: f32 = 38.0;
const GAP: f32 = 14.0;
/// The gutter's lanes for the wires of second inputs, side by side.
const LANE: f32 = 6.0;
const LANES: usize = 4;
/// Room above the top box for the result's label.
const TOP: f32 = 18.0;

/// The wires of second inputs: for each switched-on layer (bottom first) that reads a level below
/// its own input, (that level, the layer's place in the stack).
pub(crate) fn wires(layers: &[Layer]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut level = 0;
    for (i, l) in layers.iter().enumerate() {
        if !l.on {
            continue;
        }
        if let Some(k) = l.filter.second_input(&l.params).filter(|k| *k < level) {
            out.push((k, i));
        }
        level += 1;
    }
    out
}

/// An arrowhead pointing along `dir` with its tip at `tip`.
fn arrow(painter: &egui::Painter, tip: Pos2, dir: Vec2, stroke: Stroke) {
    let d = dir.normalized() * 5.0;
    let side = Vec2::new(-d.y, d.x) * 0.6;
    painter.line_segment([tip, tip - d + side], stroke);
    painter.line_segment([tip, tip - d - side], stroke);
}

impl App {
    pub(super) fn layer_nodes(&mut self, ui: &mut egui::Ui, k: (u64, usize), info: &ImageInfo) {
        let p = self.pal;
        let Some(st) = self.layers.stacks.get(&k) else { return };
        let layers: Vec<Layer> = st.layers.clone();
        let n = layers.len();
        let ids: Vec<u64> = layers.iter().rev().map(|l| l.id).collect();
        let wires = wires(&layers);
        let gutter = 8.0 + LANE * wires.len().clamp(1, LANES) as f32;
        let height = TOP + (n + 1) as f32 * BOX_H + n as f32 * GAP;
        let (area, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
        let (x0, x1) = (area.left() + gutter, area.right() - 2.0);
        // Box `d` from the top: 0 the last filter, n the original image.
        let box_at = |d: usize| Rect::from_min_size(Pos2::new(x0, area.top() + TOP + d as f32 * (BOX_H + GAP)), Vec2::new((x1 - x0).max(40.0), BOX_H));
        let rect_of = |i: usize| box_at(n - 1 - i);
        let original = box_at(n);
        // The box each level comes out of: the original, then each layer switched on.
        let mut level_box = vec![original];
        level_box.extend(layers.iter().enumerate().filter(|(_, l)| l.on).map(|(i, _)| rect_of(i)));
        let selection = self.layers.selection();
        let painter = ui.painter().clone();
        let chain = Stroke::new(1.3, p.text3);
        // The chain: each box's result goes up into the next, and the top one is the result.
        let top = box_at(0);
        painter.text(Pos2::new(top.center().x, area.top() + 6.0), egui::Align2::CENTER_CENTER, "Result", egui::FontId::proportional(11.0), p.text2);
        for d in 0..=n {
            let b = box_at(d);
            let to = if d == 0 { Pos2::new(b.center().x, area.top() + 13.0) } else { box_at(d - 1).center_bottom() };
            painter.line_segment([b.center_top(), to], chain);
            arrow(&painter, to, Vec2::new(0.0, -1.0), chain);
        }
        // Second inputs: out of the level's box on the left, along a lane of the gutter, into the
        // filter's box.
        for (lane, (level, i)) in wires.iter().enumerate() {
            let (from, to) = (level_box[(*level).min(level_box.len() - 1)], rect_of(*i));
            let x = area.left() + 4.0 + (lane % LANES) as f32 * LANE;
            let lit = selection.contains(&layers[*i].id);
            let s = Stroke::new(if lit { 1.8 } else { 1.3 }, if lit { p.accent } else { p.text2 });
            let (a, b) = (Pos2::new(from.left(), from.center().y + 6.0), Pos2::new(to.left(), to.center().y + 6.0));
            painter.line(vec![a, Pos2::new(x, a.y), Pos2::new(x, b.y), b], s);
            arrow(&painter, b, Vec2::new(1.0, 0.0), s);
        }
        let (mut toggled, mut deleted, mut chosen) = (None, None, None);
        for (i, l) in layers.iter().enumerate() {
            let r = rect_of(i);
            let row = ui.interact(r, ui.scope_id().with(("node", l.id)), Sense::click());
            let selected = selection.contains(&l.id);
            let fill = if selected { p.accent_bg } else if row.hovered() { p.hover } else { p.bg2 };
            painter.rect_filled(r, 5.0, fill);
            painter.rect_stroke(r, 5.0, Stroke::new(1.0, if selected { p.accent } else { p.line2 }), egui::StrokeKind::Inside);
            let eye = Rect::from_center_size(Pos2::new(r.left() + 14.0, r.center().y), Vec2::splat(20.0));
            let eye_r = ui.interact(eye, ui.scope_id().with(("node eye", l.id)), Sense::click()).on_hover_text(if l.on { "Hide" } else { "Show" });
            draw_eye(&painter, eye.center(), l.on, if eye_r.hovered() { p.text } else if l.on { p.text2 } else { p.text3 });
            if eye_r.clicked() {
                toggled = Some((l.id, !l.on));
            }
            let del = Rect::from_center_size(Pos2::new(r.right() - 11.0, r.top() + 11.0), Vec2::splat(18.0));
            let del_r = ui.interact(del, ui.scope_id().with(("node del", l.id)), Sense::click()).on_hover_text("Delete");
            if del_r.hovered() {
                painter.rect_filled(del, 3.0, p.line2);
            }
            painter.text(del.center(), egui::Align2::CENTER_CENTER, "×", egui::FontId::proportional(14.0), if del_r.hovered() { p.text } else { p.text2 });
            if del_r.clicked() {
                deleted = Some(l.id);
            }
            let clip = painter.with_clip_rect(Rect::from_min_max(Pos2::new(r.left() + 28.0, r.top()), Pos2::new(del.left() - 2.0, r.bottom())));
            clip.text(Pos2::new(r.left() + 28.0, r.top() + 11.0), egui::Align2::LEFT_CENTER, l.filter.name(), egui::FontId::proportional(12.5), if l.on { p.text } else { p.text3 });
            let (sub, col) = match self.layers.errors.get(&l.id) {
                Some(e) => (e.clone(), p.warn),
                None => (l.filter.summary(&l.params, &self.layers.layer_input(k, l.id, info)), p.text3),
            };
            let clip = painter.with_clip_rect(Rect::from_min_max(Pos2::new(r.left() + 28.0, r.top()), Pos2::new(r.right() - 4.0, r.bottom())));
            clip.text(Pos2::new(r.left() + 28.0, r.bottom() - 11.0), egui::Align2::LEFT_CENTER, sub, egui::FontId::proportional(11.0), col);
            if row.clicked() {
                let m = ui.input(|i| i.modifiers);
                chosen = Some((l.id, m.command || m.ctrl, m.shift));
            }
        }
        // The original image.
        let row = ui.interact(original, ui.scope_id().with("node original"), Sense::click());
        let selected = self.layers.original_selected();
        painter.rect_filled(original, 5.0, if selected { p.accent_bg } else if row.hovered() { p.hover } else { p.bg2 });
        painter.rect_stroke(original, 5.0, Stroke::new(1.0, if selected { p.accent } else { p.line2 }), egui::StrokeKind::Inside);
        painter.text(Pos2::new(original.left() + 28.0, original.top() + 11.0), egui::Align2::LEFT_CENTER, "Original", egui::FontId::proportional(12.5), p.text);
        if let Some(c) = info.channels.get(info.channel).filter(|c| !c.is_empty()) {
            painter.text(Pos2::new(original.left() + 28.0, original.bottom() - 11.0), egui::Align2::LEFT_CENTER, c, egui::FontId::proportional(11.0), p.text3);
        }
        if row.clicked() {
            self.layers.set_selection(if selected { Vec::new() } else { vec![ORIGINAL] });
        }
        if let Some((id, on)) = toggled {
            self.layers.stacks.get_mut(&k).unwrap().set_on(id, on);
            self.layers.dirty = true;
        }
        if let Some(id) = deleted {
            self.layers.stacks.get_mut(&k).unwrap().remove(id);
            let left: Vec<u64> = self.layers.selection().into_iter().filter(|x| *x != id).collect();
            self.layers.set_selection(left);
            self.layers.dirty = true;
        } else if let Some((id, ctrl, shift)) = chosen {
            let (s, anchor) = click_row(&self.layers.selection(), self.layers.anchor, id, ctrl, shift, &ids);
            self.layers.set_selection(s);
            self.layers.anchor = anchor;
        }
        // The selected filter's main settings, under the nodes.
        ui.add_space(4.0);
        self.layers.open_area = None;
        self.open_row(ui, k);
    }
}

#[cfg(test)]
mod tests {
    use super::wires;
    use fsb_engine::layers::{ImageInfo, Layer, Registry, Value};

    #[test]
    fn a_wire_runs_from_each_level_a_filter_also_reads() {
        let (reg, info) = (Registry::builtin(), ImageInfo { w: 64, h: 64, channels: vec!["A".into()], ..Default::default() });
        let l = |id: &str| Layer::new(reg.get(id).unwrap(), &info);
        let mut off = l("median");
        off.on = false;
        let mut blend = l("blend");
        blend.params[0] = Value::Choice(1);
        // Gaussian, Median (off), Mask from the original, Blend with Gaussian's result.
        let stack = vec![l("gaussian"), off, l("mask"), blend];
        assert_eq!(wires(&stack), [(0, 2), (1, 3)]);
        // A level at or above a filter's own input is its input: no wire.
        let mut own = l("blend");
        own.params[0] = Value::Choice(5);
        assert!(wires(&[l("gaussian"), own]).is_empty());
    }
}
