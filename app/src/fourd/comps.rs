//! The components of a PCA or NMF box in the 4D view: the strip of their maps under the panes, to
//! pick one from, and the pattern of the one picked on the pattern pane, with the region the box
//! works in drawn over it.

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use fsb_engine::fourd::boxes::FourDReduce;
use fsb_engine::filters::Shading;

use super::pattern::{Spread, look_key, pattern_picture};
use super::{Around, Event, FourDUi};
use crate::picture::display::Slot;
use crate::picture::panel::Picture;
use crate::tools::overlays::shapes::outline_colour;

impl FourDUi {
    /// The pattern of a component is on the pattern pane, for the checks.
    #[cfg(feature = "dev")]
    pub(super) fn component_shown(&self) -> Option<usize> {
        self.comp_pat.as_ref().map(|(k, _)| k.1)
    }

    /// The strip of components is drawn: the box that is the 4D view's tool has sent some.
    pub(super) fn comps_shown(env: &Around) -> bool {
        let tool = env.layers.scan_view().and_then(|v| v.tool);
        env.layers.comp_now().is_some_and(|c| Some(c.tool) == tool && c.maps.iter().any(Option::is_some))
    }

    /// The components under the panes: the scree plot, then each component's map with its tick,
    /// number and share. Clicking one shows its map as the picture and its pattern on the left;
    /// the ticks choose those the scan is rebuilt from.
    pub(super) fn strip(&mut self, env: &Around, ui: &mut egui::Ui, rect: Rect) {
        let p = env.pal;
        let Some(c) = env.layers.comp_now().cloned() else { return };
        let report = env.layers.engine.run_detail(c.tool).map(|d| d.0).unwrap_or_default();
        let mut rest = rect;
        if !report.scree.is_empty() {
            let scree = Rect::from_min_size(rect.min + egui::vec2(8.0, 8.0), egui::vec2(200.0, rect.height() - 16.0));
            let n = report.scree.len().min(40);
            ui.scope_builder(egui::UiBuilder::new().max_rect(scree), |ui| crate::components::scree_plot(ui, &p, &report.scree[..n], 0, 0, scree.size()));
            ui.painter().text(scree.left_top() + egui::vec2(4.0, 2.0), egui::Align2::LEFT_TOP, "Scree (log)", egui::FontId::proportional(10.0), p.text3);
            rest.min.x = scree.right();
        }
        // The maps, as pictures once for each set of them.
        if self.comp_tex.as_ref().is_none_or(|(seq, _)| *seq != c.seq) {
            let ctx = ui.ctx().clone();
            let tex = c
                .maps
                .iter()
                .enumerate()
                .map(|(k, m)| {
                    let img = match m {
                        Some(m) => {
                            let (lo, hi) = m.data.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
                            let look = fsb_engine::Look::plain(fsb_engine::Colormap::GREY, lo, hi);
                            let g: Vec<u8> = m.data.iter().map(|&v| look.rgb(v)[0]).collect();
                            egui::ColorImage::from_gray([m.w, m.h], &g)
                        }
                        None => egui::ColorImage::from_gray([1, 1], &[0]),
                    };
                    ctx.load_texture(format!("4d component {k}"), img, egui::TextureOptions::LINEAR)
                })
                .collect();
            self.comp_tex = Some((c.seq, tex));
        }
        env.layers.note_rect("4d_strip_items", rest);
        let tex = self.comp_tex.as_ref().map_or(&[][..], |(_, t)| t.as_slice());
        let ticks = env.layers.strip_ticks(c.tool, tex.len());
        let out = crate::components::strip(ui, rest, &p, "4d components", tex, &report.scree, Some(c.frame), ticks.as_ref().map(|t| t.3.as_slice()));
        for (k, r) in out.ticks.iter().enumerate() {
            env.layers.note_rect(format_args!("4d_strip_tick:{k}"), *r);
        }
        if let Some(k) = out.clicked {
            self.tell(Event::SetComp(c.tool, k));
        }
        if let (Some(new), Some((file, v, at, _))) = (out.ticked, ticks) {
            let new = crate::graph::box_run::with_ticks(&v, at, &new);
            if new != v {
                self.tell(Event::SetBox(file, c.tool.0, new));
                self.tell(Event::PaneChanged { dragging: false, released: true });
            }
        }
    }

    /// The pattern of the component picked, on the pattern pane in `rect`, with the region the box
    /// works in outlined. False if the box has none to show, and the pane shows the scan's.
    pub(super) fn component_pattern(&mut self, env: &Around, pic: &mut Picture, ui: &mut egui::Ui, rect: Rect) -> bool {
        let tool = env.layers.scan_view().and_then(|v| v.tool);
        let Some(c) = env.layers.comp_now().filter(|c| Some(c.tool) == tool).cloned() else { return false };
        let Some(img) = c.pattern.as_ref() else { return false };
        let Some(node) = env.layers.file_on_screen().and_then(|(file, _)| env.layers.box_params(file, c.tool)) else { return false };
        let (look, map) = (pic.disp.pattern, pic.disp.shown(Slot::Pattern));
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);
        let full = [img.info.h, img.info.w];
        let f = &mut *self;
        f.pz.apply_fit(rect, full[1] as f32, full[0] as f32);
        let lim = look.limits();
        let key = (c.seq, c.frame, look_key(false, lim, map));
        if f.comp_pat.as_ref().is_none_or(|(had, _)| *had != key) {
            let spread = if matches!(img.values.look, Shading::Signed(_)) { Spread::Signed } else { Spread::Unsigned };
            let (picture, hist) = pattern_picture(&img.data, [img.h, img.w], spread, lim, map, None);
            f.pat_hist = hist;
            let tex = match f.comp_pat.take() {
                Some((_, mut t)) => {
                    t.set(picture, egui::TextureOptions::NEAREST);
                    t
                }
                None => ui.ctx().load_texture("4d component pattern", picture, egui::TextureOptions::NEAREST),
            };
            f.comp_pat = Some((key, tex));
        }
        let pz = f.pz;
        let to_scr = |q: [f64; 2]| pz.to_screen(rect, Vec2::new(q[0] as f32, q[1] as f32));
        if let Some((_, t)) = &f.comp_pat {
            let r = Rect::from_min_max(to_scr([0.0, 0.0]), to_scr([full[1] as f64, full[0] as f64]));
            painter.image(t.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        // The region of the pattern the box works in: the bright disc, and for what is outside it
        // the circle that starts there.
        let region = node.get(FourDReduce::REGION).map_or(0, |v| v.choice());
        if let Some((centre, r)) = f.disc.and_then(|d| d.found).filter(|_| region > 0) {
            let colour = Color32::from_rgb(255, 200, 60);
            let radii: &[f64] = if region == 1 { &[1.0] } else { &[FourDReduce::OUTSIDE_FROM] };
            for k in radii {
                let rs = (r * k) as f32 * pz.zoom;
                painter.circle_stroke(to_scr(centre), rs, Stroke::new(3.0, outline_colour(colour)));
                painter.circle_stroke(to_scr(centre), rs, Stroke::new(1.5, colour));
            }
        }
        painter.text(rect.left_top() + Vec2::new(8.0, 30.0), egui::Align2::LEFT_TOP, format!("Component {}", c.frame + 1), egui::FontId::proportional(12.0), Color32::WHITE);
        f.pz.input(ui, &resp, rect, false);
        self.pattern_menu(env, pic, &resp);
        true
    }
}
