//! The components of a PCA or NMF box in the spectrum view: the strip of their maps under the
//! panes, to pick one from, and the spectrum of the one picked on the spectrum pane.

use std::sync::Arc;

use eframe::egui::{self, Rect};
use fsb_engine::graph::What;
use fsb_engine::filters::Value;
use fsb_engine::spectrum::boxes::SpectrumReduce;
use fsb_engine::spectrum::{Curve, EnergyAxis};

use super::around::{Around, Event};
use super::{SpecUi, window_of};

impl SpecUi {
    /// The strip of components is drawn: the box that is the spectrum view's tool has sent some.
    pub(super) fn comps_shown(&self, env: &Around) -> bool {
        env.comps().is_some_and(|c| c.maps.iter().any(Option::is_some))
    }

    /// The spectrum of a component is on the spectrum pane, for the checks.
    #[cfg(feature = "dev")]
    pub(super) fn component_shown(&self, env: &Around) -> Option<usize> {
        env.comps().filter(|c| c.curves.is_some()).map(|c| c.frame)
    }

    /// The spectrum of the component picked, with its name, for the pane.
    pub(super) fn component_curve(&self, env: &Around) -> Option<(Curve, String)> {
        let c = env.comps()?;
        let curves = c.curves.as_ref()?;
        let (name, v) = curves.each.get(c.frame)?;
        let axis = EnergyAxis { offset: curves.start, dispersion: curves.step, unit: curves.unit.clone(), channels: v.len(), calibrated: env.signal().is_none_or(|s| s.energy.calibrated) };
        Some((Curve { axis, v: Arc::new(v.clone()), spectra: 0 }, name.clone()))
    }

    /// Ticking In the rectangle on the PCA or NMF box that is the view's tool writes the rectangle
    /// picked on the image into it, and ticking In the energy window writes the Energy window's
    /// From and To.
    pub(super) fn ticks(&mut self, env: &Around) {
        let Some(view) = env.layers.spectrum_view() else { return };
        let (Some(tool), Some((file, _))) = (view.tool, env.layers.file_on_screen()) else { return };
        let is_reduce = env.layers.recipe(file).and_then(|r| r.graph().node(tool)).is_some_and(|n| matches!(&n.what, What::Box(d) if d.components().is_some() && d.group() == "Spectrum"));
        let Some(v) = env.layers.box_params(file, tool).filter(|_| is_reduce) else { return };
        let ticked = |at: usize| v.get(at).is_some_and(|x| x.choice() & 1 == 1);
        let now = (tool, ticked(SpectrumReduce::IN_RECTANGLE), ticked(SpectrumReduce::IN_WINDOW));
        let before = self.ticks.replace(now).filter(|b| b.0 == tool);
        let Some(before) = before else { return };
        let mut new = v.clone();
        if now.1 && !before.1 {
            if let Some(r) = self.pick.filter(|r| r.w >= 2 && r.h >= 2) {
                new[SpectrumReduce::RECTANGLE] = Value::Weights(vec![r.x as f64, r.y as f64, (r.x + r.w) as f64 - 0.5, (r.y + r.h) as f64 - 0.5]);
            }
        }
        if now.2 && !before.2 {
            let window = env.layers.window_in_hand(file, &view).or_else(|| env.layers.windows_of(file, &view.data).into_iter().next());
            let axis = env.signal().map(|s| s.energy.clone());
            if let Some((a, b)) = window.zip(axis).and_then(|((_, w), e)| window_of(&w, &e)) {
                new[SpectrumReduce::FROM] = Value::Num(a);
                new[SpectrumReduce::TO] = Value::Num(b);
            }
        }
        if new != v {
            self.tell(Event::SetBox(file, tool.0, new));
            self.tell(Event::PaneChanged { dragging: false, released: true });
        }
    }

    /// The components under the panes: the scree plot, then each component's map with its tick,
    /// number and share. Clicking one shows its map as the picture and its spectrum on the left;
    /// the ticks choose those the spectrum image is rebuilt from.
    pub(super) fn strip(&mut self, env: &Around, ui: &mut egui::Ui, rect: Rect) {
        let p = env.pal;
        let Some(c) = env.comps().cloned() else { return };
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
                    ctx.load_texture(format!("spectrum component {k}"), img, egui::TextureOptions::LINEAR)
                })
                .collect();
            self.comp_tex = Some((c.seq, tex));
        }
        env.layers.note_rect("spectrum_strip_items", rest);
        let tex = self.comp_tex.as_ref().map_or(&[][..], |(_, t)| t.as_slice());
        let ticks = env.layers.strip_ticks(c.tool, tex.len());
        let out = crate::components::strip(ui, rest, &p, "spectrum components", tex, &report.scree, Some(c.frame), ticks.as_ref().map(|t| t.3.as_slice()));
        for (k, r) in out.ticks.iter().enumerate() {
            env.layers.note_rect(format_args!("spectrum_strip_tick:{k}"), *r);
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
}
