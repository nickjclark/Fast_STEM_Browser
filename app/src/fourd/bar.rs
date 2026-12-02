//! Along the panes: the work going on, the components' strip, and each pane's own buttons, which
//! `picture/side_view.rs` lays out.

use eframe::egui::{self, Rect};
use fsb_engine::fourd::reduce::Method;
use fsb_engine::fourd::session::{Bar, Source};

use super::PICKED;
use super::pattern::component_picture;
use crate::App;

impl App {
    /// Work going on in the background: the session's, with the full-size results being made.
    pub(crate) fn fourd_bars(&self) -> Vec<Bar> {
        let f = &self.fourd;
        // Full-size results being made: no fraction to show.
        let full = f.full_job.iter().zip(["Making the image at full size", "Summing the patterns at full size"]).filter_map(|(j, what)| j.as_ref().map(|j| Bar { frac: -1.0, what: what.to_string(), stop: Some(j.task.flag()) }));
        f.s.bars(full)
    }

    /// The components as a strip in `rect`: each one's pattern, number and share. Clicking one
    /// shows its map and pattern.
    pub(crate) fn fourd_strip(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let p = self.pal;
        let f = &mut self.fourd;
        let Some(r) = f.s.comps.clone() else { return };
        if f.comp_tex.len() != r.patterns.len() {
            f.comp_tex = r.patterns.iter().enumerate().map(|(i, pat)| ui.ctx().load_texture(format!("4d comp {i}"), component_picture(pat, r.det, r.method == Method::Pca), egui::TextureOptions::LINEAR)).collect();
        }
        let shown = match f.s.source {
            Source::Component(i) => Some(i),
            _ => None,
        };
        if let Some(i) = crate::components::strip(ui, rect, &p, "4d comps", &f.comp_tex, &r.weight, shown, 0) {
            f.s.source = Source::Component(i);
        }
    }

    /// A pane's own buttons, right to left after the image's 1:1 and Fit: the pattern's Profiles,
    /// Log, 1:1 and Fit (`pattern`); then Sum, back to the sum when something picked on the other
    /// pane is shown.
    pub(crate) fn fourd_corner(&mut self, ui: &mut egui::Ui, pattern: bool) {
        let ppp = ui.ctx().pixels_per_point();
        if pattern {
            ui.toggle_value(&mut self.fourd.profiles, "Profiles").on_hover_text("Radial and angle profiles");
            ui.toggle_value(&mut self.pic.disp.pattern.log, "Log");
            if ui.small_button("1:1").clicked() {
                self.fourd.pz.actual_pixels(ppp);
            }
            if ui.small_button("Fit").clicked() {
                self.fourd.pz.fit = true;
            }
        }
        let f = &mut self.fourd;
        let sum = if pattern { f.pick.is_some() } else { f.s.held.is_some() && !f.shows_sum() };
        if sum && ui.small_button("Sum").on_hover_text(if pattern { "The sum of all the patterns" } else { "Each pattern's sum" }).clicked() {
            if pattern {
                f.pick = None;
            } else {
                (f.active, f.pat_pick, f.s.source) = (PICKED, None, Source::Detector);
            }
        }
    }
}
