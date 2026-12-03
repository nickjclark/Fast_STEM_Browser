//! The tools bar above the image. Left: how the image is shown (Fit, 1:1, FFT region, channel).
//! Middle: the comparison views, while a layer is selected. Right: the menus of filters to add.
//!
//! Beside this file, the tools used with the mouse on the image and the FFT: where they plug in
//! (`overlays.rs`), measuring (`measure_ui.rs`), rulers and spot marks (`marks.rs`) and the FFT
//! region (`region.rs`).

use std::sync::Arc;

use fsb_engine::layers::{Filter, ViewKind};
use eframe::egui::{self, Align, Layout, Pos2, Rect, RichText, UiBuilder};

use crate::App;
use crate::picture::compare::ViewMode;
use crate::routing::ArrowsOn;

pub(crate) mod marks;
pub(crate) mod measure_ui;
pub(crate) mod overlays;
pub(crate) mod region;

/// A shorter name for a filter group, for the bar.
/// The channel the picker was given: `ch` is the one it shows (none, `usize::MAX`, while what is
/// shown comes from a box that joins channels) or the one clicked in its menu. None when nothing
/// was picked.
fn picked_channel(lit: Option<usize>, ch: usize) -> Option<usize> {
    (ch != usize::MAX && Some(ch) != lit).then_some(ch)
}

fn short_group(group: &str) -> &str {
    match group {
        "Background and scan" => "Background",
        "Contrast and edges" => "Contrast",
        g => g,
    }
}

/// Room the bar keeps in the middle for the comparison views, whether or not they show, so that
/// nothing moves when a layer is selected: the five views and a layer's own three (Patch-PCA's).
const VIEW_BAR_WIDTH: f32 = 560.0;
/// Below this width the filter groups fold into one menu.
const ROOM_FOR_GROUPS: f32 = 420.0;

impl App {
    pub(crate) fn tools_bar(&mut self, ui: &mut egui::Ui) {
        let bar = ui.max_rect();
        let row = |layout: Layout| UiBuilder::new().max_rect(bar).layout(layout);
        // Left: how the image is shown.
        let left = ui
            .scope_builder(row(Layout::left_to_right(Align::Center)), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                // With the FFT in the main area these zoom the FFT, and Reset gives its opening view.
                let fft = self.measure_on_fft();
                // A 4D file's panes each have their own Fit and 1:1.
                if !self.fourd_on() {
                    if ui.small_button("Fit").clicked() {
                        self.zoom_fit();
                    }
                    if ui.small_button("1:1").clicked() {
                        self.zoom_actual(ui.ctx().pixels_per_point());
                    }
                }
                if fft {
                    let r = ui.small_button("Reset");
                    self.layers.note_rect("fft_reset", r.rect);
                    if r.clicked() {
                        self.fft.zoom_to = Some(crate::picture::fft_pane::FftZoom::Open);
                    }
                }
                if fft {
                    let on = self.region.on;
                    let toggle = ui.selectable_label(on, "Region");
                    self.layers.note_rect("region_button", toggle.rect);
                    if toggle.clicked() {
                        self.region.on = !on;
                    }
                }
                self.measure_button(ui);
                self.channel_choice(ui);
                ui.min_rect().right()
            })
            .inner;
        // Right: the filters to add, laid out from the right-hand edge.
        let room = bar.right() - left - VIEW_BAR_WIDTH;
        let right = ui
            .scope_builder(row(Layout::right_to_left(Align::Center)), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if self.spec.off && self.shown.as_ref().is_some_and(|s| crate::spectrum::has_spectra(s)) && ui.button("Spectrum").on_hover_text("Show the spectrum image").clicked() {
                    self.spec.off = false;
                }
                if self.spectrum_on() {
                    // A spectrum image: which one, and PCA; then the image filters.
                    self.spectrum_menus(ui);
                    ui.separator();
                    self.filter_menus(ui);
                } else if self.fourd_on() {
                    // A 4D file: its own menus; the image filters too only when switched on.
                    self.fourd_menus(ui);
                    if !self.filters_hidden() {
                        ui.separator();
                        self.filter_menus(ui);
                    }
                } else if room >= ROOM_FOR_GROUPS {
                    self.filter_menus(ui);
                } else {
                    let menu = ui.menu_button("Filters", |ui| self.filter_list(ui));
                    self.layers.note_rect("add", menu.response.rect);
                }
                ui.min_rect().left()
            })
            .inner;
        // Middle: the views, centred in the space between.
        self.view_bar(ui, Rect::from_min_max(Pos2::new(left + 12.0, bar.top()), Pos2::new(right - 12.0, bar.bottom())));
    }

    /// After, Before, Residual and the splits, centred in `space`. Shown only while a layer is
    /// selected.
    fn view_bar(&mut self, ui: &mut egui::Ui, space: Rect) {
        if !self.layers.has_selection() || (self.layers.original_selected() && !self.layers.comparing_pair()) || space.width() <= 0.0 {
            return;
        }
        // Centred using the width it took last frame.
        let width_id = ui.make_persistent_id("view bar width");
        let width: f32 = ui.data(|d| d.get_temp(width_id)).unwrap_or(VIEW_BAR_WIDTH);
        let x0 = (space.center().x - width / 2.0).max(space.left());
        let at = Rect::from_min_max(Pos2::new(x0, space.top()), space.max);
        let r = ui
            .scope_builder(UiBuilder::new().max_rect(at).layout(Layout::left_to_right(Align::Center)), |ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                let mut all = Rect::NOTHING;
                let own = self.layers.layer_views();
                for m in self.layers.view_modes() {
                    let name = match m {
                        ViewMode::Layer(k) => own.iter().find(|v| v.kind == k).map_or("", |v| v.name).to_string(),
                        _ => self.layers.view_name(m),
                    };
                    if m == ViewMode::Layer(own.first().map_or(ViewKind::Marks, |v| v.kind)) {
                        // The layer's own views, after a gap.
                        ui.add_space(10.0);
                    }
                    let b = ui.selectable_label(self.pic.cmp.mode == m, RichText::new(&name).size(12.0));
                    let key = match m {
                        ViewMode::Layer(_) => name.replace(' ', "_"),
                        _ => m.name().replace(' ', "_"),
                    };
                    self.layers.note_rect(format_args!("view_{key}"), b.rect);
                    all = all.union(b.rect);
                    if b.clicked() {
                        self.show_view(m);
                    }
                }
                all
            })
            .inner;
        ui.data_mut(|d| d.insert_temp(width_id, r.width()));
        // A click on the views gives Left and Right to them; a line under them shows they have it.
        self.arrow_area(r, ArrowsOn::Views);
        if self.arrows_now() == ArrowsOn::Views {
            ui.painter().line_segment([r.left_bottom() + egui::vec2(0.0, 2.0), r.right_bottom() + egui::vec2(0.0, 2.0)], egui::Stroke::new(2.0, self.pal.accent));
        }
    }

    /// Fit: the image, or the FFT when it is in the main area.
    pub(crate) fn zoom_fit(&mut self) {
        if self.measure_on_fft() {
            self.fft.zoom_to = Some(crate::picture::fft_pane::FftZoom::Fit);
        } else {
            self.pic.im.fit = true;
        }
    }

    /// 1:1: one image pixel, or one FFT sample, to a pixel of the screen.
    pub(crate) fn zoom_actual(&mut self, ppp: f32) {
        if self.measure_on_fft() {
            self.fft.zoom_to = Some(crate::picture::fft_pane::FftZoom::Actual);
        } else {
            self.pic.im.actual_pixels(ppp);
        }
    }

    /// Exchange the image and the FFT. A split exchanges with the other split.
    pub(crate) fn swap_views(&mut self) {
        match self.pic.cmp.mode {
            ViewMode::SplitImage if self.pic.cmp.probe.is_some() => self.show_view(ViewMode::SplitFft),
            ViewMode::SplitFft if self.pic.cmp.probe.is_some() => self.show_view(ViewMode::SplitImage),
            _ => self.pic.swapped = !self.pic.swapped,
        }
    }

    /// Which output of the file is shown, when it has several: its image channels, then its 4D
    /// scan and its spectrum images.
    fn channel_choice(&mut self, ui: &mut egui::Ui) {
        let sel = self.sel_entry().map(|e| e.key);
        let Some(s) = self.shown.clone().filter(|s| Some(s.key) == sel) else { return };
        let extras = self.layers.extra_outputs(s.key);
        let total = s.meta.channels.len() + extras.len();
        if total <= 1 {
            return;
        }
        // No channel is lit while what is shown comes from a box that joins channels.
        let k = (s.key, self.channel);
        let lit = self.layers.lit_channel(k);
        let lit_extra = self.layers.lit_output(k);
        let mut ch = lit.unwrap_or(usize::MAX);
        let text = match (s.meta.channels.get(ch), extras.iter().position(|e| Some(&e.0) == lit_extra.as_ref())) {
            (Some(cur), _) => format!("{cur}  ({}/{total})", ch + 1),
            (None, Some(at)) => format!("{}  ({}/{total})", extras[at].1, s.meta.channels.len() + at + 1),
            _ => "Channels".to_string(),
        };
        let mut picked = None;
        ui.separator();
        egui::ComboBox::from_id_salt("channel").selected_text(text).show_ui(ui, |ui| {
            for (k, n) in s.meta.channels.iter().enumerate() {
                ui.selectable_value(&mut ch, k, n);
            }
            for (key, name) in &extras {
                if ui.selectable_label(lit_extra.as_ref() == Some(key), name).clicked() {
                    picked = Some(key.clone());
                }
            }
        });
        if let Some(key) = picked {
            self.layers.pick_output(k, &key, &s.meta.channels);
        } else if let Some(ch) = picked_channel(lit, ch) {
            self.set_channel(ch);
        }
    }

    /// One menu per filter group, in a right-to-left row. A group with nothing to offer this image
    /// isn't shown.
    fn filter_menus(&mut self, ui: &mut egui::Ui) {
        let info = self.layers.source_info();
        for (group, filters) in self.layers.reg.grouped().into_iter().rev() {
            let usable = info.as_ref().is_none_or(|i| filters.iter().any(|f| f.available(i)));
            if !usable {
                continue;
            }
            let menu = ui.add_enabled_ui(info.is_some(), |ui| ui.menu_button(short_group(group), |ui| self.filter_group(ui, group, &filters))).inner;
            self.layers.note_rect(format_args!("menu_{group}"), menu.response.rect);
        }
    }

    fn filter_group(&mut self, ui: &mut egui::Ui, group: &str, filters: &[Arc<dyn Filter>]) {
        ui.set_min_width(190.0);
        ui.label(RichText::new(group).size(11.0).color(self.pal.text3));
        let Some(info) = self.layers.source_info() else { return };
        for f in filters {
            if !f.available(&info) {
                continue;
            }
            // A filter added from a view of its own opens that view (Noise2Void, trained there).
            let item = ui.button(crate::filters::add_label(f.as_ref()));
            self.layers.note_rect(format_args!("add_{}", f.id()), item.rect);
            if item.clicked() {
                match crate::filters::filter_ui::of(f.as_ref()).and_then(|x| x.open_view).filter(|_| f.added_from_view()) {
                    Some(open) => open(self),
                    None => {
                        self.add_layer(f.clone());
                    }
                }
                ui.close();
            }
        }
    }

    /// The FFT, or the image when swapped, in the small pane.
    pub(crate) fn small_pane(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        let (_, small) = self.parts();
        let slot = self.pic.slots.slot("small pane");
        self.draw_part(ui, rect, small, false, slot, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::picked_channel;

    #[test]
    fn the_channel_picker_changes_the_channel_only_when_one_is_picked() {
        // A channel lit and no other picked: nothing.
        assert_eq!(picked_channel(Some(2), 2), None);
        // Another picked.
        assert_eq!(picked_channel(Some(2), 4), Some(4));
        // No channel lit (a box that joins channels is shown) and none picked: nothing, and the
        // image stays on its channel.
        assert_eq!(picked_channel(None, usize::MAX), None);
        // No channel lit and one picked, even the one the image is on: go to its end.
        assert_eq!(picked_channel(None, 0), Some(0));
    }
}
