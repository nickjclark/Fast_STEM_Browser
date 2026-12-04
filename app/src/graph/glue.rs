//! The one place where the graph panel meets the rest of the window. What the panel reads comes in
//! as an [`Around`], built from the window's fields each time (`around!`); what it needs the window
//! to do comes back as an [`Event`], done here after each call. The only `impl App` of this folder
//! (and of `filter_tools/`), apart from the dev build's scripted checks.

use std::sync::Arc;

use eframe::egui::{self, Pos2, Rect};
use fsb_engine::filters::{Filter, Value};
use fsb_engine::loader::Loaded;

use super::around::{Event, around};
use super::step::{StepIn, StepWith};
use super::filter_ui;
use crate::App;
use crate::picture::compare::ViewMode;
use crate::picture::fft_pane::FftView;
use crate::tools::overlays::ImagePane;
use crate::tools::overlays::scene::Marks;
use fsb_engine::filters::fft_view::FftImage;

impl App {
    /// Does what the panel asked in its last call.
    pub(crate) fn graph_events(&mut self) {
        for e in std::mem::take(&mut self.layers.events) {
            match e {
                Event::ShowView(m) => self.pic.cmp.mode = m,
                Event::SetChannel(ch) => self.set_channel(ch),
                Event::ArrowArea(r, on) => self.arrow_area(r, on),
                Event::DockCanvas => self.dock_canvas(),
                Event::CanvasWindow => self.apply_layout(crate::layout::Layout::GraphWindow),
                Event::OpenView(id) => {
                    if let Some(open) = filter_ui::by_id(id).and_then(|x| x.open_view) {
                        open(self);
                    }
                }
                Event::N2v(ask, file, id) => self.n2v.boxes.asked(ask, file, id),
                Event::SaveCsv(what, text) => self.save_csv(what, text),
            }
        }
    }

    // ---------------------------------------------------------------- the Filters section

    pub(crate) fn layers_section(&mut self, ui: &mut egui::Ui) {
        let env = around!(self);
        self.layers.layers_section(&env, ui);
        self.graph_events();
    }

    /// Draws the canvas for the image `k` on screen in `rect`.
    pub(crate) fn layer_graph(&mut self, ui: &mut egui::Ui, k: (u64, usize), rect: Rect) {
        let env = around!(self);
        self.layers.layer_graph(&env, ui, k, rect);
        self.graph_events();
    }

    /// Every filter under its heading, for the Filters menu.
    pub(crate) fn filter_list(&mut self, ui: &mut egui::Ui) {
        let env = around!(self);
        self.layers.filter_list(&env, ui);
        self.graph_events();
    }

    /// Show view `m` of the picture. It wins over a view a layer selected earlier asked to open.
    pub(crate) fn show_view(&mut self, m: ViewMode) {
        self.layers.opens = None;
        self.pic.cmp.mode = m;
    }

    pub(crate) fn add_layer(&mut self, f: Arc<dyn Filter>) -> bool {
        self.layers.add_layer(f)
    }

    pub(crate) fn use_model_filter(&mut self, f: Arc<dyn Filter>, set: &[(usize, Value)]) -> bool {
        self.layers.use_model_filter(f, set)
    }

    // ---------------------------------------------------------------- the settings

    pub(crate) fn settings_bar_wanted(&self) -> bool {
        self.layers.settings_bar_wanted()
    }

    pub(crate) fn settings_bar(&mut self, ui: &mut egui::Ui) {
        // A virtual detector draws its own bar.
        if let Some((file, id)) = self.layers.bar_box().filter(|(file, id)| self.layers.bar_is_detector(*file, *id)) {
            return self.detector_bar(ui, file, id);
        }
        let env = around!(self);
        self.layers.settings_bar(&env, ui);
        self.graph_events();
    }

    pub(crate) fn nudge_setting(&mut self, id: Option<u64>, pi: Option<usize>, up: bool) {
        self.layers.nudge_setting(id, pi, up);
    }

    pub(crate) fn original_label(&self) -> String {
        self.layers.original_label()
    }

    /// What a box is set to, in a few words: the picture's name.
    pub(crate) fn tool_summary(&self, file: u64, id: fsb_engine::graph::BoxId) -> Option<String> {
        self.layers.tool_summary(file, id)
    }

    /// Adds the box with this id as the Add menu does.
    #[cfg(feature = "dev")]
    pub(crate) fn add_box_named(&mut self, id: &str) -> bool {
        self.layers.add_box_named(id)
    }

    /// Adds the box with this id wired from `from`, as a wire let go on empty canvas does.
    #[cfg(feature = "dev")]
    pub(crate) fn add_box_wired(&mut self, id: &str, from: fsb_engine::graph::OutRef) -> bool {
        self.layers.add_box_wired(id, from)
    }

    /// The boxes the Add menu lets be chosen now, each as "group/name".
    #[cfg(feature = "dev")]
    pub(crate) fn menu_boxes(&self) -> Vec<String> {
        self.layers.menu_boxes()
    }

    // ---------------------------------------------------------------- once a frame

    /// Once a frame: follow the image shown, send changes to the engine, take in results.
    pub(crate) fn layers_step(&mut self, ctx: &egui::Context) {
        self.n2v_box_step();
        #[cfg(feature = "dev")]
        if self.args.dev.actual_pixels && self.pic.im.fit && self.pic.im.center != egui::Vec2::ZERO {
            self.pic.im.actual_pixels(ctx.pixels_per_point());
        }
        let shown = self.shown.clone().filter(|s| self.sel_entry().is_some_and(|e| e.key == s.key) && s.channel == self.channel);
        // No image will arrive, so the arrow keys go back to moving between files.
        let unreadable = shown.is_none() && self.sel_entry().is_some_and(|e| e.online || matches!(self.loader.get(e.key, self.channel), Some(Err(_))));
        let siblings = match &shown {
            Some(s) => (0..s.meta.channels.len())
                .filter(|ch| *ch != s.channel)
                .filter_map(|ch| {
                    let Some(Ok(l)) = self.loader.get(s.key, ch) else { return None };
                    Some(self.with_hand_scale(l))
                })
                .collect(),
            None => Vec::new(),
        };
        let inp = StepIn { ctx, shown, unreadable, frame: self.pic.frame, playing: self.pic.playing, browse: (self.browser.sel.unwrap_or(0), self.browser.order.len()), siblings };
        let w = StepWith { cmp: &mut self.pic.cmp, gpu: &self.pic.gpu, shows: &mut self.pic.shows, clicked: &mut self.pic.clicked, marks: &mut self.marks, history: &mut self.history };
        self.layers.step(inp, w);
        self.graph_events();
    }

    /// The view moved: previews should cover what is now on screen.
    pub(crate) fn layers_view_changed(&mut self, s: &Arc<Loaded>, rect: Rect, origin: Pos2, zoom: f32) {
        self.layers.layers_view_changed(s, rect, origin, zoom);
    }

    /// Each frame: keep what the selected layer's tools need up to date.
    pub(crate) fn layer_tools_step(&mut self, ctx: &egui::Context) {
        self.layers.layer_tools_step(ctx);
    }

    // ---------------------------------------------------------------- the picture's views of a layer

    pub(crate) fn layer_view_label(&self) -> Option<String> {
        let env = around!(self);
        self.layers.layer_view_label(&env)
    }

    pub(crate) fn layer_view_draw(&mut self, ui: &egui::Ui, rect: Rect, origin: Pos2, zoom: f32) {
        let env = around!(self);
        self.layers.layer_view_draw(&env, ui, rect, origin, zoom);
        self.graph_events();
    }

    pub(crate) fn map_controls(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let env = around!(self);
        self.layers.map_controls(&env, ui, rect);
        self.graph_events();
    }

    pub(crate) fn tiles_view(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let env = around!(self);
        self.layers.tiles_view(&env, ui, rect);
        self.graph_events();
    }

    // ---------------------------------------------------------------- the selected layer's tools

    /// A press or drag on the selected layer's input, for a filter that takes one there.
    pub(crate) fn filter_input(&mut self, ui: &egui::Ui, resp: &egui::Response, pane: &ImagePane) -> bool {
        let env = around!(self);
        let used = self.layers.filter_input(&env, ui, resp, pane);
        self.graph_events();
        used
    }

    /// A press, drag or click on the FFT of the selected layer's input, for a filter that takes one there.
    pub(crate) fn filter_fft_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, m: &FftImage, v: &FftView) -> bool {
        let env = around!(self);
        let used = self.layers.filter_fft_input(&env, ui, resp, rect, m, v);
        self.graph_events();
        used
    }

    /// What the selected layer draws over an FFT in the pane `rect`.
    pub(crate) fn filter_fft_marks(&self, rect: Rect, m: &FftImage, v: &FftView, pointer: Option<Pos2>) -> Option<Marks> {
        let env = around!(self);
        self.layers.filter_fft_marks(&env, rect, m, v, pointer)
    }

    /// Over an FFT: the selected layer's mask and what it places there.
    pub(crate) fn layer_tools_fft_draw(&self, ui: &egui::Ui, rect: Rect, m: &FftImage, v: &FftView) {
        let env = around!(self);
        self.layers.layer_tools_fft_draw(&env, ui, rect, m, v);
    }

    pub(crate) fn fft_mask_marks(&self) -> Option<Marks> {
        self.layers.fft_mask_marks()
    }

    pub(crate) fn gpa_reference_input(&mut self, ui: &egui::Ui, resp: &egui::Response, pane: &ImagePane) -> bool {
        let used = self.layers.gpa_reference_input(ui, resp, pane);
        self.graph_events();
        used
    }

    pub(crate) fn gpa_reference_marks(&self, w: usize, h: usize) -> Option<Marks> {
        let env = around!(self);
        self.layers.gpa_reference_marks(&env, w, h)
    }
}
