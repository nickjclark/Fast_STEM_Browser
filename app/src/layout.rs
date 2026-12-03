//! Where everything goes on the main screen. To move, resize or hide a panel, edit its line here.
//!
//! The functions called here draw a panel's contents into the space they are given, and never
//! create a panel of their own. egui places panels from the outside in: each takes its strip from
//! the space still free, so the order of the lines matters, and the central area comes last.
//!
//! Each panel also says what the arrow keys act on after a click in it (`arrow_area`).

use eframe::egui;

use crate::App;
use crate::column::{EDGE_W, edge_strip};
use crate::routing::ArrowsOn;

/// A starting arrangement of the panels, from the View menu.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Layout {
    /// The browser open, the right column at its usual width, the Filters as a list.
    Browse,
    /// The browser folded, the right column half the window, the Filters on Graph.
    Graph,
    /// As Browse, with the canvas in a window of its own (Windows only).
    GraphWindow,
}

impl Layout {
    /// What the layout sets: the browser open, the right column open, its Filters section open,
    /// and the Filters on Graph (not List).
    pub(crate) fn folds(self) -> (bool, bool, bool, bool) {
        match self {
            Layout::Browse | Layout::GraphWindow => (true, true, true, false),
            Layout::Graph => (false, true, true, true),
        }
    }

    /// The canvas is in a window of its own.
    pub(crate) fn in_window(self) -> bool {
        self == Layout::GraphWindow
    }
}

impl App {
    /// Set the folds and the Graph/List face now, and the panels' widths at the next layout.
    /// Afterwards every panel folds and resizes as usual.
    pub(crate) fn apply_layout(&mut self, l: Layout) {
        let (side, column, filters, graph) = l.folds();
        self.show_side = side;
        self.col.open = column;
        self.col.layers = filters;
        self.layers.graph_face = graph;
        self.layers.set_window(l.in_window());
        self.layout_sizes = Some(l);
    }

    /// The Dock button, or the canvas window's close button: the canvas is in the panel again,
    /// across half the window.
    pub(crate) fn dock_canvas(&mut self) {
        self.apply_layout(Layout::Graph);
    }

    /// `tick` records how long each part of the frame took, for the speed figures.
    pub(crate) fn layout(&mut self, ui: &mut egui::Ui, tick: &mut dyn FnMut(usize)) {
        let p = self.pal;
        let bar = |fill, x| egui::Frame::NONE.fill(fill).inner_margin(egui::Margin::symmetric(x, 0));
        let edge = |panel: egui::Panel| panel.exact_size(EDGE_W).resizable(false).show_separator_line(false).frame(egui::Frame::NONE);
        self.arrow_areas.clear();

        egui::Panel::top("menu").exact_size(30.0).frame(bar(p.bg3, 6)).show(ui, |ui| self.menu_bar(ui));
        egui::Panel::bottom("status").exact_size(26.0).frame(bar(p.bg3, 10)).show(ui, |ui| self.status_bar(ui));
        tick(1);

        // The file browser. Dragging its edge far enough in folds it too. Its fold arrow is on a
        // thin strip on its inner side, between it and the image.
        // A layout command: forget what the panels remember of their widths, so that the usual ones
        // (or the layout's) apply this frame.
        let sizes = self.layout_sizes.take();
        let mut right_default = self.args.column.unwrap_or_else(|| (ui.available_width() * 0.3).clamp(280.0, 400.0));
        if let Some(l) = sizes {
            let (left_id, right_id) = (ui.scope_id().with("side"), ui.scope_id().with("right"));
            ui.ctx().data_mut(|d| {
                d.remove::<egui::PanelState>(left_id);
                d.remove::<egui::PanelState>(right_id);
            });
            if l == Layout::Graph {
                right_default = ui.ctx().content_rect().width() * 0.5;
            }
        }
        let mut left = self.show_side;
        let side = egui::Panel::left("side")
            .resizable(true)
            .default_size((ui.available_width() * 0.2).clamp(220.0, 300.0))
            .size_range(220.0..=900.0)
            .frame(egui::Frame::NONE.fill(p.bg2).inner_margin(egui::Margin { left: 8, right: 6, top: 6, bottom: 4 }))
            .show_collapsible(ui, &mut left, |ui| self.side_bar(ui));
        if let Some(s) = side {
            self.arrow_area(s.response.rect, ArrowsOn::Images);
        }
        edge(egui::Panel::left("left edge")).show(ui, |ui| edge_strip(ui, &p, true, &mut left, None));
        self.show_side = left;
        tick(2);

        self.start_drawing_images();
        egui::Panel::top("tools").exact_size(32.0).frame(bar(p.bg, 8)).show(ui, |ui| self.tools_bar(ui));

        // The right column: Info, the small pane (FFT), Display and Filters (`column.rs`), with
        // its fold arrow on a strip on its inner side.
        let mut right = self.col.open;
        self.col.swap_y = None;
        egui::Panel::right("right")
            .resizable(true)
            .default_size(right_default)
            // Dragged as wide as the window allows, leaving room for the image.
            .size_range(260.0..=(ui.ctx().content_rect().width() - 320.0).max(760.0))
            .frame(egui::Frame::NONE.fill(p.bg2))
            .show_collapsible(ui, &mut right, |ui| self.right_column(ui));
        let swap_y = self.col.swap_y.filter(|_| right);
        if edge(egui::Panel::right("right edge")).show(ui, |ui| edge_strip(ui, &p, false, &mut right, swap_y)).inner {
            self.swap_views();
        }
        self.col.open = right;

        // The selected layer's settings, under the main view only, while it has more than its
        // main ones. Drag its top edge to make it taller. Not under the Noise2Void view, which
        // has its settings beside it.
        if self.settings_bar_wanted() && !self.n2v.open {
            let most = (ui.available_height() * 0.6).max(140.0);
            let bar = egui::Panel::bottom("settings bar")
                .resizable(true)
                // A share of the window, so that a small screen keeps room for the image.
                .default_size((ui.available_height() * 0.22).clamp(110.0, 220.0))
                .size_range(90.0..=most)
                .frame(egui::Frame::NONE.fill(p.bg2).inner_margin(egui::Margin { left: 12, right: 12, top: 8, bottom: 6 }))
                .show(ui, |ui| self.settings_bar(ui));
            self.arrow_area(bar.response.rect, ArrowsOn::Layers);
        }

        // Measurements, above the settings bar, while there are any on this image or a measuring
        // tool is out.
        if self.measure_panel_wanted() && !self.n2v.open {
            let most = (ui.available_height() * 0.5).max(120.0);
            let panel = egui::Panel::bottom("measurements")
                .resizable(true)
                .default_size((ui.available_height() * 0.24).clamp(110.0, 250.0))
                .size_range(80.0..=most)
                .frame(egui::Frame::NONE.fill(p.bg2).inner_margin(egui::Margin { left: 12, right: 12, top: 6, bottom: 6 }))
                .show(ui, |ui| self.measure_panel(ui));
            self.layers.note_rect("measure_panel", panel.response.rect);
        }

        // The main image, last: it takes whatever space is left.
        let main = egui::CentralPanel::default().frame(egui::Frame::NONE.fill(p.bgv)).show(ui, |ui| {
            // The Noise2Void view takes the image area while it is open.
            if self.n2v.open {
                self.n2v_view(ui)
            } else {
                self.main_area(ui)
            }
        });
        self.arrow_area(main.response.rect, ArrowsOn::Images);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_layout_sets_the_folds_and_the_face() {
        assert_eq!(Layout::Browse.folds(), (true, true, true, false));
        assert_eq!(Layout::Graph.folds(), (false, true, true, true));
        // The window's layout is the browsing one with the list in the panel.
        assert_eq!(Layout::GraphWindow.folds(), Layout::Browse.folds());
        assert!(Layout::GraphWindow.in_window() && !Layout::Browse.in_window() && !Layout::Graph.in_window());
    }
}
