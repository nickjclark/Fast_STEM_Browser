//! The one place where the spectrum view meets the rest of the window. What the view reads comes in
//! as an [`Around`], built from the window's fields each time (`around!`); what it needs the
//! window to do comes back as an [`Event`], done here after each call. The only `impl App` of this
//! folder, apart from the dev build's scripted checks.

use eframe::egui::{self, Rect};

use super::around::{Event, around};
use crate::App;
use crate::picture::pane::PanZoom;

impl App {
    /// Does what the view asked in its last call.
    fn spectrum_events(&mut self) {
        for e in std::mem::take(&mut self.spec.events) {
            match e {
                Event::SetBox(file, id, params) => self.layers.set_box(file, id, params),
                Event::PaneChanged { dragging, released } => self.layers.link.pane_changed(dragging, released),
                Event::SetComp(tool, k) => self.layers.set_comp(tool, k),
            }
        }
    }

    /// The spectrum image the pane is of, once the engine has sent it.
    #[cfg(feature = "dev")]
    pub(crate) fn spectrum_signal(&self) -> Option<std::sync::Arc<fsb_engine::spectrum::EelsSignal>> {
        around!(self).signal()
    }

    /// The energy window box in hand, with its file and settings.
    #[cfg(feature = "dev")]
    pub(crate) fn spectrum_hand(&self) -> Option<(u64, fsb_engine::graph::BoxId, fsb_engine::filters::Params)> {
        around!(self).hand()
    }

    /// Nothing is being read or made for the spectrum view and the picture is the finished one
    /// (for `--screenshot`).
    #[cfg(feature = "dev")]
    pub(crate) fn spectrum_settled(&self) -> bool {
        if !self.spectrum_on() {
            return true;
        }
        self.spec.settled(&around!(self))
    }

    /// Once a frame: what was picked for the last spectrum image is let go when another comes, and
    /// the sums wanted for this one are made.
    pub(crate) fn spectrum_step(&mut self, ctx: &egui::Context) {
        let on = self.spectrum_on();
        let env = around!(self);
        self.spec.step(&env, on, ctx);
        self.spectrum_events();
    }

    /// What the image shows, for its label and for saving.
    pub(crate) fn spectrum_image_name(&self) -> Option<String> {
        self.spec.image_name(&around!(self))
    }

    /// On the image (`rect`, pan and zoom `view`): the pointer's position gives its spectrum, a
    /// click keeps it, a drag sums a rectangle. True while a drag is picking.
    pub(crate) fn spectrum_scan_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, view: &PanZoom) -> bool {
        let env = around!(self);
        self.spec.scan_input(&env, ui, resp, rect, view)
    }

    /// The positions picked, outlined on the image in `rect` (pan and zoom `pz`).
    pub(crate) fn spectrum_scan_draw(&self, ui: &egui::Ui, rect: Rect, pz: &PanZoom) {
        self.spec.scan_draw(ui, rect, pz);
    }

    /// The spectrum pane in `rect`: the curve, its axes, the energy window to drag.
    pub(crate) fn spectrum_plot(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let env = around!(self);
        self.spec.plot(&env, ui, rect);
        self.spectrum_events();
    }

    /// A pane's own buttons, right to left: the spectrum's Fit, Log and Sum (`plot`); the image's
    /// Sum, after its 1:1 and Fit.
    pub(crate) fn spectrum_corner(&mut self, ui: &mut egui::Ui, plot: bool) {
        let env = around!(self);
        self.spec.corner(&env, ui, plot);
        self.spectrum_events();
    }

    /// The strip of components is drawn: the box that is the spectrum view's tool has sent some.
    pub(crate) fn spectrum_comps_shown(&self) -> bool {
        self.spec.comps_shown(&around!(self))
    }

    /// The spectrum of a component is on the spectrum pane, for the checks.
    #[cfg(feature = "dev")]
    pub(crate) fn spectrum_component_shown(&self) -> Option<usize> {
        self.spec.component_shown(&around!(self))
    }

    /// The spectrum of the component picked, with its name, for the pane.
    #[cfg(feature = "dev")]
    pub(crate) fn spectrum_component_curve(&self) -> Option<(fsb_engine::spectrum::Curve, String)> {
        self.spec.component_curve(&around!(self))
    }

    /// The components under the panes: the scree plot, then each component's map.
    pub(crate) fn spectrum_strip(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let env = around!(self);
        self.spec.strip(&env, ui, rect);
        self.spectrum_events();
    }
}
