//! The one place where the 4D view meets the rest of the window. What the view reads comes in as an
//! [`Around`], built from the window's fields each time (`around!`); what it needs the window to do
//! comes back as an [`Event`], done here after each call. The only `impl App` of this folder, apart
//! from the dev build's scripted checks and benchmark.

use eframe::egui::{self, Rect};
use fsb_engine::graph::BoxId;

use super::FourDUi;
use super::around::{Event, Measuring, around};
use crate::App;
use crate::picture::pane::PanZoom;

impl App {
    /// Does what the view asked in its last call.
    fn fourd_events(&mut self) {
        for e in std::mem::take(&mut self.fourd.events) {
            match e {
                Event::SetBox(file, id, params) => self.layers.set_box(file, id, params),
                Event::PaneChanged { dragging, released } => self.layers.link.pane_changed(dragging, released),
                Event::SetComp(tool, k) => self.layers.set_comp(tool, k),
                Event::LookAt(file, out) => self.layers.look_at(file, out),
                Event::AddDetector => drop(self.layers.add_live_detector()),
                Event::SetConvergence(mrad) => self.layers.set_convergence(mrad),
                Event::SetMask(m) => self.layers.set_mask(m),
                Event::SaveCsv(what, text) => self.save_csv(what, text),
            }
        }
    }

    /// Nothing is being read or made for the 4D view and the picture is the finished one (for
    /// `--screenshot`).
    #[cfg(feature = "dev")]
    pub(crate) fn fourd_settled(&self) -> bool {
        self.fourd.settled(&around!(self), self.fourd_on())
    }

    /// The pattern of a component is on the pattern pane, for the checks.
    #[cfg(feature = "dev")]
    pub(crate) fn fourd_component_shown(&self) -> Option<usize> {
        self.fourd.component_shown()
    }

    /// Once a frame: what the last file picked is let go when another comes, and what is found
    /// once for each scan is found.
    pub(crate) fn fourd_step(&mut self) {
        let env = around!(self);
        self.fourd.step(&env);
        self.fourd_events();
    }

    /// The scan's rows and columns of positions, for the checks.
    #[cfg(feature = "dev")]
    pub(crate) fn fourd_scan_dims(&self) -> Option<[usize; 2]> {
        FourDUi::scan_dims(&around!(self))
    }

    /// What the image beside the pattern is called.
    pub(crate) fn fourd_image_name(&self) -> Option<String> {
        FourDUi::image_name(&around!(self))
    }

    /// The scale for measuring on the patterns: mrad a pixel when the bright disc and the
    /// convergence angle give it, else pixels.
    pub(crate) fn fourd_pattern_scale(&self) -> fsb_engine::measure::Scale {
        self.fourd.pattern_scale(&around!(self))
    }

    /// A pane's own buttons: the pattern's Profiles, Log, 1:1 and Fit, then Sum.
    pub(crate) fn fourd_corner(&mut self, ui: &mut egui::Ui, pattern: bool) {
        self.fourd.corner(&mut self.pic, ui, pattern);
    }

    /// The settings bar of a virtual detector.
    pub(crate) fn detector_bar(&mut self, ui: &mut egui::Ui, file: u64, id: BoxId) {
        let env = around!(self);
        self.fourd.detector_bar(&env, ui, file, id);
        self.fourd_events();
    }

    /// On the scan image (`rect`, pan and zoom `view`): a click picks a position, a drag a
    /// rectangle of them. True while a drag is picking.
    pub(crate) fn fourd_scan_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect, view: &PanZoom, img_w: usize) -> bool {
        let env = around!(self);
        let view = self.fourd.on_scan(&env, view, img_w);
        self.fourd.scan_input(&env, ui, resp, rect, &view)
    }

    /// The scan positions picked, outlined on the scan image in `rect` (pan and zoom `pz`).
    pub(crate) fn fourd_scan_draw(&self, ui: &egui::Ui, rect: Rect, pz: &PanZoom) {
        self.fourd.scan_draw(ui, rect, pz);
    }

    /// The strip of components is drawn.
    pub(crate) fn fourd_comps_shown(&self) -> bool {
        FourDUi::comps_shown(&around!(self))
    }

    /// The components under the panes.
    pub(crate) fn fourd_strip(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let env = around!(self);
        self.fourd.strip(&env, ui, rect);
        self.fourd_events();
    }

    /// The pattern pane, in `rect`.
    pub(crate) fn fourd_pattern(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let tools = self.tools_around();
        let scale = self.fourd_pattern_scale();
        let env = around!(self);
        let mut meas = Measuring { measure: &mut self.measure, tools, scale };
        self.fourd.pattern(&env, &mut self.pic, &mut meas, ui, rect);
        self.fourd_events();
    }

    /// The patterns' display settings, in the Display section and the pattern's right-click menu.
    pub(crate) fn pattern_display(&mut self, ui: &mut egui::Ui, full: bool, with_map: bool) {
        let env = around!(self);
        self.fourd.pattern_display(&env, &mut self.pic, ui, full, with_map);
    }
}
