//! Where tools used with the mouse on the image or the FFT plug in: today the rulers, the FFT
//! region, the FFT spot marks and Strain (GPA)'s reference area. To add a tool, write it in its own file and add one line to each
//! list below that it needs. Earlier lines get the mouse first. A tool gives what it draws as a
//! list of marks (`scene.rs`), which the lists here paint and a picture of the pane asks for too.
//!
//! The same code draws the main area, the small pane and both halves of a split, so a tool that
//! keeps something per pane must key it by `side`.

use std::sync::Arc;

use fsb_engine::filters::fft_view::{FftImage, Pixels, angle_deg};
use eframe::egui::{self, Pos2, Rect};

use crate::App;
use crate::picture::fft_pane::{FftView, unit_of};

pub(crate) mod scene;
pub(crate) mod shapes;
use self::scene::{Marks, OnScreen};
use crate::picture::pane::PanZoom;
use crate::picture::polar_view::PolarView;

/// An image pane, as a tool on it sees it.
pub(crate) struct ImagePane<'a> {
    pub rect: Rect,
    pub view: &'a PanZoom,
    /// The image's size in pixels.
    pub w: usize,
    pub h: usize,
    pub nm_per_px: Option<f64>,
    /// In the main area, not the small pane.
    pub main: bool,
}

/// The version of the image a pane shows: its id and its pixels.
pub(crate) struct Shown<'a> {
    pub side: usize,
    pub plane: u64,
    pub pixels: &'a Pixels,
}

impl App {
    /// A press or drag on the image. True if a tool took it, so that the image doesn't pan.
    pub(crate) fn image_tools_input(&mut self, ui: &egui::Ui, resp: &egui::Response, pane: &ImagePane) -> bool {
        // The reference area being drawn first (only once Area is chosen), then a measurement,
        // then a ruler on top of the region.
        let used = self.gpa_reference_input(ui, resp, pane)
            || self.measure_input(ui, resp, pane)
            || self.drag_rulers(resp, pane.view, pane.rect, pane.w as f32, pane.h as f32)
            || self.drag_region(ui, resp, pane.view, pane.rect, pane.w, pane.h, pane.nm_per_px);
        // A right-click on a ruler, unless a measurement took it.
        self.marks_right_image(resp, pane.view, pane.rect);
        used
    }

    /// Drawn over the image, in this order. `shown` is `None` while the pane's version has no
    /// picture yet.
    pub(crate) fn image_tools_draw(&mut self, ui: &egui::Ui, pane: &ImagePane, shown: Option<Shown>) {
        let painter = ui.painter_at(pane.rect);
        let mut marks = Marks::default();
        marks.append(self.region_marks(pane.w, pane.h, pane.nm_per_px).unwrap_or_default());
        // Strain's reference area is in the main area only.
        marks.append(self.gpa_reference_marks(pane.w, pane.h).filter(|_| pane.main).unwrap_or_default());
        // Rulers read the pixels under them, so they need this version's own.
        if let Some(s) = &shown {
            marks.append(self.ruler_marks(pane.rect, pane.view, s.pixels, pane.nm_per_px, Some((s.side, s.plane))));
        }
        let to = OnScreen { point: &|p| pane.view.to_screen(pane.rect, egui::vec2(p[0] as f32, p[1] as f32)), length: &|u| (u * pane.view.zoom as f64) as f32, pane: pane.rect };
        scene::paint_on_screen(&painter, &to, marks.all());
        // Measuring gives its marks in screen points.
        scene::paint_on_screen(&painter, &OnScreen::points(pane.rect), self.measure_marks(ui.ctx(), pane, shown.as_ref()).all());
    }

    /// A click on the FFT at `q`. `find_in` is the FFT that spots are looked for in. Bragg's
    /// clicks are taken before this, in `bragg_input_fft`.
    pub(crate) fn fft_tools_click(&mut self, find_in: &Arc<FftImage>, v: &FftView, rect: Rect, q: Pos2) {
        self.fft_click(find_in, v, rect, q);
    }

    /// Drawn over the FFT.
    pub(crate) fn fft_tools_draw(&self, ui: &egui::Ui, rect: Rect, m: &FftImage, v: &FftView) {
        self.layer_tools_fft_draw(ui, rect, m, v);
        let unit = unit_of(m);
        let to = OnScreen { point: &|p| v.to_screen(rect, [p[0] * unit, p[1] * unit]), length: &|u| (u * unit / v.per_point(rect)) as f32, pane: rect };
        scene::paint_on_screen(&ui.painter_at(rect), &to, self.spot_marks(m.nm_per_px).all());
    }

    /// A click on the log-polar FFT.
    pub(crate) fn polar_tools_click(&mut self, find_in: &Arc<FftImage>, v: &PolarView, pic: Rect, q: Pos2) {
        self.polar_click(find_in, v, pic, q);
    }

    /// Drawn over the log-polar FFT.
    pub(crate) fn polar_tools_draw(&self, ui: &egui::Ui, pic: Rect, m: &FftImage, v: &PolarView) {
        let unit = unit_of(m);
        let to = OnScreen { point: &|f| Pos2::new(v.x_of(pic, angle_deg(f)), v.y_of(pic, (f[0].hypot(f[1]) * unit).ln())), length: &|_| 0.0, pane: pic };
        scene::paint_on_screen(&ui.painter_at(pic), &to, self.spot_marks_polar(m.nm_per_px, false).all());
    }
}
