//! The frame the 4D and spectrum views share in the main area: the view's own pane on the left
//! (the diffraction pattern, the spectrum), the image on the right, each pane's buttons at its
//! top right, the divider between them, the work going on, and the components in a strip under
//! both. Each view draws its own panes, buttons and picks (`fourd`, `spectrum`); this lays
//! them out and says which view is on.

use std::sync::atomic::Ordering;
use std::time::Duration;

use eframe::egui::{self, Color32, Pos2, Rect, RichText};
use fsb_engine::task::Bar;

use crate::App;
use crate::picture::compare::{Part, Which};
use crate::picture::viewer::Viewer;
use crate::style::Pal;

/// A view that takes the main area beside the image: a file's 4D-STEM data, or its spectrum image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SideView {
    FourD,
    Spectrum,
}

/// The height of the components' strip under the panes.
const STRIP_H: f32 = 96.0;

impl App {
    /// The view beside the image now, if any, by what the output on screen is ([`Viewer`]): the
    /// 4D view for the picture of a scan, the spectrum view for the picture of a spectrum image,
    /// none for an image made of images or a plot. The panes of the two views are drawn by the
    /// sessions of `fourd` and `spectrum`, which stand for a file that is open in them: where the
    /// output is a scan or spectrum image and no session of that file is open, there is no pane
    /// to draw. For an image, the session of the file shown decides, as it has always done: a 4D
    /// file's own image is the one its session makes.
    pub(crate) fn side_view(&self) -> Option<SideView> {
        let s = self.shown.as_ref()?;
        let session = if self.spec.shows(s) {
            Some(SideView::Spectrum)
        } else if self.fourd.shows(s) {
            Some(SideView::FourD)
        } else {
            None
        };
        match self.layers.viewer() {
            Viewer::Image => session,
            Viewer::FourD { .. } => session.filter(|v| *v == SideView::FourD),
            Viewer::Spectrum { .. } => session.filter(|v| *v == SideView::Spectrum),
            Viewer::Plot => None,
        }
    }

    /// The 4D view is on: a 4D file is shown.
    pub(crate) fn fourd_on(&self) -> bool {
        self.side_view() == Some(SideView::FourD)
    }

    /// The spectrum view is on: a file with a spectrum image is shown.
    pub(crate) fn spectrum_on(&self) -> bool {
        self.side_view() == Some(SideView::Spectrum)
    }

    /// The main area in a side view: its own pane on the left, the image (`w`) on the right, and
    /// the components under both when there are some.
    pub(crate) fn side_by_side(&mut self, ui: &mut egui::Ui, rect: Rect, view: SideView, w: Which) {
        let comps = match view {
            SideView::FourD => self.fourd.s.comps.is_some(),
            SideView::Spectrum => self.spec.s.comps.is_some(),
        };
        let strip = if comps { STRIP_H } else { 0.0 };
        let panes = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.bottom() - strip));
        let mid = crate::picture::main_view::beside_mid(panes, self.pic.beside_split);
        let a = Rect::from_min_max(panes.min, Pos2::new(mid - 1.0, panes.bottom()));
        let b = Rect::from_min_max(Pos2::new(mid + 1.0, panes.top()), panes.max);
        match view {
            SideView::FourD => {
                // Measuring goes to the pane last pressed.
                if let Some(q) = ui.input(|i| if i.pointer.any_pressed() { i.pointer.press_origin() } else { None }) {
                    if a.contains(q) {
                        self.fourd.on_pattern = true;
                    } else if b.contains(q) {
                        self.fourd.on_pattern = false;
                    }
                }
                self.fourd_pattern(ui, a);
            }
            SideView::Spectrum => {
                self.spectrum_plot(ui, a);
                // Said again by the image's input while the pointer is on it.
                self.spec.s.hover = None;
            }
        }
        let slot = self.pic.slots.slot("main right");
        self.pic.drawn.push((Part::Image(w), b, true));
        self.image_in(ui, b, true, w, slot, 0, Some(view));
        let pz = self.pic.im;
        let name = match view {
            SideView::FourD => {
                self.fourd_scan_draw(ui, b, &pz);
                self.fourd_image_name()
            }
            SideView::Spectrum => {
                self.spectrum_scan_draw(ui, b, &pz);
                self.spectrum_image_name()
            }
        };
        if let Some(name) = name {
            self.part_label(ui, b, Which::Final, &name);
        }
        self.side_corner(ui, a, view, true);
        self.side_corner(ui, b, view, false);
        self.beside_divider(ui, panes, mid);
        let p = self.pal;
        let work = self.layers.engine.work();
        match view {
            SideView::FourD => {
                let mut jobs = self.fourd_bars();
                jobs.extend(work);
                jobs_box(ui, panes, &p, &jobs, self.fourd.s.failures().as_deref(), false);
            }
            SideView::Spectrum => {
                let mut jobs = self.spec.s.bars();
                jobs.extend(work);
                if jobs_box(ui, panes, &p, &jobs, self.spec.s.error.as_deref(), true) {
                    self.spec.s.error = None;
                }
            }
        }
        if strip > 0.0 {
            let r = Rect::from_min_max(Pos2::new(rect.left(), panes.bottom()), rect.max);
            ui.painter().rect_filled(r, 0.0, p.bg2);
            match view {
                SideView::FourD => self.fourd_strip(ui, r),
                SideView::Spectrum => self.spectrum_strip(ui, r),
            }
        }
        self.layers.note_rect("cursor_echo", Rect::NOTHING);
    }

    /// A pane's buttons at its top right: the view's own on its pane (`left`); on the image, 1:1
    /// and Fit, then the view's.
    fn side_corner(&mut self, ui: &mut egui::Ui, rect: Rect, view: SideView, left: bool) {
        let right = rect.right() - 6.0 * f32::from(!left);
        let area = Rect::from_min_size(Pos2::new(right - 262.0, rect.top() + 6.0), egui::vec2(256.0, 22.0));
        let ppp = ui.ctx().pixels_per_point();
        ui.scope_builder(egui::UiBuilder::new().max_rect(area).layout(egui::Layout::right_to_left(egui::Align::Center)), |ui| {
            if !left {
                if ui.small_button("1:1").clicked() {
                    self.pic.im.actual_pixels(ppp);
                }
                if ui.small_button("Fit").clicked() {
                    self.pic.im.fit = true;
                }
            }
            match view {
                SideView::FourD => self.fourd_corner(ui, left),
                SideView::Spectrum => self.spectrum_corner(ui, left),
            }
        });
    }
}

/// The work going on, at the bottom left of `rect`: each with how far it has got and a Stop, and
/// above them `note` (what went wrong), with × to clear it if `clearable`. True when × was
/// pressed.
pub(crate) fn jobs_box(ui: &mut egui::Ui, rect: Rect, p: &Pal, jobs: &[Bar], note: Option<&str>, clearable: bool) -> bool {
    if jobs.is_empty() && note.is_none() {
        return false;
    }
    let h = 26.0 * jobs.len() as f32 + 8.0 + if note.is_some() { 34.0 } else { 0.0 };
    let area = Rect::from_min_size(Pos2::new(rect.left() + 8.0, rect.bottom() - h - 8.0), egui::vec2(380.0_f32.min(rect.width() - 16.0), h));
    ui.painter().rect_filled(area, 4.0, Color32::from_black_alpha(170));
    let mut clear = false;
    ui.scope_builder(egui::UiBuilder::new().max_rect(area.shrink(4.0)), |ui| {
        let label = |n: &str| egui::Label::new(RichText::new(n).size(11.0).color(p.warn)).wrap();
        match note {
            Some(n) if clearable => {
                ui.horizontal(|ui| {
                    ui.add(label(n));
                    if ui.small_button("×").clicked() {
                        clear = true;
                    }
                });
            }
            Some(n) => {
                ui.add(label(n));
            }
            None => {}
        }
        for Bar { frac: fr, what, stop } in jobs {
            ui.horizontal(|ui| {
                let bar = if *fr < 0.0 {
                    egui::ProgressBar::new(0.0).animate(true).text(RichText::new(what).size(11.5))
                } else {
                    egui::ProgressBar::new(*fr).text(RichText::new(format!("{what}  {:.0} %", fr * 100.0)).size(11.5))
                };
                ui.add(bar.desired_width(ui.available_width() - 50.0));
                if let Some(stop) = stop.as_ref().filter(|s| !s.load(Ordering::Relaxed)) {
                    if ui.small_button("Stop").clicked() {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    if !jobs.is_empty() {
        ui.ctx().request_repaint_after(Duration::from_millis(150));
    }
    clear
}
