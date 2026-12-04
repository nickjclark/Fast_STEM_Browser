//! The frame the 4D and spectrum views share in the main area: the view's own pane on the left
//! (the diffraction pattern, the spectrum), the image on the right, each pane's buttons at its
//! top right, the divider between them and the work going on. Each view draws its own panes,
//! buttons and picks (`fourd`, `spectrum`); this lays them out and says which view is on.

use std::sync::atomic::Ordering;
use std::time::Duration;

use eframe::egui::{self, Color32, Pos2, Rect, RichText};
use fsb_engine::task::Bar;

use crate::graph::LayerPanel;
use crate::picture::viewer::Viewer;
use crate::style::Pal;

/// A view that takes the main area beside the image: a file's 4D-STEM data, or its spectrum image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SideView {
    FourD,
    Spectrum,
}

/// The height of the components' strip under the panes.
pub(crate) const STRIP_H: f32 = 96.0;

impl SideView {
    /// The view beside the image now, if any, by what the output on screen is ([`Viewer`]): the
    /// 4D view for the picture of a scan, the spectrum view for the picture of a spectrum image,
    /// none for an image made of images or a plot. For an image, the tool of a box whose Edit was
    /// pressed (a detector, an energy window) brings its view beside it. `shown`: an image is on screen.
    pub(crate) fn of(layers: &LayerPanel, shown: bool) -> Option<SideView> {
        if !shown {
            return None;
        }
        match layers.viewer() {
            Viewer::FourD { .. } => Some(SideView::FourD),
            Viewer::Image => layers.scan_view().map(|_| SideView::FourD).or_else(|| layers.spectrum_view().map(|_| SideView::Spectrum)),
            Viewer::Spectrum { .. } => Some(SideView::Spectrum),
            Viewer::Plot => None,
        }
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
