//! The window's own code for particular filters, beyond what the engine's `Filter` methods say:
//! Bragg's apertures and spot list, Strain (GPA)'s spots and reference area, the view Noise2Void
//! is added from. Each entry is written in that filter's own file; shared code asks here, and never checks
//! a filter's id.

use fsb_engine::filters::fft_view::FftImage;
use fsb_engine::filters::{Filter, Plane};
use eframe::egui::{self, Pos2, Rect};

use super::around::{Around, Event};
use super::rows::OpenLayer;
use super::LayerPanel;
use crate::App;
use crate::picture::fft_pane::FftView;
use crate::tools::overlays::scene::Marks;

/// What the window adds for one filter.
pub(crate) struct FilterUi {
    /// The filter it is for, by its id.
    pub id: &'static str,
    /// Each frame, whether its layer is selected or not: to let go of what it holds when it
    /// isn't.
    pub every_frame: Option<fn(&mut LayerPanel)>,
    /// Each frame while its layer is selected, with that layer's input once it is known. The
    /// layer's pixels are then kept ready for it.
    pub step: Option<fn(&mut LayerPanel, &egui::Context, Option<&Plane>)>,
    /// Its rows in the settings bar, under its settings. Returns true if a setting changed.
    pub rows: Option<fn(&mut LayerPanel, &Around, &mut egui::Ui, &mut OpenLayer) -> bool>,
    /// Its buttons under its settings, in its row and on its opened box. They hand back what was
    /// pressed to the window's step; nothing is changed while drawing.
    pub buttons: Option<fn(&Around, &mut egui::Ui, &OpenLayer) -> Option<Event>>,
    /// Opens the view it is added from ([`Filter::added_from_view`]).
    pub open_view: Option<fn(&mut App)>,
    /// A press or drag on its input (Before) while it is selected: true if it took it, so that
    /// the image doesn't pan (Crop's rectangle).
    pub input: Option<fn(&mut LayerPanel, &Around, &egui::Ui, &egui::Response, &crate::tools::overlays::ImagePane) -> bool>,
    /// A press, drag or click on the FFT of its input while it is selected, in the pane `rect`:
    /// true if it took it, so that the FFT doesn't pan or take a mark (Bragg's apertures,
    /// Strain's spots).
    pub fft_input: Option<fn(&mut LayerPanel, &Around, &egui::Ui, &egui::Response, Rect, &FftImage, &FftView) -> bool>,
    /// What it draws over an FFT while it is selected, in cycles per image pixel; `pointer` is
    /// where the pointer is over the pane.
    pub fft_marks: Option<fn(&LayerPanel, &Around, Rect, &FftImage, &FftView, Option<Pos2>) -> Option<Marks>>,
    /// What the button that brings its tool beside the picture says: what it opens.
    pub edit: Option<&'static str>,
}

impl FilterUi {
    pub(crate) const NONE: FilterUi = FilterUi { id: "", every_frame: None, step: None, rows: None, buttons: None, open_view: None, input: None, fft_input: None, fft_marks: None, edit: None };
}

/// Rotate's kept rectangle is drawn over its input.
const ROTATE_UI: FilterUi = FilterUi { id: "rotate", edit: Some("Edit rectangle"), ..FilterUi::NONE };

const ALL: &[FilterUi] = &[crate::filter_tools::bragg_ui::FILTER_UI, crate::filter_tools::gpa_ui::FILTER_UI, crate::n2v::glue::FILTER_UI, crate::filter_tools::crop_ui::FILTER_UI, ROTATE_UI];

/// Every filter's window extras.
pub(crate) fn all() -> &'static [FilterUi] {
    ALL
}

impl LayerPanel {
    /// A press or drag on the selected layer's input, for a filter that takes one there.
    pub(crate) fn filter_input(&mut self, a: &Around, ui: &egui::Ui, resp: &egui::Response, pane: &crate::tools::overlays::ImagePane) -> bool {
        let Some(o) = self.open_layer() else { return false };
        match of(o.filter.as_ref()).and_then(|x| x.input) {
            Some(take) => take(self, a, ui, resp, pane),
            None => false,
        }
    }

    /// A press, drag or click on the FFT of the selected layer's input, for a filter that takes
    /// one there.
    pub(crate) fn filter_fft_input(&mut self, a: &Around, ui: &egui::Ui, resp: &egui::Response, rect: Rect, m: &FftImage, v: &FftView) -> bool {
        let Some(o) = self.open_layer() else { return false };
        match of(o.filter.as_ref()).and_then(|x| x.fft_input) {
            Some(take) => take(self, a, ui, resp, rect, m, v),
            None => false,
        }
    }

    /// What the selected layer draws over an FFT in the pane `rect`.
    pub(crate) fn filter_fft_marks(&self, a: &Around, rect: Rect, m: &FftImage, v: &FftView, pointer: Option<Pos2>) -> Option<Marks> {
        let o = self.open_layer()?;
        of(o.filter.as_ref()).and_then(|x| x.fft_marks).and_then(|marks| marks(self, a, rect, m, v, pointer))
    }
}

/// The window's extras for the filter with this id, if it has any.
pub(crate) fn by_id(id: &str) -> Option<&'static FilterUi> {
    ALL.iter().find(|x| x.id == id)
}

/// The window's extras for this filter, if it has any.
pub(crate) fn of(f: &dyn Filter) -> Option<&'static FilterUi> {
    ALL.iter().find(|x| x.id == f.id())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_is_for_a_filter_and_every_filter_added_from_a_view_has_one() {
        let reg = fsb_engine::filters::Registry::builtin();
        for (i, x) in ALL.iter().enumerate() {
            assert!(reg.get(x.id).is_some(), "{} is not a filter", x.id);
            assert!(ALL[..i].iter().all(|y| y.id != x.id), "{} twice", x.id);
        }
        for f in &reg.filters {
            assert_eq!(f.added_from_view(), of(f.as_ref()).is_some_and(|x| x.open_view.is_some()), "{}", f.id());
        }
    }
}
