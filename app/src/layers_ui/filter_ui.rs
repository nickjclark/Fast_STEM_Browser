//! The window's own code for particular filters, beyond what the engine's `Filter` methods say:
//! Bragg's apertures and spot list, Strain (GPA)'s reference area, the view Noise2Void is added
//! from. Each entry is written in that filter's own file; shared code asks here, and never checks
//! a filter's id.

use fsb_engine::layers::{Filter, Plane};
use eframe::egui;

use super::rows::OpenLayer;
use crate::App;

/// What the window adds for one filter.
pub(crate) struct FilterUi {
    /// The filter it is for, by its id.
    pub id: &'static str,
    /// Each frame, whether its layer is selected or not: to let go of what it holds when it
    /// isn't.
    pub every_frame: Option<fn(&mut App)>,
    /// Each frame while its layer is selected, with that layer's input once it is known. The
    /// layer's pixels are then kept ready for it.
    pub step: Option<fn(&mut App, &egui::Context, Option<&Plane>)>,
    /// Its rows in the settings bar, under its settings. Returns true if a setting changed.
    pub rows: Option<fn(&mut App, &mut egui::Ui, &mut OpenLayer) -> bool>,
    /// Opens the view it is added from ([`Filter::added_from_view`]).
    pub open_view: Option<fn(&mut App)>,
}

impl FilterUi {
    pub(crate) const NONE: FilterUi = FilterUi { id: "", every_frame: None, step: None, rows: None, open_view: None };
}

const ALL: &[FilterUi] = &[super::bragg_ui::FILTER_UI, super::gpa_ui::FILTER_UI, crate::n2v_ui::FILTER_UI];

/// Every filter's window extras.
pub(crate) fn all() -> &'static [FilterUi] {
    ALL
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
        let reg = fsb_engine::layers::Registry::builtin();
        for (i, x) in ALL.iter().enumerate() {
            assert!(reg.get(x.id).is_some(), "{} is not a filter", x.id);
            assert!(ALL[..i].iter().all(|y| y.id != x.id), "{} twice", x.id);
        }
        for f in &reg.filters {
            assert_eq!(f.added_from_view(), of(f.as_ref()).is_some_and(|x| x.open_view.is_some()), "{}", f.id());
        }
    }
}
