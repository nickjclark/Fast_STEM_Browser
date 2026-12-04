//! What the tools are given of the rest of the window each time they are used (`Around`), and what
//! they ask the window to do (`Event`, done in `glue.rs`).

use std::sync::Arc;

use fsb_engine::filters::fft_view::FftImage;
use fsb_engine::loader::Loaded;
use fsb_engine::measure::Scale;
use fsb_engine::Colormap;

use super::measure_ui::Image;
use crate::style::Pal;

/// The window as the tools read it: read only, built before each call.
pub(crate) struct Around {
    pub pal: Pal,
    /// The file and channel on screen: what the spot marks belong to.
    pub image: Option<(u64, usize)>,
    /// The line of that file the measurements belong to, at the picture's size.
    pub line: Option<Image>,
    /// The FFT (not log-polar) is in the main area, so measuring there is on the FFT.
    pub on_fft: bool,
    /// A 4D file's pattern pane was the last one pressed.
    pub on_pattern: bool,
    /// The colour map of the image on screen.
    pub shown_map: Colormap,
    /// The colour maps the image's and the FFT's measurements and marks stand out from.
    pub image_map: Colormap,
    pub fft_map: Colormap,
    /// A 4D file's pattern colour map.
    pub pattern_map: Colormap,
}

/// What the measurements panel reads besides `Around`.
pub(crate) struct PanelIn {
    /// The selected image as read, with its own calibration.
    pub own: Option<Arc<Loaded>>,
    /// How much larger a pixel of the result is than a pixel of the file's.
    pub growth: f64,
    /// The lattices of the layers on this image, switched on, each as its reciprocal basis.
    pub lattices: Vec<[[f64; 2]; 2]>,
    /// The newest FFT spot's distance from the middle, in cycles per pixel.
    pub last_spot: Option<f64>,
    /// Split image: both halves are measured.
    pub split: bool,
    /// The scale of a 4D file's patterns.
    pub pattern_scale: Scale,
}

/// What the tools ask of the rest of the window.
pub(crate) enum Event {
    /// Look for a spot near a click on the FFT: its number, the FFT, where, and how far.
    FindSpot { id: u64, fft: Arc<FftImage>, click: [f64; 2], reach: f64 },
    /// A right-click on the image was used, so the image's own menu stays shut.
    TookRight,
    /// A table to save as CSV.
    SaveCsv { what: &'static str, text: String },
    /// The pixel size of this image was set or cleared by hand.
    Rescaled(Arc<Loaded>),
}
