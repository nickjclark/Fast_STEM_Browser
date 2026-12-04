//! The window's own code for particular filters: Bragg's apertures, Strain's spots and reference
//! area, Crop's rectangle, the plots a tool measures, and what a selected layer adds outside its
//! settings. The panel that holds them is in `graph/`.

pub(crate) mod bragg_ui;
pub(crate) mod crop_ui;
pub(crate) mod fft_spots;
pub(crate) mod gpa_ui;
pub(crate) mod layer_tools;
pub(crate) mod tool_plots;
