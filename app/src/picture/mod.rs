//! The image area: the main view and its status line, the panes and the GPU view they are drawn
//! with, the comparison views, the FFT and log-polar panes, the frame of the 4D and spectrum
//! views, and colour, gamma and limits.

pub(crate) mod around;
pub(crate) mod cmap_picker;
pub(crate) mod colour;
pub(crate) mod compare;
pub(crate) mod display;
pub(crate) mod fft_pane;
pub(crate) mod glue;
pub(crate) mod main_view;
pub(crate) mod pane;
pub(crate) mod panel;
pub(crate) mod polar_view;
pub(crate) mod side_view;
pub(crate) mod tiles;
pub(crate) mod viewer;
pub(crate) mod view;
