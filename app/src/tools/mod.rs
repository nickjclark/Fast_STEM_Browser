//! The tools used with the mouse on the image and the FFT, and the bar above the image. Each
//! tool is its own struct, given what it reads of the window (`around.rs`) and handing back what it
//! asks of it; `glue.rs` is where the window gives and does that, and where the bar is.
//!
//! The tools: measuring (`measure_ui.rs`), rulers and spot marks (`marks.rs`) and the FFT region
//! (`region.rs`); where they plug into the picture is `overlays.rs`.

pub(crate) mod around;
pub(crate) mod glue;
pub(crate) mod marks;
pub(crate) mod measure_ui;
pub(crate) mod overlays;
pub(crate) mod region;
