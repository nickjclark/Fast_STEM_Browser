//! What a tool on the image or the FFT is given of a pane: its place and size, and the version of
//! the image it shows. The lists that say which tools take the mouse and draw, in order, are in
//! `glue.rs`: to add a tool, write it in its own file and add one line to each list that it needs.
//! Earlier lines get the mouse first. A tool gives what it draws as a list of marks (`scene.rs`),
//! which the lists paint and a picture of the pane asks for too.
//!
//! The same code draws the main area, the small pane and both halves of a split, so a tool that
//! keeps something per pane must key it by `side`.

use fsb_engine::filters::fft_view::Pixels;
use eframe::egui::Rect;

pub(crate) mod scene;
pub(crate) mod shapes;
use crate::picture::pane::PanZoom;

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
