//! Saving and exporting STEM data. No GUI code.
//!
//! - [`hdf5::save_hdf5`]: HDF5 that HyperSpy opens directly, with calibration, original
//!   metadata and the viewer's layer stack.
//! - [`tiff::export_tiff`]: float32 or 16-bit TIFF with calibration ImageJ reads.
//! - [`render::export_png`], [`render::clipboard_image`]: colour-mapped images with an
//!   optional scale bar.
//! - [`csv::export_profile`]: line profiles.
//! - [`video::GifFile`]: animated GIFs of colour-mapped pictures.
//! - [`mp4::Mp4File`]: MP4 videos (H.264 by x264), with the `mp4` feature.
//!
//! Every save goes to a temporary file and is renamed into place, never replaces an existing
//! file unless told to, reports progress and can be cancelled.

pub mod csv;
pub mod error;
pub mod font;
pub mod hdf5;
pub mod job;
pub mod meta;
pub mod model;
#[cfg(feature = "mp4")]
pub mod mp4;
pub mod recipe;
pub mod render;
pub mod safe;
pub mod text;
pub mod tiff;
pub mod units;
pub mod video;

pub use error::SaveError;
pub use hdf5::{Compression, Hdf5Options, SaveReport, SavedFilters, SavedGraph, SavedRecipe, read_filter_records, read_graphs, read_recipes, save_hdf5};
pub use job::{Job, Progress, Stage};
pub use meta::{Meta, MetaMap};
pub use model::{Axis, BlockSource, Element, PixelType, Signal, Source};
pub use recipe::{RECIPE_VERSION, Recipe, RecipeLayer, RecipeValue};
pub use safe::IfExists;

static SOFTWARE: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// The program and build that writes the files (e.g. "Fast STEM Browser 0.1.0 (1a2b3c4d5)"),
/// recorded in every file saved: a TIFF's Software tag, a PNG's Software text, an HSPY's
/// `software` attribute and its filter stacks. Set once at start-up.
pub fn set_software(s: impl Into<String>) {
    let _ = SOFTWARE.set(s.into());
}

/// What `set_software` was given, or this library's own name and version.
pub fn software() -> &'static str {
    SOFTWARE.get().map_or(concat!("fsb_save ", env!("CARGO_PKG_VERSION")), String::as_str)
}

/// The name of the HDF5 format, as shown to users.
pub const HDF5_FORMAT_NAME: &str = "HyperSpy (.hspy)";
/// The file extension of the HDF5 format.
pub const HDF5_EXTENSION: &str = "hspy";
