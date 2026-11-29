//! Saving and exporting STEM data. No GUI code.
//!
//! - [`hdf5::save_hdf5`]: HDF5 that HyperSpy opens directly, with calibration, original
//!   metadata and the viewer's layer stack.
//! - [`tiff::export_tiff`]: float32 or 16-bit TIFF with calibration ImageJ reads.
//! - [`render::export_png`], [`render::clipboard_image`]: colour-mapped images with an
//!   optional scale bar.
//! - [`csv::export_profile`]: line profiles.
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
pub mod recipe;
pub mod render;
pub mod safe;
pub mod tiff;
pub mod units;

pub use error::SaveError;
pub use hdf5::{Compression, Hdf5Options, SaveReport, SavedRecipe, read_recipes, save_hdf5};
pub use job::{Job, Progress, Stage};
pub use meta::{Meta, MetaMap};
pub use model::{Axis, BlockSource, Element, PixelType, Signal, Source};
pub use recipe::{RECIPE_VERSION, Recipe, RecipeLayer, RecipeValue};
pub use safe::IfExists;

/// The name of the HDF5 format, as shown to users.
pub const HDF5_FORMAT_NAME: &str = "HyperSpy (.hspy)";
/// The file extension of the HDF5 format.
pub const HDF5_EXTENSION: &str = "hspy";
