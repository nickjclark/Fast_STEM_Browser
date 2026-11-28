//! PCA tools for STEM data, with no GUI code.
//!
//! - [`patch`]: patch-PCA denoising of one image, or of several registered channels together.
//! - [`spectrum`]: PCA of a spectrum image (x, y, energy) within a memory limit.
//! - [`peaks`]: fast search for atom-column peaks.
//! - [`lattice`]: lattice spacings measured from the image's FFT.
//! - [`decomp`]: the decomposition engine both PCA tools share.
//!
//! Every setting is a [`Setting`]: a value, or `Auto`. `Auto` fills in what the manual route
//! would use, and the filled-in values are returned so a user interface can show them.
//!
//! Long calls take a [`Control`], which carries cancel and progress. They run on the current
//! rayon thread pool, so a caller limits threads with `pool.install(..)`.

pub mod control;
pub mod decomp;
pub mod filter;
pub mod lattice;
pub mod par;
pub mod patch;
pub mod peaks;
pub mod setting;
pub mod spectrum;

pub use control::{Control, Error};
pub use setting::Setting;
