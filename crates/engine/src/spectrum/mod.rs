//! Spectrum images (scan x, scan y, energy) from Velox EMD files (EELS and EDS) and DM files,
//! with no user interface.
//!
//! - [`open`] reads what a file holds: a Velox file without reading its cubes (EDS streams are
//!   decoded by [`SpectrumFile::read_eds`]), a DM spectrum image into memory.
//! - [`EelsSignal`] gives the spectrum at a pixel, summed spectra and energy-window images,
//!   reading only what each call needs.
//! - [`EnergyIndex`] is a precomputed table that makes energy-window images fast enough to drag.
//! - [`decompose`] runs the PCA in `fsb_pca` on a whole cube or a region.
//!
//! Long calls take a [`Control`] for cancel and progress, and a memory limit in bytes. They run on
//! the current rayon pool.

mod access;
mod background;
pub mod boxes;
mod decompose;
mod dm;
mod eds;
pub mod edges;
mod nmf;
pub mod picks;
mod comps;
mod store;
mod velox;
pub mod xray_lines;
mod zero_loss;

use std::fmt;
use std::ops::Range;

pub use access::{EnergyIndex, WindowInfo};
pub use background::{PowerLaw, edge_onset, fit_power_law, power_law_channels};
pub use comps::{Comps, Curve, MOST_COMPS, run_pca};
pub(crate) use comps::{item_name, kind_label, limit, rebuilt, removed, run_nmf, whole_map, with_control};
pub use eds::EdsStreams;
pub use zero_loss::{PLACE, Peak, Place, ZeroLoss, peak_of, search_channels, zero_loss, zero_loss_full};
pub use nmf::{SpectrumNmf, nmf};
pub use decompose::{ComponentAdvice, CountSource, Floor, PcaRegion, SpectrumDecomposition, binned_axis, decompose, decompose_binned, decompose_floored};
pub use fsb_pca::{Control, Setting};
pub use fsb_pca::spectrum::SpectrumSettings;
pub(crate) use dm::{is_spectrum as dm_is_spectrum, kinds as dm_kinds, sum_image as dm_sum_image};
pub(crate) use velox::info_lines;
pub use velox::{Acquisition, EdsContent, EelsSignal, ImageInfo, LossKind, Spatial, SpatialSource, SpectrumFile, open};

/// Why a spectrum-image call did not work. The text is written for the user.
#[derive(Clone, Debug, PartialEq)]
pub enum SpectrumError {
    /// A Dropbox or OneDrive placeholder. It was not opened, so nothing was downloaded.
    OnlineOnly,
    /// Not a `.emd` file.
    NotEmd,
    /// The file could not be read at all.
    Unreadable(String),
    /// The file is shorter than it says it should be.
    Truncated { have: u64, need: u64 },
    /// The file's structure is broken or contradicts itself.
    Damaged(String),
    /// The file holds EDS but no EELS spectrum image.
    EdsOnly(String),
    /// The file holds no spectrum image.
    NoSpectrumImage,
    /// A valid file stored in a way this reader does not handle.
    Unsupported(String),
    /// The call needs more memory than its limit.
    OverMemory { what: String, need: u64, limit: u64 },
    /// The request itself is wrong, such as a rectangle outside the scan.
    Invalid(String),
    /// The caller asked it to stop.
    Cancelled,
}

/// A size for the user, in the unit that suits it.
fn size_text(b: u64) -> String {
    let v = b as f64;
    match b {
        0..1_000 => format!("{b} bytes"),
        1_000..1_000_000 => format!("{:.1} KB", v / 1e3),
        1_000_000..1_000_000_000 => format!("{:.1} MB", v / 1e6),
        _ => format!("{:.2} GB", v / 1e9),
    }
}

impl fmt::Display for SpectrumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use SpectrumError::*;
        match self {
            OnlineOnly => write!(f, "Online-only file"),
            NotEmd => write!(f, "Not a Velox .emd file"),
            Unreadable(e) => write!(f, "Unreadable: {e}"),
            Truncated { have, need } => write!(
                f,
                "File incomplete: {} of {}",
                size_text(*have),
                size_text(*need)
            ),
            Damaged(e) => write!(f, "Damaged: {e}"),
            EdsOnly(e) => write!(f, "EDS only ({e}), not supported"),
            NoSpectrumImage => write!(f, "No spectrum image"),
            Unsupported(e) => write!(f, "Unsupported: {e}"),
            OverMemory { what, need, limit } => write!(f, "{what}: needs {}, limit {}", size_text(*need), size_text(*limit)),
            Invalid(e) => write!(f, "{e}"),
            Cancelled => write!(f, "Stopped"),
        }
    }
}

impl std::error::Error for SpectrumError {}

impl From<fsb_pca::Error> for SpectrumError {
    fn from(e: fsb_pca::Error) -> Self {
        match e {
            fsb_pca::Error::Cancelled => SpectrumError::Cancelled,
            fsb_pca::Error::Invalid(s) => SpectrumError::Invalid(s),
            fsb_pca::Error::Source(s) => SpectrumError::Unreadable(s),
        }
    }
}

pub type Result<T> = std::result::Result<T, SpectrumError>;

/// A rectangle of scan positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    pub fn full(nx: usize, ny: usize) -> Self {
        Rect { x: 0, y: 0, w: nx, h: ny }
    }

    pub fn pixels(&self) -> usize {
        self.w * self.h
    }

    pub(crate) fn check(&self, nx: usize, ny: usize) -> Result<()> {
        let inside = self.w > 0 && self.h > 0 && self.x.checked_add(self.w).is_some_and(|e| e <= nx) && self.y.checked_add(self.h).is_some_and(|e| e <= ny);
        if inside {
            Ok(())
        } else {
            Err(SpectrumError::Invalid(format!("the area {}x{} at ({}, {}) is outside the {nx}x{ny} scan", self.w, self.h, self.x, self.y)))
        }
    }
}

/// The energy of each channel: `offset + channel * dispersion`.
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyAxis {
    pub offset: f64,
    pub dispersion: f64,
    pub unit: String,
    pub channels: usize,
    /// False when the file gave no usable calibration, so the axis counts channels.
    pub calibrated: bool,
}

impl EnergyAxis {
    /// Energy of a channel.
    pub fn energy(&self, channel: usize) -> f64 {
        self.offset + channel as f64 * self.dispersion
    }

    /// Energy one past the last channel, as the Velox reader counts its range.
    pub fn end(&self) -> f64 {
        self.energy(self.channels)
    }

    /// The channel nearest an energy.
    pub fn channel_at(&self, energy: f64) -> usize {
        let c = ((energy - self.offset) / self.dispersion).round();
        if c.is_nan() || c <= 0.0 { 0 } else { (c as usize).min(self.channels.saturating_sub(1)) }
    }

    /// The channels whose energies lie between two values, at least one channel.
    pub fn channels_between(&self, a: f64, b: f64) -> Range<usize> {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let first = ((lo - self.offset) / self.dispersion).ceil();
        let last = ((hi - self.offset) / self.dispersion).floor();
        let n = self.channels as f64;
        if !(first <= last) || last < 0.0 || first >= n {
            let c = self.channel_at((lo + hi) / 2.0);
            return c..c + 1;
        }
        first.max(0.0) as usize..(last.min(n - 1.0) as usize) + 1
    }

    /// The axis of a sub-range of channels.
    pub fn crop(&self, channels: &Range<usize>) -> EnergyAxis {
        EnergyAxis { offset: self.energy(channels.start), channels: channels.len(), ..self.clone() }
    }
}
