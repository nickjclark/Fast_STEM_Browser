//! Errors from saving, worded for the user.

use std::fmt;
use std::path::PathBuf;

#[derive(Debug)]
pub enum SaveError {
    /// The file already exists and the save was not told to replace it.
    Exists(PathBuf),
    /// Stopped by the user. Nothing was written to the destination.
    Cancelled,
    /// The request can't be carried out (wrong shape, unsupported type, bad name).
    Invalid(String),
    /// Reading the pixels failed.
    Source(String),
    Io(std::io::Error),
    Hdf5(String),
}

impl fmt::Display for SaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SaveError::Exists(p) => write!(f, "{} already exists", p.display()),
            SaveError::Cancelled => write!(f, "Save cancelled"),
            SaveError::Invalid(m) => write!(f, "{m}"),
            SaveError::Source(m) => write!(f, "Could not read the image data: {m}"),
            SaveError::Io(e) => write!(f, "Could not write the file: {e}"),
            SaveError::Hdf5(m) => write!(f, "Could not write the HDF5 file: {m}"),
        }
    }
}

impl std::error::Error for SaveError {}

impl From<std::io::Error> for SaveError {
    fn from(e: std::io::Error) -> Self {
        SaveError::Io(e)
    }
}

impl From<rust_hdf5::Hdf5Error> for SaveError {
    fn from(e: rust_hdf5::Hdf5Error) -> Self {
        SaveError::Hdf5(e.to_string())
    }
}
