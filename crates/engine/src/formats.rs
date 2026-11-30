//! Every kind of file the program reads, one entry each in [`FORMATS`]. An entry says which
//! extensions are its own and how to open an image, read the metadata, open it as 4D-STEM data
//! and find what a save carries. The folder listing, the Open dialog, `reader::open`, the metadata
//! reader, thumbnails, saving, and the 4D and spectrum-image readers all go through this list,
//! so a new format is one more entry here (CONTRIBUTING.md, "Adding a file format").

use std::path::Path;

use crate::export::{self, SourceInfo};
use crate::fourd::{self, Cube};
use crate::metadata::{self, Found, Want};

/// A format's metadata reader: what it is asked for, from one opening of the file.
pub type MetadataReader = fn(&Path, Want) -> Found;
use crate::reader::{self, Image};

/// Whether files of a kind hold 4D-STEM data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FourD {
    No,
    /// Always: a failure to open it as 4D is that file's error.
    Yes,
    /// When its contents say so; otherwise it is read as images.
    Maybe,
}

/// One kind of file.
pub trait Format: Sync {
    /// Its name, for the reader.
    fn name(&self) -> &'static str;
    /// Its extensions, lower case, without the dot. No two formats share one.
    fn extensions(&self) -> &'static [&'static str];
    /// One channel as an image (channel 0 = the first image in the file).
    fn open(&self, path: &Path, channel: usize) -> Result<Image, String>;
    /// Its metadata reader, for `crate::metadata`. `None`: it has no metadata of that kind, and
    /// `metadata` calls it not an image file without opening it.
    fn metadata(&self) -> Option<MetadataReader> {
        None
    }
    /// Whether a file with this extension (lower case) is surely of this kind. If not, a file
    /// whose metadata can't be read is taken to be some other kind of file (an `.h5` that isn't
    /// HyperSpy's), not a damaged one.
    fn sure_of(&self, _ext: &str) -> bool {
        true
    }
    fn fourd(&self) -> FourD {
        FourD::No
    }
    /// The file as 4D-STEM data, for formats that can hold it.
    fn open_4d(&self, _path: &Path) -> Option<Result<Cube, String>> {
        None
    }
    /// Whether it can hold spectrum images (read by `crate::spectrum`).
    fn spectra(&self) -> bool {
        false
    }
    /// The calibration, metadata and title a save from this channel carries. `None`: no reader of
    /// its own, and the EMD one is tried.
    fn source_info(&self, _path: &Path, _channel: usize) -> Option<Result<SourceInfo, String>> {
        None
    }
}

/// Velox EMD.
pub struct Emd;
/// Gatan DigitalMicrograph.
pub struct Dm;
/// HyperSpy files, and HDF5 files of 4D-STEM data (HyperSpy's and pyxem's).
pub struct Hdf5;
/// Quantum Detectors Merlin 4D-STEM data.
pub struct Mib;
pub struct Tiff;
/// NumPy arrays: images, videos and 4D-STEM scans (`reader/npy.rs`).
pub struct Npy;

/// Every format, in the order the Open dialog lists their extensions.
pub static FORMATS: &[&dyn Format] = &[&Emd, &Dm, &Hdf5, &Mib, &Tiff, &Npy];

/// The format of a file, by its extension.
pub fn of(path: &Path) -> Option<&'static dyn Format> {
    let ext = path.extension()?.to_str()?;
    FORMATS.iter().copied().find(|f| f.extensions().iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

/// Every extension the program reads, for the Open dialog.
pub fn extensions() -> Vec<&'static str> {
    FORMATS.iter().flat_map(|f| f.extensions().iter().copied()).collect()
}

impl Format for Emd {
    fn name(&self) -> &'static str {
        "Velox EMD"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["emd"]
    }
    fn open(&self, path: &Path, channel: usize) -> Result<Image, String> {
        reader::open_emd(path, channel)
    }
    fn metadata(&self) -> Option<MetadataReader> {
        Some(metadata::emd)
    }
    fn spectra(&self) -> bool {
        true
    }
    fn source_info(&self, path: &Path, channel: usize) -> Option<Result<SourceInfo, String>> {
        Some(export::emd_info(path, channel))
    }
}

impl Format for Dm {
    fn name(&self) -> &'static str {
        "DigitalMicrograph"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["dm3", "dm4"]
    }
    fn open(&self, path: &Path, channel: usize) -> Result<Image, String> {
        reader::open_dm(path, channel)
    }
    fn metadata(&self) -> Option<MetadataReader> {
        Some(metadata::dm)
    }
    fn spectra(&self) -> bool {
        true
    }
    fn source_info(&self, path: &Path, channel: usize) -> Option<Result<SourceInfo, String>> {
        Some(export::dm_info(path, channel))
    }
}

impl Format for Hdf5 {
    fn name(&self) -> &'static str {
        "HyperSpy or HDF5"
    }
    /// `.hspy`, or `.hdf5` and `.h5`, which HyperSpy and pyxem also write (and which can be other
    /// HDF5 files, such as a 4D-STEM scan's raw data).
    fn extensions(&self) -> &'static [&'static str] {
        &["hspy", "hdf5", "h5"]
    }
    /// 4D-STEM data, or images.
    fn open(&self, path: &Path, channel: usize) -> Result<Image, String> {
        match fourd::open_hdf5(path) {
            Ok(cube) => reader::image_of_4d(path, cube),
            Err(_) => reader::hspy::open(path, channel),
        }
    }
    fn metadata(&self) -> Option<MetadataReader> {
        Some(metadata::hspy)
    }
    fn sure_of(&self, ext: &str) -> bool {
        ext == "hspy"
    }
    fn fourd(&self) -> FourD {
        FourD::Maybe
    }
    fn open_4d(&self, path: &Path) -> Option<Result<Cube, String>> {
        Some(fourd::open_hdf5(path))
    }
    /// A HyperSpy file named .hdf5 or .h5 was once taken for an EMD, and saving from it failed.
    fn source_info(&self, path: &Path, channel: usize) -> Option<Result<SourceInfo, String>> {
        Some(export::hspy_info(path, channel).or_else(|e| export::emd_info(path, channel).map_err(|_| e)))
    }
}

impl Format for Mib {
    fn name(&self) -> &'static str {
        "Merlin MIB"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["mib"]
    }
    fn open(&self, path: &Path, _channel: usize) -> Result<Image, String> {
        reader::image_of_4d(path, fourd::open_mib(path)?)
    }
    fn fourd(&self) -> FourD {
        FourD::Yes
    }
    fn open_4d(&self, path: &Path) -> Option<Result<Cube, String>> {
        Some(fourd::open_mib(path))
    }
}

impl Format for Tiff {
    fn name(&self) -> &'static str {
        "TIFF"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["tif", "tiff"]
    }
    fn open(&self, path: &Path, channel: usize) -> Result<Image, String> {
        reader::tif::open(path, channel)
    }
    fn metadata(&self) -> Option<MetadataReader> {
        Some(metadata::tiff)
    }
    fn source_info(&self, path: &Path, channel: usize) -> Option<Result<SourceInfo, String>> {
        Some(export::tiff_info(path, channel))
    }
}

impl Format for Npy {
    fn name(&self) -> &'static str {
        "NumPy"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["npy"]
    }
    /// One reading of the array: a 3-D array's likely readings are its channels.
    fn open(&self, path: &Path, channel: usize) -> Result<Image, String> {
        reader::npy::open(path, channel)
    }
    fn fourd(&self) -> FourD {
        FourD::Maybe
    }
    fn open_4d(&self, path: &Path) -> Option<Result<Cube, String>> {
        Some(reader::npy::open_4d(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_format_is_found_by_each_of_its_extensions() {
        for f in FORMATS {
            assert!(!f.extensions().is_empty(), "{}", f.name());
            for e in f.extensions() {
                assert_eq!(e.to_ascii_lowercase(), *e, "{}", f.name());
                for name in [format!("a.{e}"), format!("dir/b.{}", e.to_ascii_uppercase())] {
                    let found = of(Path::new(&name)).unwrap_or_else(|| panic!("{name} is not found"));
                    assert_eq!(found.name(), f.name(), "{name}");
                    assert!(reader::is_image_file(Path::new(&name)), "{name}");
                }
            }
        }
        // No two formats share an extension, and the dialog offers every one.
        let all = extensions();
        let mut unique = all.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), all.len());
        assert_eq!(all, ["emd", "dm3", "dm4", "hspy", "hdf5", "h5", "mib", "tif", "tiff", "npy"]);
        for name in ["a.txt", "a", "a.emd.bak", ".emd"] {
            assert!(of(Path::new(name)).is_none(), "{name}");
        }
    }
}
