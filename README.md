# Fast STEM Browser

A fast image viewer and analysis workbench for scanning transmission electron microscopy (STEM),
written in Rust. Runs on Windows, macOS and Linux.

> Under active development.

## Features

- File browser with thumbnails, opening whole folders of microscope data
- Formats: Velox EMD, DM3/DM4, HyperSpy `.hspy`, TIFF, NumPy `.npy`, Merlin `.mib`, HDF5 4D-STEM
- Live, non-destructive filter stack: Patch-PCA, Noise2Void, FFT and Bragg masks, strain maps
  (GPA), background and contrast
- 4D-STEM: virtual detectors, centre of mass, DPC, PCA and NMF on the GPU, SSB ptychography
- Spectrum images (Velox EELS and EDS, DM EELS): spectra of points and areas, energy-window
  images, PCA and NMF
- Measurement tools, FFT with d-spacings, export to HyperSpy, TIFF, PNG and CSV, figures, and
  videos as MP4 or GIF

## Download

Windows, Mac (Apple silicon) and Linux (Ubuntu 22.04 or newer) builds are on the **Releases**
page. How to install each, and first steps: [the user manual](docs/viewer.md).

## Building from source

Requires [Rust](https://rustup.rs) (stable). On Windows, install Visual Studio Build Tools with
the C++ workload first.

```
cargo build --release
```

The program is `target/release/fast_stem_browser` (or in the `release` folder of `CARGO_TARGET_DIR`,
if that is set). Platform notes, release builds and installation:
[Windows](docs/windows_build.md), [macOS](docs/mac_build.md), [Linux](docs/linux_build.md).

Noise2Void training uses a separate program, [`crates/n2v_train`](crates/n2v_train/README.md),
built against libtorch. It is optional.

## Usage

```
fast_stem_browser [folder or file]
```

See the [user manual](docs/viewer.md).

What changed in each version: [CHANGELOG.md](CHANGELOG.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
