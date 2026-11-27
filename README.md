# STEM Viewer

A fast viewer and workbench for scanning transmission electron microscope (STEM) images and
4D-STEM scans, for Windows, macOS and Linux. Point it at a folder: the images are on the left
as thumbnails, the one you pick is in the middle, and its FFT, display settings and live filters
are on the right.

- Reads Velox EMD, DM3 and DM4, HyperSpy `.hspy`, TIFF, and 4D-STEM scans (Merlin `.mib`,
  HyperSpy or pyxem `.hdf5`/`.h5`), including EELS spectrum images in Velox files.
- Live filters stacked on the image, with the original never changed: Patch-PCA denoising,
  Noise2Void (trained on the image itself), FFT masks and Bragg filtering, background and contrast.
- 4D-STEM: virtual detectors, PCA and NMF on the graphics card, centre-of-mass and SSB.
- Measuring, line profiles, saving and exporting (HyperSpy, TIFF, PNG, CSV).

It is under active development. What works, what is planned and what is undecided are in
[TODO.md](TODO.md).

## Documentation

- [docs/viewer.md](docs/viewer.md): the user manual.
- Building: [Windows](docs/windows_build.md), [macOS](docs/mac_build.md),
  [Linux](docs/linux_build.md).
- [CONTRIBUTING.md](CONTRIBUTING.md): how to work on the code, run the tests and send changes.
- [docs/code_map.md](docs/code_map.md): where each part of the program is in the code.
- [docs/README.md](docs/README.md): the other documents (designs, timings, plans).

## Building, briefly

Install Rust from https://rustup.rs (on Windows, Visual Studio Build Tools with C++ first). Then,
from this folder:

```
cargo build --release
cargo test --workspace
```

The viewer is `target/release/stem_browser` (`.exe` on Windows). Builds to give to other people
are made with the scripts in `scripts/`, which also remove your folder paths from the program.

Noise2Void's trainer is a separate program, `crates/n2v_train`, built against PyTorch's C++
library (libtorch). The viewer works without it; see
[crates/n2v_train/README.md](crates/n2v_train/README.md).

## Licence

GPL-3.0 or later: see [LICENSE](LICENSE). The colour maps come from CMasher and matplotlib, under their
own licences: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), which goes with every copy of
the program that is passed on.
