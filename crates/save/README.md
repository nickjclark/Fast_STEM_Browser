# fsb_save: saving and exporting

A Rust library with no GUI. It saves images, series, channels and spectrum images, and exports
them for other programs.

## What it does

- **HyperSpy (`.hspy`, an HDF5 file):** 2D images, series, several channels in one file and
  spectrum images. All integer types from 8 to 64 bits, float32, float64 and complex. Keeps scale,
  offset, units, axis names, the source file's original metadata and the layer stack.
- **TIFF**: float32 or 16-bit, with calibration ImageJ and Fiji read.
- **PNG**: colour map, contrast and an optional burned-in scale bar.
- **Clipboard**: an RGBA image, plus the Windows bitmap form. It does not touch the clipboard itself.
- **CSV**: line profiles at full precision.
- **Every save**: writes a temporary file then renames it, refuses to overwrite unless told to,
  reports progress and can be cancelled.

## Opening saved files in HyperSpy

Files are saved as `.hspy`, HyperSpy's standard extension, and open with plain `hs.load("file.hspy")`.

## API in brief

```rust
use fsb_save::*;

let image = Signal::image("HAADF", h, w, &pixels).calibrated(0.0134, "nm");
let report = save_hdf5(path, &[image], &Hdf5Options::default(), &Job::new())?;
let layers = read_recipes(path)?;
```

| Item | Purpose |
|---|---|
| `Signal::image`, `series`, `spectrum_image`, `new` | Describe the data, axes and metadata |
| `Source::Memory`, `Source::Blocks` | Pixels in memory, or read piece by piece through `BlockSource` |
| `Meta` | Metadata tree; `Meta::from_json` takes a source file's metadata |
| `Recipe` | The layer stack: filter id, on or off, settings |
| `save_hdf5`, `read_recipes` | Save a file; read its layer stacks back |
| `tiff::export_tiff` | `TiffDepth::Float32` or `U16` (`Auto`, `Range`, `Exact`) |
| `render::export_png`, `render::clipboard_image` | Display images |
| `csv::export_profile` | Line profile |
| `Job` | `with_progress(callback)`, `cancel()` |
| `IfExists` | `Refuse` (default), `Replace`, `KeepBoth` |
| `HDF5_FORMAT_NAME` | The name to show users |

The layer stack is stored as JSON in `/viewer/recipes_json`. HyperSpy doesn't read that group.

## Results

Windows PC, 4 threads, HyperSpy 2.4.0, tifffile 2026.9.9, ImageJ 1.54p (its reader, no windows).

| Check | Passed |
|---|---|
| Synthetic files in HyperSpy: every type and shape, odd metadata, lazy loading | 1108 of 1108 |
| Real DM4 and EMD files, including EELS cubes, against the source | 1628 of 1628 |
| TIFF, PNG, clipboard and CSV | 108 of 108 |
| TIFF calibration in ImageJ's reader | 80 of 80 |
| 4.29 GB series, every frame | 11 of 11 |
| Safety: refuse, replace, cancel, read failure, locked file, race, killed process | 24 of 24 |

The HyperSpy checks load with `file_format="HyperSpy"`. Pixels, data type, axes and units match
exactly. All source metadata values HyperSpy sees are present and equal, apart from
`DetectorMetadata`, which HyperSpy derives while loading, and the pixel array's own description.
HyperSpy reads DM byte arrays as signed and this library as unsigned; the bytes are the same.

### Compression

Time to save and file size as a percentage of the raw data, best of 3.

| Data | None | gzip 1 | **gzip 2** | gzip 4 | gzip 6 | gzip 9 |
|---|---|---|---|---|---|---|
| 4k uint32 (DM4) | 46 ms, 100% | 103 ms, 58.5% | **146 ms, 52.5%** | 166 ms, 51.9% | 212 ms, 51.7% | 1413 ms, 51.5% |
| 2k uint16 (EMD) | 24 ms, 101% | 45 ms, 100.7% | **56 ms, 82.4%** | 57 ms, 82.4% | 58 ms, 82.4% | 68 ms, 84.3% |
| 2k float32 (EMD) | 27 ms, 101% | 52 ms, 68.2% | **66 ms, 61.3%** | 72 ms, 60.4% | 82 ms, 60.2% | 126 ms, 60.0% |
| 1k uint16 (EMD) | 16 ms, 104% | 29 ms, 100.2% | **38 ms, 83.5%** | 42 ms, 83.5% | 41 ms, 83.5% | 54 ms, 84.5% |
| EELS 128 x 128 x 2048 uint16 | 48 ms, 100% | 114 ms, 53.6% | **170 ms, 40.1%** | 192 ms, 40.0% | 226 ms, 39.9% | 537 ms, 40.5% |

**Default: shuffle + gzip level 2.** Level 1 barely shrinks 16-bit images. Higher levels take
longer and save about 1% or less.

### Save times

| Data | No compression | Default |
|---|---|---|
| 1k image | 13 ms | 34 ms, 1.8 MB |
| 4k image (67 MB) | 39 ms | 140 ms, 35.2 MB |
| Series, 64 x 4096 x 4096 float32 (4.29 GB) | 2.0 s | 13.1 s, 2.36 GB |
| Same series as float32 TIFF | 2.7 s | |

Images are the best of 5 runs and the series a single run, on a PC doing other work.

## Gaps

- No real multi-frame file was among the inputs. The series tests use synthetic data and one real
  4k image shifted frame by frame.
- The viewer uses this library through `crates/engine/src/export/mod.rs`, which reads the original
  pixels and metadata from the source file.
- A process killed mid-save leaves no file at the destination, but does leave a hidden
  `.~save-*.partial` file. Nothing cleans these up yet.
- Running out of disk space was not tested. Only Windows was tested.
- HyperSpy doesn't read the layer stack, so re-saving a file from HyperSpy is expected to lose it.
- Files need HDF5 1.10 or newer to read.
- TIFF series over about 4 GB use ImageJ's layout: ImageJ and tifffile see all frames, simpler
  readers only the first.
- Float32 TIFF rounds integers above 16.7 million. Complex images can't be exported to TIFF.
- PNG pixels and the scale bar's length are checked by numbers. How the bar and its label look
  has to be judged by eye.

## Running the checks

Build with `CARGO_TARGET_DIR` set outside any synced folder, and run these from the project
folder. `--offline` uses crates already on the PC. The program is `fsb_devtools roundtrip`
(`crates/devtools/src/tools/roundtrip.rs`), in the `release` folder of `CARGO_TARGET_DIR`; the
checks are in `verify/save/`, listed with the others in [verify/README.md](../../verify/README.md).
`real` reads sample DM4 and EMD files from folders beside this project (paths in `roundtrip.rs`
and `verify/save/check.py`) and skips files kept online only.

```
cargo build --offline -j 4 --release -p fsb_devtools
fsb_devtools roundtrip <out_dir> synth | real | safety | export | compress | speed | all
python -B verify/save/check.py <out_dir> synth | real | export | speed
```

`speed` writes about 11 GB and `compress` repeats many saves, so they are slow to run.
`verify/save/imagej_check.groovy` runs with Fiji's `ij`, `groovy` and `groovy-json` jars and
`-Djava.awt.headless=true`.
