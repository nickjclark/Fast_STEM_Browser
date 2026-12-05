# Where things are in the code

Every file starts with a few lines saying what it holds. A file split by job has its parts in a
folder of the same name beside it (`canvas.rs` and `canvas/`).

## Adding something

| To add... | Where |
|---|---|
| A filter | One `Filter` in `crates/engine/src/filters/basic/` (or a file of its own in `filters/`), listed in `Registry::builtin` in `filters/mod.rs`. Its maths goes in `filters/dsp/` |
| A box that is not a filter | `crates/engine/src/graph/boxes.rs` (4D: `fourd/boxes/`, spectra: `spectrum/boxes/`), listed in `Boxes::builtin` in `graph/def.rs` |
| A file format | One entry in `FORMATS` in `crates/engine/src/formats.rs`; see CONTRIBUTING.md |
| A menu command or shortcut | `Command` in `app/src/commands.rs`; the compiler asks for the rest |
| A panel, or moving one | One line in `app/src/layout.rs` |
| A tool used with the mouse | Its own file in `app/src/tools/`, one line in each list in `tools/glue.rs` |
| A filter's own window code (apertures, spots) | `app/src/filter_tools/` |

## The window (`app/src/`)

Each panel meets the rest of the window in one `glue.rs` (what it reads, what it asks for) and
`around.rs` (what it is given).

| Folder or file | What it is |
|---|---|
| `main.rs` | The window: start-up, the order of work in each frame, what is taken from the background |
| `menu_bar.rs`, `keys.rs`, `commands.rs` | The menu bar; the keyboard; every command in one list |
| `layout.rs`, `column.rs`, `style.rs` | Where each panel goes; the right-hand column; colours, spacing, fonts |
| `prefs.rs`, `history.rs`, `filters_file.rs` | Settings kept on disk; Undo and Redo; Save and Load filters |
| `axis.rs`, `plot.rs`, `components.rs`, `colours.rs` | Shared drawing: axes, curves, the scree plot and components' strip, colours for marks |
| `routing.rs`, `identity.rs`, `jobs.rs`, `about.rs`, `args.rs` | Arrow keys and clicks; the program's name; file dialogs; Help › About; command-line options |
| `browse/` | The file browser, its folder bar, grid and list, the metadata filter, the Info section |
| `picture/` | The image area: the main view (drawn on the graphics card, `view.rs`), the FFT pane, the polar view, compare, Display settings |
| `graph/` | The Filters panel: the list of layers and the canvas of boxes, what is asked of the engine and what comes back (`asking.rs`, `step.rs`), a file's recipe (`recipes.rs`) |
| `filter_tools/` | Bragg, Strain (GPA), Crop and the FFT spots in the window |
| `tools/` | The tools bar and the tools used on the image: measuring, FFT marks, the FFT region; what they draw (`overlays/`) |
| `fourd/`, `spectrum/` | The 4D-STEM and spectrum-image views |
| `n2v/` | Noise2Void: the panel, training, Each on its own, the add-on |
| `out/` | Save, Export, Copy, figures, videos, Batch, CSV |
| `canvas_window.rs` | The canvas in a window of its own |
| `dev/` | The dev build's screenshot option (`off.rs` stands in for it in normal builds) |

## The engine (`crates/engine/src/`)

No window code. The window uses it through `graph::Engine` (the filters) and the readers.

| Folder or file | What it is |
|---|---|
| `reader/`, `formats.rs`, `metadata.rs` | Reading EMD, DM3/DM4, HyperSpy, TIFF, NumPy files; the list of formats; the key facts read without the pixels |
| `listing.rs`, `thumb.rs`, `sched.rs`, `loader.rs` | Folder listing and watching; thumbnails and their order; full images read ahead |
| `graph/` | Boxes and wires (`graph.rs`, `def.rs`, `data.rs`), recipes as JSON, filters files; `eval/` works out what is asked, in the background, and keeps results |
| `filters/` | Every filter (`basic/`, `bragg.rs`, `gpa.rs`, `pca_layer.rs`, `mains.rs`, `scanline.rs`, `spectral.rs`, `restore.rs`, `geometry.rs`); kernels in `dsp/`; the FFT pane's maths in `fft_view/`; a video worked out frame by frame (`video.rs`) |
| `fourd/` | 4D-STEM: reading and holding scans (`cube.rs`, `hold.rs`, `held.rs`, `full.rs`, `packed.rs`), masks, detectors, centre of mass, PCA and NMF (`reduce/`), parallax, SSB; the boxes in `boxes/` |
| `spectrum/` | Spectrum images: Velox EELS and EDS, DM, reading within a memory limit, PCA, NMF, edges and X-ray lines; the boxes in `boxes/` |
| `lattice/`, `measure.rs`, `columns.rs` | Fitting lattices to FFT spots; measurements; atom columns for Patch-PCA |
| `n2v/` | Noise2Void: the filter, talking to the trainer, the add-on, queues of images |
| `export/` | Saving what is open: images, series as videos, frames, what the source file says |
| `fft.rs`, `contrast.rs`, `task.rs`, `lanes.rs` | Fourier transforms; contrast; background work the window polls; threads and lanes |

## Other crates

| Crate | What it is |
|---|---|
| `crates/pca/` | Patch-PCA and spectrum-image PCA, matching the Python app's numbers |
| `crates/save/` | Writing files: TIFF, HDF5, PNG pictures with scale bars, GIF and MP4, CSV |
| `crates/colormaps/` | Every colour map |
| `crates/gpu/` | Large matrix products on the graphics card |
| `crates/n2v_train/` | The Noise2Void trainer, a separate program (needs libtorch) |
| `crates/devtools/` | Timings and checks on real files, one tool per file in `src/tools/` |

## Tests

Tests sit beside their code: at the end of a file, or in `x_tests.rs` next to `x.rs` when long. The engine's
larger tests are four programs in `crates/engine/tests/`: `reading`, `saving`, `numbers` and
`tiff_limits`; `tests/common/list_engine.rs` runs a list of filters on one image for them.
Test one crate with `cargo test -p <crate>`, one engine program with
`cargo test -p fsb_engine --test numbers`.

## Scripts and checks

`scripts/`: the builds to share (`build_share.ps1`, `build_mac.sh`, `build_linux.sh`), the
Linux package (`make_deb.sh`), the icon, the colour-map tables, the EELS edge table, the licence
notices and synthetic test files. `verify/`: checks against the Python app, HyperSpy and other
Python libraries, with a README.
