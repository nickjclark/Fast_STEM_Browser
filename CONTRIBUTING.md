# Contributing

## Setup

Install [Rust](https://rustup.rs) and clone the repository. If the clone is inside a synced
folder (Dropbox, OneDrive, iCloud), set `CARGO_TARGET_DIR` to a directory outside it.

MP4 export needs x264, a C library, and is in builds with `--features mp4` only (`-p fsb_app
--features mp4`; for tests, `--features fsb_app/mp4,fsb_engine/mp4,fsb_save/mp4`). Without it
everything else builds and runs. How to get x264 for each system is in
[docs/windows_build.md](docs/windows_build.md), [mac_build.md](docs/mac_build.md) and
[linux_build.md](docs/linux_build.md); `crates/save/build.rs` finds it and says what to do when
it can't. The scripts in `scripts/` and the release builds always include it.

## Project layout

| Path | Contents |
|---|---|
| `app/` | GUI (egui) |
| `crates/engine/` | File readers, thumbnails, filters, 4D-STEM, spectrum images |
| `crates/pca/` | Patch-PCA and spectrum-image PCA |
| `crates/save/` | Saving and export |
| `crates/colormaps/` | Colour maps |
| `crates/gpu/` | GPU compute (wgpu) |
| `crates/n2v_train/` | Noise2Void trainer (separate program, requires libtorch) |
| `crates/devtools/` | Timing runs and checks on real files (built only on request) |
| `verify/` | Checks against the Python app, HyperSpy and other Python libraries |

See [docs/code_map.md](docs/code_map.md) for details.

## Adding a filter

Implement the `Filter` trait (`crates/engine/src/filters/basic.rs` has short examples; Patch-PCA,
the FFT peak mask and Strain (GPA) are in `pca_layer.rs`, `bragg.rs` and `gpa.rs`) and add one line
to `Registry::builtin` in `crates/engine/src/filters/mod.rs`. Its controls, previews, caching and
cancelling then work without further code. Slow filters (Patch-PCA, Noise2Void) use the same trait
with `slow()` and `iterate()`; `crates/engine/tests/layers.rs` checks this with a fake slow filter
that is in no menu. A filter that changes the image's size implements `output_info` and
`apply_plane` (`filters/geometry.rs`).

How the window treats it is said by the filter too, through trait methods with defaults: the view
its layer opens on (`opens_on`; After unless it says otherwise), how its result is coloured
(`shading`), lattices it offers the other layers (`lattices`) and settings it takes from them
(`links`), what happens to it when carried to another image (`carry`), outputs saved one file
each (`outputs`), and a setting a new fit renumbers (`renumbers`). Window code of its own beyond
its settings (Bragg's apertures, Strain's spots and reference area, the view Noise2Void is added
from) goes in a file of its own in `app/src/graph/`, with one entry in `graph/filter_ui.rs`. Shared
window code never checks a filter's id.

A filter's id, its settings' names and its inputs' and outputs' keys are permanent: filters files
that people have saved hold them. To rename one, keep the old name in the old-names table
(`OLD_NAMES` in `filters/mod.rs` for a filter's id, `Filter::old_keys` for a setting's name,
`BoxDef::old_keys` for an input's or output's key) so that an old file still finds it. Every
version of the file of every box is kept in `crates/engine/tests/saved_filters/` and must load to the
graph it was made as; a test says so if a name was changed without its old one kept. A new box
must be added to `every_box` (`graph/filters_file.rs`) and the next file made with the ignored test
`write_the_file_of_every_box`; a file that is already there is never replaced.

## Adding a file format

Implement the `Format` trait in `crates/engine/src/formats.rs` and add the format to `FORMATS`
there. Its entry gives its extensions and how to open one channel as an image; the rest is
optional: a metadata reader (key facts and everything recorded, from one opening of the file, in
`metadata.rs`), whether it holds 4D-STEM data (`fourd` and `open_4d`) or spectrum images, and what
a save from it carries (`source_info`). The folder listing, the Open dialog, opening, thumbnails,
Info, the metadata filter and saving then find it by its extensions. Put the reader itself in
`crates/engine/src/reader/`. `formats::tests` checks that every format is found by each of its
extensions; add a test that writes a small file of the new kind (`crates/engine/tests/tiff.rs`
and `hspy.rs` are examples).

## Tests

```
cargo test -p fsb_engine
```

Run the tests of the crate you changed (`fsb_app`, `fsb_engine`, `fsb_save`, `fsb_pca`, `fsb_gpu`,
`fsb_colormaps`). Run them all once, with `cargo test`, before a change goes into `main`: that
builds and tests everything but `crates/devtools` (`cargo test --workspace` builds the timing
and check programs there too). The rest is run only by a change that touches it: the MP4 tests
(they need the `mp4` feature: Setup, above), the trainer's tests and the checks in `verify/`.

Tests generate their own data. Four tests are marked `#[ignore]`: two that run the real
Noise2Void trainer (`crates/engine/tests/n2v.rs`, with `STEM_N2V_TRAINER` naming the program),
the add-on's download (`crates/engine/tests/n2v_addon.rs`, about 200 MB) and a timing of video
export (`crates/engine/tests/video_export.rs`). Run them with
`cargo test -p fsb_engine -- --ignored`.

The trainer is outside the workspace and has its own tests: see
[crates/n2v_train/README.md](crates/n2v_train/README.md). The checks against the Python
app, HyperSpy and other Python libraries are in `verify/`, one line each in
[verify/README.md](verify/README.md). They are run only when the maths they cover changes, and
read sample files kept outside the project.

## The dev build

The program people download answers only these options (a folder or file,
`--threads`, `--integrated`, `--software`, `--verbose`, `--help`, `--version`). The dev build
adds a screenshot option and the options that set up the window for it:

```
cargo build --release -p fsb_app --features dev
```

The dev code is in `app/src/dev/`; `app/src/dev/off.rs` stands in for it without the feature.
Without the feature, one of these options stops the program with a message saying it needs the
dev build. A screenshot run ignores saved settings. On Windows the release build is a windowed
program, which PowerShell doesn't wait for: scripts need `Start-Process -Wait`.

| Option | What it does |
|---|---|
| `--open DIR` | Folder to open at start |
| `--recursive` | Include subfolders (same as the "Subfolders" tick box) |
| `--list` | List view instead of the thumbnail grid |
| `--graph` | Start in the Graph layout (browser folded, right column half the window, Filters on Graph) |
| `--actual-pixels` | Start with one image pixel to one screen pixel instead of fitted |
| `--column N` | The right column's width when the window opens, in points |
| `--light` | Light theme |
| `--cmap ember` | The image's colour map, by name. Add `_r` to reverse it (`ember_r`). The default is torch |
| `--select N` | Start on the N-th image |
| `--select-name FILE` | Start on the file with this name |
| `--columns 3` | Thumbnail columns in the grid, 1 to 4 |
| `--size 1600x1000` | Window size |
| `--cache DIR`, `--clear-cache` | Save thumbnails in this folder, and first delete the viewer's own thumbnails from it (other files are left alone). Without it they stay in memory unless saving is turned on in Settings |
| `--offscreen` | Open the window off-screen without taking the focus, for scripted runs |
| `--screenshot out.png` | Wait until the thumbnails on screen and the image are final, save the window as a PNG, quit. Final means nothing still being read or made: every frame of a selected series read and on the graphics card, the filters (on every frame of a series), the FFT and the profiles under it, the spectrum view, the 4D view; then 15 frames and 0.3 s more. After 60 s it is taken anyway, with a line saying what it was waiting for |
| `--layers a,b,c` | Start with these filters on the first image (`gaussian`, `median`, `local_wiener`, `nlm`, `patch_pca`, `noise2void`, `fft`, `fourier_noise`, `bragg`, `gpa`, `flatten`, `scanlines`, `mains`, `despike`, `clahe`, `sobel`, `entropy`, `channel_mix`, `mask`, `blend`, `crop`, `bin`, `rotate`) |
| `--before` | Start on the Before side |
| `--view NAME` | Start in this view of the comparison bar once a filter is selected, by its name (`before`, `residual`, `split_image`, `peaks`, `components`, `component_maps`...) |
| `--graph-window` | Start with the canvas in a window of its own (Windows only; with `--screenshot` it is drawn inside the main window) |

## Checks and timings outside the viewer

The checks of the engine on real files, and its timings, are tools of one program,
`fsb_devtools`, whose first argument names the tool; each tool is a file in
`crates/devtools/src/tools/` that says how to run it at the top. It is left out of `cargo build`
and `cargo test`; build and run it with
`cargo run --release -p fsb_devtools -- <tool> <arguments>`. On Windows the viewer and this
program get their memory from mimalloc; a timing tool measures what the viewer does only if it
also calls `fsb_engine::tune_memory()` first, as `layers_bench` does.
Switches for comparing paths on one computer:

| Variable | Effect |
|---|---|
| `RAYON_NUM_THREADS=N` | Use N threads |
| `STEM_NO_GPU=1` | 4D PCA and NMF on the processor, not the graphics card |
| `STEM_4D_BIN=N` | Hold a 4D file binned at least N x N, with the full-size copy packed beside it (to test that on a small file) |
| `STEM_FFT_THREADS=N` | FFTs on at most N threads (8 by default; `fft_speed`) |
| `N2V_FLOAT32=1` | Noise2Void in float32, not bfloat16 |
| `FOURD_HANDLES=1` | 4D files read through file handles, as from a share (`fourd_check`) |

## Style

- Formatting is manual; `rustfmt.toml` disables `cargo fmt`. Match the surrounding code.
- Keep UI text short.
- Update the docs with user-facing changes.
- Never commit microscope data.

## Pull requests

Branch from `main` and open a pull request. One change per pull request.

Anything given to other people is built with the scripts in `scripts/` (see the build notes),
which remove the builder's folder paths from the programs.

Releases: [docs/releasing.md](docs/releasing.md).

## How it stays fast

**Nothing slow holds up the window.**
- Listing folders, reading files and making thumbnails happen in the background, at lower
  priority, so the window always comes first.
- Images read ahead are handed to the graphics card a little at a time, so drawing never
  stalls. An image you are waiting for goes over at once; a long series gets its first frame at
  once and the rest soon after. Until a frame arrives, the nearest one is shown with a note, and
  playback waits for it.

**Thumbnails.**
- Order of work:
  1. files on screen;
  2. files just off screen, in the direction of scrolling, looking further ahead the faster
     the list moves;
  3. a rough picture of everything within 1,500 files.
- A rough picture comes first, then full quality. A file read whole when it opens (compressed,
  or a TIFF decoded into memory) gets its full picture at once. Full quality averages every
  pixel up to 64 MB of pixel data, and every few rows of a larger image (every 8th of a
  16384 px 16-bit image).
- Full-quality thumbnails are kept until the viewer closes, or saved to disk if Settings says so.
- Files that scroll away are dropped from the queue, so no stale work piles up.
- **4D-STEM files** show a 4D sign until their thumbnail is made: MIB files at once, HDF5 files
  once their header has been read. Their thumbnail is the summed image from about 4000 patterns,
  made in under a second.

**Flinging the list.** Every file that has had any thumbnail also has a small copy. While the
list moves fast, tiles are drawn from those, and full-quality ones follow within a few frames of
stopping. The small copies for a folder of a few hundred files are ready within a second or so of
opening it.

**Read-ahead.** While one image is shown, the next two and the previous one are read and
sent to the graphics card in the background, so the next key press shows its image at once.

**Contrast, gamma and colour map are applied on the graphics card**, so dragging them never runs
a filter again.
- When zoomed out, each screen pixel averages the image pixels under it, so lattices don't show
  false patterns.
- Percentile limits come from a sample of the image made when it is read, so moving a slider is
  instant.

**Very large images** (over 8,192 px across) are split into tiles on the graphics card. Images
6,000 px or more across also keep a smaller copy for viewing zoomed out, so fine lattices don't
show stripes at fit-to-window.

**Series** (multi-frame files):
- the tile shows a frame count ("100 fr");
- the image shown has all its frames read, de-interleaving Velox's per-pixel frame order;
- every frame goes to the graphics card together, so playing only changes which frame is drawn.
  A frame past what the card can hold together (2,048 on the cards tried) is drawn on its own;
- Play/Pause, a frame slider and a speed menu (5–60 fps, or one frame per screen refresh)
  sit above the image;
- read-ahead reads only the first frame of neighbouring series;
- a series is held up to 2 GB (as 32-bit floats); longer ones show their first frames.

Also:
- **Until the image arrives**, its thumbnail is shown enlarged.
- **Dropbox online-only files** get a cloud mark and are never opened, because opening one
  would download it.
- **Folder watching.** The open folder is listed again every second.
  - A new file appears once its size and time stop changing between two listings. On a network
    drive it must also stay the same for 12 s, as such drives report sizes a few seconds late.
  - A subfolder that can't be read just then (a share gone, an online-only folder while Dropbox
    isn't running) keeps the files it had; the rest of the folder keeps updating.
  - Hidden and system files and folders are not listed (names starting with a dot, `__MACOSX`,
    the recycle bin).
  - The selection stays where it is when new files arrive.
  - If the selected file changes on disk, it is read again. Its filters are not carried over.
- **Files holding several images** get one tile with a badge ("11 ch"). The channel menu
  above the image uses Velox's display names (DF-A, HAADF, ...). DPC images are named by how
  they were made, as in HyperSpy: iDPC, Filtered iDPC, dDPC, Filtered dDPC, A-C and B-D.
  A name used by several images gets its detector added, as in "C (Zebra)", and anything still
  repeated is numbered, as in "DF-S 2".
