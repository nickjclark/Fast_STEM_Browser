# Spectrum-image engine

The calculation side of spectrum images, in `crates/engine/src/spectrum/`, and the plan for
showing them and several channels on screen. The viewer so far only lists a file's spectrum
images in Info and marks them on its tile (`docs/viewer.md`, Channels and spectrum images); there
is no on-screen tool yet. Decisions for Nick are in `TODO.md`.

## What it offers

**Opening a file** (`spectrum::open`). Reads what a Velox `.emd` holds without reading the cubes,
in about 10 ms:

- every EELS cube, lowest energy first, marked low-loss if its range includes 0 eV, otherwise
  core-loss (dual and triple EELS both work)
- scan size, energy axis (offset, dispersion, unit) and pixel size, and where the pixel size
  came from
- beam energy, collection angle, exposure, dwell time, detector and the stored conversion to
  counts
- every image in the file, marked if it was recorded alongside the spectra
- any EDS data, which is named but not read

**Reading data, within a memory limit, with progress and cancel:**

| Call | What it returns |
|---|---|
| `signal.spectrum(x, y)` | The spectrum at one pixel |
| `signal.sum_spectrum(rect, ..)` | The summed spectrum of a rectangle or the whole image |
| `signal.window_image(rect, channels, ..)` | An energy-window image, read from the file |
| `EnergyIndex::build(signal, ..)` | A table that makes window images instant |
| `index.window_into(channels, out)` | A window image from the table, for live dragging |
| `index.exact_window(signal, channels, ..)` | The exact image for any channels |
| `file.read_image(i)` | A stored image, such as the DF image |

The table stores a running total along energy for each pixel, so a window image is one plane
minus another. If memory allows every channel, every window is exact. If not, it stores every
n-th channel: while dragging, the window's edges move to the nearest stored channels and the
result says which channels were used; on release, `exact_window` gets the exact image.

**PCA** (`spectrum::decompose`), on a whole cube or a rectangle and energy range, using the
existing code in `crates/pca`. It returns the scree values, component spectra and maps. It can
rebuild a spectrum, a block of the cube, or an energy-window image from a chosen number of
components.

**The automatic component count is only a starting point.** It is known to fail on real EELS.
`advice.note` says so in plain words and `advice.fell_back` says when the noise estimate was
rejected for the scree-plot elbow. It fell back on all 17 real cubes tested.

**Clear refusals:** online-only files (never opened), truncated files with both sizes, damaged
files, EDS-only files, image-only files, compressed cubes and unusual storage. Sizes declared by
a file are checked against the real file size before anything is allocated.

## How it was checked

Run `crates/engine/examples/spectrum_check.rs`, then compare with
`crates/engine/examples/spectrum_check.py`. Sample data is not committed. The small synthetic
tests are in `crates/engine/tests/spectrum_engine.rs`.

Nine real files, 17 cubes, from 34 x 29 to 512 x 512 pixels, all 2048 channels, 80 and 300 kV,
compared with `velox_emd.py` and HyperSpy:

| Check | Worst result |
|---|---|
| Sizes, energy axis, beam, collection angle, exposure | identical |
| Spectra, rectangle sums, whole-image sums | difference 0 |
| Energy-window images, from the table and from the file | difference 0 |
| Images recorded alongside the spectra | difference 0 |
| PCA singular values, top 32 (relative error) | 6.5e-14 |
| PCA component spectra and maps, top 10 (1 minus match) | 3.4e-13 |
| Cube rebuilt from 5 components (error relative to the data's spread) | 8.4e-7 |
| Window image of the rebuilt cube (relative error) | 6.4e-8 |

PCA was compared on a central crop of up to 64 x 64, on two whole 128 x 128 cubes, and on a
128 x 128 crop of the 512 x 512 cube. The truncated file (325.8 of 438 MB) is refused with both
sizes. A real EDS-only file is refused and named.

Speed on this 32-thread PC, with the files already in the system's file cache. Reading from a
cold disk will be slower, and has not been measured.

| Operation | 128 x 128 x 2048 (67 MB) | 512 x 512 x 2048 (1.07 GB) |
|---|---|---|
| Spectrum at a pixel | under 0.2 ms | under 0.2 ms |
| Whole-image sum | about 10 ms | 0.23 s |
| Build the window table | 35-55 ms | 0.2-0.3 s |
| Window image from the table | 0.03-0.05 ms | about 1 ms |
| PCA of the whole cube | 1.3 s (HyperSpy 2.8-2.9 s) | 7.4 s |

Peak memory of the whole program, for one operation at a time on the 512 x 512 cube:

| Limit | Operation | Peak |
|---|---|---|
| 500 MB | Sum, or window from the file | 72 MB |
| 500 MB | Window table (stores every 5th channel) | 475 MB |
| 100 MB | Window table (stores every 22nd channel) | 104 MB |
| 250 MB | PCA of the whole cube | 210 MB |

The limit covers the working memory of a call. The program itself adds about 10 MB, which is
why the 100 MB case reads 104 MB. In one test, a whole-cube PCA asked to stop while reading
returned in 7 ms. The final solving step can't be interrupted and takes up to about 0.7 s for
2048 channels.

## Things found while checking

- **Pixel sizes differ from `velox_emd.py` when a spectrum image covers part of the field.**
  `velox_emd.py` divides the whole field of view by the cube's size. In `1408 SI HAADF 1.05 Mx`
  that gives 2.78 x 3.26 nm; the real pixel is 0.1845 nm, square. This engine uses the scan area
  or the image recorded alongside, and matches that image's stored pixel size exactly on all
  cubes. The `velox_emd.py` value stays available as `spatial.field_over_size`. The other
  numbers in `velox_emd.py` all match. Its pixel size needs correcting, in that project.
- **Raw values carry a constant detector offset of 100.** The files store a conversion,
  `counts = raw * scale + offset`, which is zero at a raw value of 100. In 8 of the 11 cubes
  measured the median raw value is 100-109, so most of the value is offset, and in 9 of the 11,
  9-44% of values lie below it. This engine returns raw values, as `velox_emd.py` does, and the
  PCA is matched to HyperSpy on raw values. Poisson weighting assumes values are counts, so the
  offset may be distorting the weighting and may be why the automatic count fails. That has not
  been tested. The file's `intensityScale` and `intensityOffset` give counts (zero at a stored
  100; `docs/archive/research_2026-11-28.md`, 3). Decided (Nick): take the offset off before
  PCA, as HyperSpy does; what happens below zero is still his to choose. Not built yet.
- **Component signs can differ from HyperSpy when a region has fewer spectra than channels.**
  The sign of a component is arbitrary and rebuilt data is the same. With at least as many
  spectra as channels, the top 10 signs all agree.

## What it doesn't do yet

- No on-screen tool. The viewer only uses `spectrum::open` and `SpectrumFile::summary`, to list a
  file's spectrum images in Info.
- EDS spectrum images are detected but not read.
- DM3/DM4 spectrum images aren't read.
- Compressed cubes, and cubes not stored one scan row per chunk, are refused. Velox wrote every
  sample in the supported form.
- The detector offset is not yet taken off before PCA (decided above).
- No background subtraction, energy alignment or thickness maps.
- Rebuilt cubes aren't saved to a file yet, though `rebuild_block` is made for doing that.
- A rectangle's summed spectrum is read from the file each time, so dragging a large rectangle
  on a big cube will need throttling.

## What an on-screen tool will need from it

1. Call `spectrum::open` when a file is chosen. On an error, show its text. If it works, list
   `signals` by `title`, show `notes`, and show any scan image marked `simultaneous`.
2. Run long calls on a background thread, with a `Control` for Stop and the progress bar.
3. Build an `EnergyIndex` when a cube is shown. Use `window_into` while dragging, and when
   `exact` is false show the channels used, then call `exact_window` on release.
4. Convert between energies and channels with `signal.energy`.
5. For PCA, show the scree plot and maps, show `advice.note` next to the suggested count, and
   let the user choose. Show `notes` too.
6. Decided (Nick, `TODO.md`): the table only when it fits in half the free memory,
   made smaller (running totals every few channels); PCA as HyperSpy does it, with the offset
   taken off. At full resolution the table is twice the size of a 16-bit cube.

## What a spectrum-image view would do

It would be a tool view of its own, using the pieces already built. Nick agreed to it as below,
with a list of the file's parts under the browser:
- The main area: the DF image, or an energy-window image.
- The settings bar under it: the spectrum, either at the pixel under the pointer or summed over a
  dragged rectangle, with an energy window to drag on it. Dragging the window updates the image
  live.
- PCA: the scree plot, component spectra and maps, and a component count chosen by hand. The
  automatic count is shown as a suggestion only, since it fails on real EELS.

## Ways to show several channels

Nick: both side by side and overlay. The design, with Compare, is in
`docs/compare_channels_design.md`.

- **Side by side:** two to four channels in the main area with one pan and zoom, using the
  split-view code that already exists.
- **Overlay:** channels mixed in colour, one colour per channel. This suits EDS element maps.
- **Flick:** a key or button to step through channels, as for images. Next channel exists in the
  Image menu already.
