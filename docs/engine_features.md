# Measurement, lattice and metadata engines

Three calculation libraries in `crates/engine/src/`. They have no window code. On screen,
measuring uses `measure.rs`, Info and the browser's metadata filter (through the thumbnails) use `metadata.rs`, and the
FFT peak mask (Bragg) uses `lattice.rs`.

## Measure (`measure.rs`)

What it offers:

- Line profile between two points: calibrated position and value, averaged across a width,
  with optional Gaussian smoothing along the line. Bilinear (default) or bicubic.
- Distance, direction, the angle between two lines and the angle at a point, in calibrated units,
  including images with different x and y pixel sizes.
- Mean, standard deviation, minimum, maximum and count of the image, a rectangle, or any shape
  inside a rectangle (`stats_where`: the window's circle and polygon regions).
- The strongest repeat along a profile (`strongest_repeat`): the period of its strongest wave.

How it was checked:

- Profiles match the Python app's own sampling code (SciPy) to within 0.0002 on five test lines,
  with widths from 1 to 8 and with smoothing.
- Tests cover lines partly or wholly off the image, zero-length lines, NaN pixels and unequal
  pixel sizes.
- On a 4096 x 4096 image: statistics 3.4 ms, a corner-to-corner profile 0.2 ms, or 1 ms with
  width 99 and smoothing.

Where it differs from the Python app:

- A sample off the image is blank. Python repeats the edge pixel. `Outside::Edge` gives Python's
  behaviour.
- NaN pixels are left out of averages. In Python they spread through the result.
- A line shorter than one pixel still gives a result.
- With unequal pixel sizes, length and "perpendicular" are worked out in calibrated units.

Not done yet: profiles along curved or multi-segment lines.

## Lattice (`lattice.rs`)

What it offers:

- Start from one or two spots and a lattice type: hexagonal, rectangular or oblique. Spots can be
  given with their labels, such as (2 -1) and (1 1).
- The fit finds each predicted spot's position between FFT pixels, rejects spots that don't stand
  above their local background, and fits the two basis vectors, working outward from low orders.
- Results: a, b and gamma with uncertainties, each reflection's (h k), position, spacing, strength
  and residual, and a verdict of Good, Fair or Poor with the reasons in plain words.
- Hexagonal lattices can be held to perfect symmetry. The free fit reports how far it departs from
  a perfect hexagon, which measures scan distortion, and gives an equal-area lattice parameter to
  compare with a known value.
- Several lattices can be fitted together. Spots too close to measure separately are marked as
  shared and used by neither fit. The twist angle between two lattices is not changed by a scan
  distortion common to both.
- If too few spots are found, the result is a failure that says why, not a weak fit.

How it was checked:

- Synthetic images with known lattices: all three types, a rough starting spot, a 2% distortion,
  noise, non-square images, unequal pixels, Hann and Blackman windows, each padding, twists of
  1.7, 7.3, 9 and 21.8 degrees, and pure noise (which must not give a good fit).
- A real twisted WS2 bilayer, `HAADF_0306.dm4`, with the spot positions checked independently
  using NumPy. Run it with:
  `cargo run --release -p browse_core --example lattice_check -- <file> 2`

Results on `HAADF_0306.dm4` (2048 x 2048, 0.01231 nm per pixel, calibration not changed):

| | Layer 1 | Layer 2 |
|---|---|---|
| a (nm) | 0.3167 ± 0.0003 | 0.3179 ± 0.0003 |
| b (nm) | 0.3198 ± 0.0003 | 0.3200 ± 0.0004 |
| gamma (degrees) | 119.01 ± 0.06 | 119.06 ± 0.07 |
| Equal-area a (nm) | 0.3198 ± 0.0002 | 0.3204 ± 0.0002 |
| Against bulk WS2, 0.3153 nm | +1.4% | +1.6% |
| Departure from a perfect hexagon | 2.3 ± 0.1% | 2.0 ± 0.2% |
| Spots used | 5 | 5 |
| RMS residual (FFT pixels) | 0.36 | 0.41 |
| Verdict | Fair | Fair |

The twist is 1.59 ± 0.06 degrees, rated Fair. Measuring the two strongest pairs of spots directly
in NumPy gives 1.58 and 1.78 degrees, so 1.6 to 1.8 is a fair reading.

What limits this result:

- At this small twist the first-order spots of the two layers overlap, so the fit uses only 5
  higher-order spots per layer.
- A weaker third spot sits midway between each pair, at about a third of their power. The fit
  doesn't model it. It may pull the measured positions inward, which would make the twist read
  slightly low. What it is has not been established.
- The fitted lattice parameter varies from image to image in this folder (equal-area a from 0.3197
  to 0.3214 nm among fits not rated Poor). That is several times the stated uncertainties, which
  don't include the calibration or distortion that varies across an image.
- The starting spots in the check program are picked automatically and this only works on some
  images. On the other four local images in the folder, one gave no fit, and three gave at least
  one lattice rated Poor. Their numbers are not validated. In the viewer, the user chooses the
  spots (the FFT peak mask).

Not done yet: separating overlapping spots by fitting them together, which would bring the
first-order spots back into small-twist fits; distortion that varies across the image; and a
lattice type for square lattices (use rectangular). The moiré of two lattices is done
(`lattice::moire`, shown by Bragg).

## Metadata (`metadata.rs`)

What it offers:

- Magnification, detector, dwell time, voltage, date and time, image size, pixel size and frame
  count, for DM3, DM4 and Velox EMD (old and new layouts), without reading pixel data. HyperSpy
  and TIFF files are read too; the checks below were on DM and EMD files.
- A field the file doesn't record is empty. Nothing is guessed.
- An online-only Dropbox or OneDrive file is refused before it is opened. A damaged file gives an
  error.

How it was checked:

- Timed on 1,699 local files (58 GB). The first read took a typical 5 to 11 ms per file, and
  about 0.6 ms once the system has the file cached. The slowest took 33 ms. The 15 online-only
  files in the EMD folder and the 157 in the WS2 folder were skipped unopened.
- Display names checked on 5 multi-image EMD files of each Velox layout. Every image that has a
  display entry gets its name. The others have none in the file, so their name stays empty.
- Compared with HyperSpy on 32 files across all formats. Voltage and magnification agreed
  everywhere both had a value. The differences, each looked into:
  - DM stacks: this reader finds the real pixel size in the frame records, where HyperSpy reports
    1 pixel.
  - One movie: this reader gives the first frame's dwell time (4.2 µs) and time. HyperSpy gives
    the values from when the stack was created (1.6 µs). All 401 frame records say 4.2 µs, and
    the time between frames agrees with it.
  - One EMD image with no recorded pixel size is left empty, where HyperSpy reports 1.
  - One EMD image has 29 frames in the file, where HyperSpy loads a single image by default.

Dates in DM files: the date text follows the PC's regional style, so "05/04/2025" can be read two
ways. This reader uses the exact clock value stored beside it. For `HAADF_0306.dm4` that gives
5 April 2025, matching the scan's own time stamp, where HyperSpy reports 4 May. If nothing settles
an ambiguous date, the date is left empty and the text is kept separately.

EMD times are given in UTC, because the file doesn't say which time zone the microscope was in.

Names of the images in a Velox file come from the reader's own lookup (`reader::emd_labels`), so
Info and the channel list agree.
