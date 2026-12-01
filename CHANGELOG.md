# Changes

What changes for the user in each version. The newest is at the top.

## Unreleased

- Spectrum images on screen: Velox EELS and EDS, and DM EELS spectrum images (dual EELS as its
  two files). The spectrum beside the image: point or drag on the image for a position's or a
  rectangle's spectrum, drag an energy window on the spectrum for its image, live. PCA and NMF,
  on the whole image or a rectangle and all energies or the energy window, with each component's
  map and spectrum (and PCA's scree plot), and the data rebuilt from a chosen number.
- Crop, Bin and Rotate filters (Filters › Size). Filters above them work on the smaller or turned
  image; the view, scale bar, FFT, measuring and saving use the result's own size and pixel size.
- The program is called Fast STEM Browser (`fast_stem_browser`). Its settings and thumbnails move
  to a folder of that name the first time it runs; nothing is lost.
- An icon, in the taskbar, the window and on the Mac.
- Help › About: the version, the build it was made from, and the licences.
- Help › Copy diagnostics: details of the computer and the program, to paste into a bug report.
- If the program stops because of an error, a message says what failed, with the details on the
  clipboard.
- `--help` and `--version`. The test options are only in a build for developers.
- Saved files record the program, version and build that made them.
- The browser sorts by time (oldest first) by default, or by name, or newest first.
- Tick files with T or Ctrl+click; a ✓ switch shows only the ticked files.
- File › Export video: a series as a looping GIF or as numbered PNG frames, as on screen, with
  filters or the original: a range of frames, every n-th, the speed, scale bar and frame time.
- File › Export video: MP4 (H.264), which plays in any player, browser or slide show, with a
  CRF slider from more detail to a smaller file. About half the size of a GIF of noisy data.
- File › Batch: the filters on every ticked file, each result saved in a folder. Each file's
  image is the one with the same name as the image shown (HAADF, say), else its first.
- Noise2Void over many images: Train on the ticked files together (one model from all of them);
  Apply to ticked, which puts the model in the filter stack and opens Batch; and Each on its own,
  which trains on each ticked file, or each frame of a series, by itself and saves each result,
  with the time it should take shown first, progress, Cancel and a summary.
- File › Export figure: the image at a chosen width, with a scale bar of a chosen length, a colour
  bar and a panel letter, as PNG or TIFF, or copied.
- Copy image (right-click the image): the image alone with its scale bar, for a slide.
- Display: an Auto button (0.1 % saturated at each end) that switches between linear and log.
- With Remember on, each folder keeps its colour map, contrast, gamma and log scale.
- Strain (GPA): strains and hydrostatic in iceburn, rotation in watermelon, centred on zero; the
  image's own colour map is left alone.
- Open file offers MIB and HDF5 files too.
- NumPy `.npy` files: images, videos and 4D-STEM scans, of every integer and float type, either
  byte order, C or Fortran order. A 3-D array is read as a video, a spectrum image (a series of
  energy slices for now) or a 4D-STEM scan from its shape; when more than one is likely, the
  channel list switches between them.
- 4D-STEM: ready-made BF, ABF, ADF and HAADF detectors on the bright disc, set by the convergence
  angle, with their ranges in mrad.
- 4D-STEM: radial and angle profiles of the pattern shown (Profiles, at the pattern's top right),
  in mrad once the convergence angle is known, with Save CSV.
- 4D-STEM: the pattern is measured in pixels until the convergence angle is known (from the
  microscope's file, or typed in the Detectors or Phase menu); before, a stand-in of 20 mrad gave
  mrad that meant nothing.
- Linux: a `.deb` package that installs for everyone, with a menu entry.
- Fixed: Patch-PCA's component map could keep its old colours when zoomed out after the colour map
  changed.
- Fixed: the folder chosen in Batch, or in Noise2Void's Each on its own, could appear only once
  the mouse moved.
- Fixed: a PNG, a video or a Batch picture saved while the display was on a log scale came out on
  a linear one, and Strain's strains and rotation in the image's colour map instead of their own.
- Fixed: the FFT peak mask's apertures, the FFT filter's mask and rings, and Strain (GPA)'s
  reference area were missing from copied and exported pictures.
- Copied and exported pictures draw the FFT region, rulers, spot marks and measurements as the
  screen does: the same words (0.277 nm · 32°, not 0.277 nm, 32 deg), a measurement's label in
  white, and a circle's centre marked.
- Fixed: Despike's picture follows the Threshold slider while it is dragged. It used to
  update only once the slider was let go, on most drags.
