# Changes

What changes for the user in each version. The newest is at the top.

## Unreleased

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
- File › Batch: the filters on every ticked file, each result saved in a folder.
- File › Export video: a series as a looping GIF or as numbered PNG frames, as on screen, with
  filters or the original: a range of frames, every n-th, the speed, scale bar and frame time.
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
- Linux: a `.deb` package that installs for everyone, with a menu entry.
- Fixed: Patch-PCA's component map could keep its old colours when zoomed out after the colour map
  changed.
