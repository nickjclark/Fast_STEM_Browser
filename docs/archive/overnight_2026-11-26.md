# Night of 26-27 Nov 2026

## Done

- **TIFF files open**, including 12-bit. Velox TIFFs give their pixel size, detector, kV,
  magnification, date and scan timing, and Info lists the whole Velox record. Thermo Fisher SEM
  and FIB TIFFs, ImageJ TIFFs and the viewer's own exports open with their pixel size too.
  Pixels of 1 to 15 bits are unpacked by the viewer: uncompressed, LZW, Deflate or PackBits. Your
  two files in `Downloads/pics` give the same pixels and pixel size as Python's tifffile. Hand-made
  1-, 4-, 10-, 12- and 14-bit files give the same values as tifffile with imagecodecs.
  `C:\STEM Viewer\stem_browser.exe` is the new build. The TIFF work is committed locally.
- **Noise2Void plan**: `docs/n2v_plan.md`. Not built, as you asked. It covers:
  - what you'd see
  - the two presets
  - the settings, with Struct length
  - Save model and Load model
  - the progress bar
  - how it would be built: a separate training program linked to libtorch, which the viewer
    starts
  - the checks, and the order of work
- **Audit** of readability, performance, documentation and usability, each done twice (the
  second pass checked the first and looked where it hadn't): `docs/audit_2026-11-26.md`. Read-only:
  no code was changed because of it.
- **Docs streamlined.** The manual is now just the manual (`docs/viewer.md`). Timings and checks
  are in `docs/timings.md`, and the Windows build is in `docs/windows_build.md`. `TODO.md` is the
  one status list, with "Decisions for Nick" and "By hand" sections. Dated notes and finished
  reviews are in `docs/archive/`, after their open points were copied into TODO. About 30
  out-of-date or wrong statements were corrected. Nothing set aside or measured was dropped.
- **Project memory** trimmed: the old state note was replaced, the editing rules are in one note,
  and duplicates of CLAUDE.md were cut.

Not committed: `CLAUDE.md`, `TODO.md` and `docs/linux_build.md` hold your uncommitted Linux edits
as well as mine, so I left them, with your `scripts/build_linux.sh` and `install_linux.sh`. The
other doc changes are committed.

## For you

- The N2V plan's **Guess** points, for you to confirm or change:
  - DecoNoising applies to the channel shown, whatever its name.
  - It shows the blurred-back image, with Deconvolved as an option.
  - Updates come about once a second, covering only the part on screen above 2048².
  - Steps sets the schedule, Stop keeps the weights, and Continue starts a fresh schedule.
  - Models go in one `.safetensors` file; n2v_stem's `.pt` files aren't read.

  Also: should the presets keep n2v_stem's 1e-4 for 1000 steps, or take the 1e-3 for 500 steps
  that the tests found as good?
- **A bug the audit found**: a DPC, iDPC or SSB image from a MIB file can't be saved or exported.
  Save and Export try to open the MIB file as an EMD and fail. Only Copy all panels works.
- **Speed figures**: "preview 12 ms · full 48 ms" is still under the Filters panel, and
  "x s on …" is in the 4D Decompose menu, though you asked for speed figures to go.

## Suggested next, in order

Small, an hour or less each, no decisions needed:

1. Saving 4D results (the bug above).
2. Remove the leftover speed figures.
3. Open File lists `mib`, `hdf5` and `h5`.
4. Fix the key and click mix-ups:
   - Esc should do one thing per press. It now puts a tool away and also drops the filter
     selection.
   - Double-clicking to close a polygon also fits the view.
   - A 4D polygon detector can be left with one or two corners.
5. The FFT peak mask shouldn't do its full FFT before any spot is chosen.
6. The filter check test should fail when a filter starts refusing images, and tests that are
   skipped should say so instead of passing.

Medium, a session each:

7. Typed values and double-click to reset for filter sliders.
8. A few seconds of "Deleted · Undo" after removing a filter, a Bragg lattice or measurements.
9. Keep a 4D file's detectors, results and optics settings for the session when you move away.
10. One way to run background work: crash-safe, with a proper Stop.
11. Faster settled results for Wiener, ABSF and the FFT filter (up to about 1.8×).

Needing your view first:

- Keep the selected filter and its comparison view when flicking to the next image.
- Stop bottom panels resizing the image.
- Right-click always opening a small menu.
- Showing black and white as data values.
- What a click on the FFT should do.
- Marking SSB's default optics so they don't look like values from the file.

And Noise2Void steps 1-3 from its plan, once the Guess points are settled.
