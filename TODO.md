# To do

The single status list. Roughly in priority order within each section. Results and reasoning are
in `PLANNING.md`; how the viewer works is in `docs/viewer.md`. Dated notes and reviews are in
`docs/archive/`.

## Now

- [ ] Panel redesign, all six pieces built 2026-11-24 (edge strips, right column sections, Info
      with pins, histogram handles, settings bar, arrow keys, browser glides): Nick to try them and
      say what to change
- [ ] The view bar at the top is "completely jank" (Nick, 2026-11-24): find out from him why
- [ ] Go through each filter one at a time with Nick: its settings bar, its main settings, and its
      own view (`docs/tool_views.md`). Decisions waiting for this pass are marked "(tool pass)" below
- [ ] Finish the Mac checklist (`docs/mac_build.md`), and try the main screen on the Mac

- [ ] Audit of 26 Nov (`docs/archive/audit_2026-11-26.md`): choose what to fix. Nothing in the code was
      changed for it
- [ ] Noise2Void: try the view and the filter (`docs/viewer.md`, Noise2Void). Confirm or change
      the **Guess** points in `docs/n2v_plan.md`
- [ ] A test that fails at the 26 Nov commit too, not from the N2V work:
      `tool_plots::tests::clicking_a_component_image_gives_its_number` (egui: "Dropped
      TexturesDelta with 1 unapplied deltas")

## Decisions for Nick

Patch-PCA
- [ ] The automatic patch size (1 nm, as in the Python app) gave 123 px on a 12 Mx image. Keep it?
- [ ] Components left out are kept by number when the layer runs again with new peak or patch
      settings, so "component 2" can be a different pattern. Should a new fit clear the list?
- [x] Should the Peaks view open by itself while a peak setting is dragged? Yes (Nick): it does

Filters (tool pass)
- [ ] Scan-line Shift is on by default and unreliable: on 14 real images with known errors it
      removed them on 6, did nothing on 3 and made 5 worse (`docs/timings.md`). Off by default
      until reworked?
- [ ] What Wiener and ABSF should be. Nick: Wiener is probably an ordinary filter; ABSF undecided
- [ ] Crop, bin and rotate change the image size, so they can't be ordinary filters: a separate
      geometry step before the filter stack?
- [ ] Should a selected filter open on the view that suits it (as Bragg opens on the FFT)?

Bragg (`docs/bragg_design.md`)
- [ ] Splitting two lattices: a duplicated filter with Keep and Remove swapped (built), or one
      filter giving both images?
- [ ] Aperture shapes: circles only, or also the rectangle and polygon tools on the FFT?
- [ ] Should a lattice found in Bragg be offered to other tools (Patch-PCA's peak distance,
      measuring)?
- [ ] Should a fitted lattice go with Keep filters when changing image? Hand-picked spots don't

Display and FFT
- [ ] Is Reverse still needed, now the min and max handles can be dragged past each other?
- [ ] Should the FFT's and residuals' colour maps be remembered too, like the image's?
- [ ] The FFT doesn't update during video playback, only when it stops. Should it?
- [ ] Where the FFT's radial and angular profiles go in the window (the log-polar view has them
      in the main area now)
- [ ] Pixel size from a known lattice spacing on the FFT: Nick asked why; explain the use

Browser
- [ ] When the name filter hides the selected file, should its image stay on screen?

Noise2Void (`PLANNING.md`, Noise2Void and GPU)
- [ ] Typical image sizes for N2V (affects how practical training on the user's GPU, or CPU, is)
- [ ] The libtorch download on first use: where it goes, how it is updated, what happens offline

4D-STEM (`docs/4dstem_design.md`)
- [ ] 4D files show in the browser like any other, with the summed counts as the thumbnail (a few
      seconds each to make). Is that right?

Channels and spectrum images (`docs/spectrum_engine.md`)
- [ ] Several channels on screen: side by side, overlay, or both?
- [ ] Spectrum images: image in the main area and the spectrum in the settings bar, as proposed?
- [ ] How much memory the energy table may use by default (at full resolution it is twice the size
      of a 16-bit cube, and it is what makes dragging the energy window instant)
- [ ] PCA on raw EELS values or on counts: Velox stores zero counts at about 100 on the raw scale,
      which Poisson weighting treats as counts. It may be why the automatic count fails

## By hand

Things only a person at the screen can check. Nick judges anything about the look.
- [ ] Nick to judge by eye: the layout, the FFT look, rulers, residual colours, the log-polar plot
- [ ] Nick to judge by eye: the colour map list, how the maps are grouped, and torch as the default
- [ ] Nick to judge by eye: the size of the labels, marks and scale bars in pictures
- [ ] Nick to correct the list of each filter's main settings (`docs/interface_design.md`)
- [ ] Split image and Split FFT, in Cartesian and log-polar
- [ ] Histogram handles: drag them, drag one past the other, double-click to reset, save a PNG while
      inverted
- [ ] Arrow keys: click a filter, a slider, the comparison bar and the image, and press the arrows
- [ ] Patch-PCA: drag Peak distance and Peak threshold in the Peaks view; the three views
- [ ] Flick through a folder with Patch-PCA in the stack
- [ ] Keep filters when changing image: flick through a real session. Is an untouched copy being
      brought up to date when you come back what you want?
- [ ] Measuring: drawing, dragging ends, the panel, the profile plot, Copy the values
- [ ] Paste Copy FFT and Copy all panels into a slide; Export FFT PNG's dialog
- [ ] Windows: Open dialogs, drag and drop, mouse back and forward, Settings, the save dialog and
      its overwrite warning, Copy FFT and Copy all panels
- [ ] Saving and exporting in general, and the keyboard shortcuts (not tried yet, 25 Nov)
- [ ] The close-during-save question, the "still loading" note, channel names in the window
- [ ] Not tried in the real app: a file changing on disk while open, the mains filter during a
      real video and a save, adding a filter after playing a video with none
- [ ] The comparison labels, the FFT caption note, the residual markers, the "too narrow"
      log-polar message, and the status line note about the graphics card
- [ ] The short-lived states: a comparison while it works, a click on an FFT still on its way, Save
      while a series is being read
- [ ] A real out-of-memory refusal from the graphics card
- [ ] Copy FFT and Copy all panels on Linux (the clipboard fix has never been run there)
- [ ] Running without the main GPU (`--integrated`, `--software`) in a real on-screen window
- [ ] Mains plots on a real image with a measurable wobble (28 local images had none)

## Main screen (`docs/interface_design.md`)

- [x] Layout: browser, tools bar, image, right column (Info, FFT, Display, Filters), one status line
- [x] Folded panels: a thin strip with a small arrow; the column's sections fold at their headers
- [x] FFT pane: follows the image, own view and display settings, right-click options; every FFT
      opens on the same spatial-frequency range, and Reset view goes back to it
- [x] Spot marks with rulers on the image; FFT region, live while sliding; log-polar FFT
- [x] Comparison: After, Before, Residual, Split image, Split FFT
- [x] Arrow keys act on the last area clicked, with a coloured line
- [x] Histogram with min and max handles, dragged past each other to invert
- [x] Browser glides to the current file when flicking, keeping up with a held key
- [ ] FFT mark and ruler colours must contrast on every image (Nick, 25 Nov)
- [ ] Display ideas from Nick: Log for images, a one-click contrast saturating 0.1 % at each end
- [ ] Tabs, split view, bottom panel and command palette from the layout design
- [ ] Later: docking panels (fixed places first, contents kept apart from where they sit); a key
      or button to see only the image

## Tools and filters (`docs/tool_views.md`)

- [x] Fix edge effects in the FFT-based filters (ABSF, Wiener, Bragg peak mask)
- [x] Run and Stop for slow filters, in their row
- [x] Patch-PCA rebuilt with a live peak search, Peaks, Components and Component maps views,
      components left out, Centre spike fix, Noise scaling, Sub-pixel alignment, second pass
- [x] FFT peak mask (Bragg) rebuilt: spots, hexagons and rectangles placed by hand, orders, Fit,
      Keep and Remove, twist and moiré, Duplicate (`docs/bragg_design.md`)
- [ ] Wiener and ABSF remove too little noise, by an amount that depends on image size (25 % of the
      true noise level at 128 px, 88 % at 2048 px). Caused by the FFT edge fix; Nick: a bug from
      the padding
- [ ] Bragg: the scripted window check has no steps for it yet
- [ ] Bragg: lattice labels on the image (spacings are in the list)
- [ ] Patch-PCA: flick through components one at a time with the eigen-template large
- [ ] Despike's marks of the pixels replaced, and Gaussian's ring on the FFT (both small)
- [ ] More options on filters that need them: list in `docs/tool_views.md`, What each filter lacks
- [ ] Better scan-line correction: only 24-36 % of the error removed on tight aligned lattices, and
      its effect is hard to judge
- [ ] Mains noise: test on a real line-synced image (0 of 593 local images); handle a harmonic that
      coincides with lattice rows; it assumes the fast scan runs along the rows
- [ ] Channel mix refuses channels of different sizes (it says so in its row)
- [ ] Non-local means runs but doesn't denoise well: improve or drop
- [ ] GPU versions of the filters where they are worth it (all run on the CPU now)

## Viewing and workflow

- [x] The filter stack follows you through images: Filters › Keep filters when changing image, on
      by default
- [x] Compare before and after a filter, flicking or side by side, with linked pan and zoom
- [x] Click an FFT spot for its d-spacing and direction, drawn on the image
- [x] Copy FFT, Export FFT PNG with a calibrated scale bar, Copy all panels
- [x] Measuring: distances, angles, line profiles with spans, region statistics, on the FFT too
- [x] Colour maps: CMasher's sequential and diverging maps, exact Inferno and Viridis, one table for
      the whole program (`crates/colormaps`), torch by default, Reverse, live preview
- [x] Settings: move the saved-thumbnail location, including its files; remembered last image and
      its filters (same build only)
- [ ] Browse by metadata: filtering done (pixel size, size, frames, channel, voltage, detector);
      sorting not yet. Magnification declined (Nick: pixel size is better)
- [ ] FFT lattice fitting: hexagon, rectangle, fit and spacings are done in Bragg; labelling
      reflections on the image is not
- [ ] Compare between images
- [ ] Publication figure export: panels, scale bars, labels

## Videos

- [ ] Test on 4k videos, and the 200- and 400-frame stacks in the Au on G folder (larger videos copy
      each frame to the GPU as it is shown, which may show at 4096 px)
- [ ] Contrast is fixed from the first finished frame
- [ ] Keep finished frames when a stack is changed back (a whole-video Patch-PCA run is lost too)
- [ ] Test the memory limit with a video too big for it, in the window
- [ ] Saving a video with Patch-PCA processes every frame, which can take a while
- [ ] Series over 2 GB (as float32) show only their first frames, and series are read whole before
      playing: very long ones would want streaming

## Files and saving

- [x] Read HyperSpy `.hspy`, images and series, checked against HyperSpy
- [x] Read TIFF, with Velox, Thermo Fisher and ImageJ metadata and pixels of 1 to 15 bits
- [ ] TIFF not read yet: predictor, tiles or reversed bit order with 1 to 15 bits; 16-bit floats,
      64-bit integers, CMYK and YCbCr colour
- [ ] Saving with filters: all channels, not just one
- [ ] Saving the original without reading the whole file into memory
- [ ] Which metadata a saved `.hspy` must carry for HyperSpy and the Python app
- [ ] Old "no unit" shown for stacks already in the saved-thumbnail cache
- [ ] SER/EMI and MRC: check against reference readers
- [ ] Compressed files are decompressed whole each time they are opened, thumbnails included
- [ ] Images above about 32,000 px per side: the shrunk copy is over the GPU limit and skipped, so
      zooming out that far shows false patterns
- [ ] The thumbnail cache is never trimmed
- [ ] Online-only files can't be downloaded from the app
- [ ] Folder watching polls once a second rather than using the system's change notifications

## 4D-STEM (`docs/4dstem_design.md`)

- [x] Merlin MIB and HyperSpy/pyxem files, detectors, centre of mass, DPC and iDPC from four
      quadrants, PCA and NMF on the graphics card, SSB with Guess, 4D filters
- [x] Bug: a DPC, iDPC or SSB image couldn't be saved or exported (Save opened the MIB file as an
      EMD). Now saved from memory under its name, with the scan's pixel size (27 Nov)
- [ ] Leaving a 4D file throws away its detectors, results and optics settings (audit 26 Nov,
      usability second pass, 2)
- [ ] SSB with coma and higher aberrations, if wanted
- [ ] Later: raw MIB frames (`R64`), flyback frames, the WS2 4D files, ptychography results

## Spectrum images (`docs/spectrum_engine.md`)

- [x] Open Velox EELS spectrum images, with sums and energy windows, in the engine
- [x] Spectrum-image PCA connected to the file reader in the engine
- [x] Browser tiles marked EELS/EDS; Info lists the cubes
- [ ] Show spectrum images on screen, then EDS
- [ ] Several channels on screen at once (side by side or overlay)
- [ ] Automatic component count fails on real EELS (falls back to an unvalidated elbow)
- [ ] Randomized solver up to 11.5 % off on spectrum images

## Noise2Void (optional add-on; plan in `docs/n2v_plan.md`)

- [x] N2V view (train, live image, Stop, Continue, presets, models) and the Noise2Void filter.
      Plan and messages in `docs/n2v_plan.md`
- [ ] A saved filter stack recalls a Noise2Void filter without its model: store the model's path,
      or ask for it
- [x] Add-on downloaded by the viewer from pytorch.org (NVIDIA, processor only, Mac), only the
      libraries kept; Settings › Noise2Void add-on with Remove. One trainer for both Windows
      packages, checked on this PC with each (27 Nov)
- [ ] By hand on the Mac: build with `LIBTORCH` set (`docs/mac_build.md`), then check the trainer
      uses the Mac's GPU (`crates/n2v_train/README.md`, "Mac") and the add-on download. Written,
      never built there: the trainer's C++ part, MPS, finding libraries through DYLD_LIBRARY_PATH
- [x] Ubuntu PC: trainer built with the CPU-only package and checked on the processor, including
      drive.py and the viewer's real-trainer test (27 Nov)
- [ ] By hand on the Ubuntu PC: the NVIDIA add-on download and training on the card
      (`docs/linux_build.md`, check 10)
- [ ] Shared computers: one add-on for every user, for people given the viewer. The viewer runs
      as each user and can't write to a system folder; for now only the Ubuntu PC's install
      script does it, from the build folder
- [ ] `THIRD_PARTY_NOTICES.md` covers only the colour maps: add the fonts built into the window
      (egui's, under the OFL and Ubuntu font licences), libtorch's BSD notice for the trainer, and
      webpki-roots (CDLA-Permissive-2.0, used for the add-on download). Every other dependency is
      MIT, Apache-2.0, BSD, ISC, Zlib or Unicode
- [ ] One download per system for new users, holding the viewer and the trainer (and on Windows
      Microsoft's C++ runtime, which `scripts/build_share.ps1` now puts beside the trainer)
- [ ] The NVIDIA add-on keeps every library in the package (4.4 GB); the trainer was found to
      need 3.6 GB of them. Keeping fewer is possible but untested on other cards
- [ ] Learning rate that doesn't rely on a known last step
- [ ] Judging free GPU memory on the Mac (the batch is never split there)
- [ ] Training speed on the Mac: PyTorch (MPS) against Burn's Metal route
      (`experiments/n2v_burn/README.md`)
- [ ] Why splitting a training batch hurts quality
- [ ] Later: step counts and denser blind-pixel grids
- [ ] Python n2v_stem misses GPU memory used by other programs on Windows (not changed)

## Code

From the code review of 2026-11-23 (`docs/archive/review_2026-11-23.md`) and the window audit
(`docs/archive/audit_2026-11-23_app.md`). Review steps 1 and 2, the restructure and all 21 window
audit findings are done, except what is listed here.
- [ ] Frames copied on the window's thread: with a slow filter not run on the whole video, while
      dragging a filter's slider, or moving frames while comparing (7 ms at 4096², measured).
      Moving it needs D3
- [ ] D1, partly done: one image view holding its image, view, stack and GPU state (an image pane
      is now one thing, `app/src/pane.rs`)
- [ ] D2: split the large `App` into browser, image view, inspector, menus and tools, with one
      screen-to-image transform
- [ ] D3: one thread runtime with priority lanes, and one memory budget
- [ ] D4: slow filters own their panels, with throttled updates (needed before N2V)
- [ ] D5: a file format trait, so a new format doesn't touch several files
- [ ] Duplication: contrast, scale bars and units, reader layouts, grid and list code, FFT plans,
      three cancel types
- [ ] Bench and scripted modes behind a `dev-tools` feature, out of the shipped app
- [ ] Dead code: several small leftovers
- [ ] Tests to check for and add: reader layouts agree, viewer and saved calibration match, saved
      frame count, no files written by default, Mac and Linux checks

## Platforms and sharing

- [x] Mac build: reported fine by Nick, 2026-11-23
- [x] Linux build on the Ubuntu PC
- [ ] Ubuntu PC: run the checks in `docs/linux_build.md`
- [ ] Linux, Wayland: the viewer doesn't give its window a name, so the dock may not match it to
  the "STEM Viewer" menu entry (one line: set the window's app id)
- [ ] Real first launch and slower-PC test on another machine (a first launch with empty driver
      caches didn't finish in 70 s in an artificial test on Windows)
- [ ] Testers: unmanaged PCs or Teams screen share, as managed PCs block the unsigned program
- [ ] Code signing
- [ ] Mac "Open with" and double-clicking files
- [ ] Licence: `THIRD_PARTY_NOTICES.md` exists; add a `LICENSE` file (GPL-3), and have the share
      scripts copy the notices next to the program (`scripts/build_share.ps1` doesn't yet)
- [ ] Maybe: a web version for demos

## Housekeeping

- [x] Builds and programs in the visible folder `C:\STEM Viewer`, not AppData
- [x] The 3 GB of old N2V test results moved out of Dropbox, to
      `C:\STEM Viewer\old test results\n2v_burn_out` (delete when no longer wanted)
- [ ] Project name, then rename `stem_browser` and the `browse_*` packages
- [ ] Licences of the Berkeley packages (only matters for porting code)

## Later or maybe

- [ ] Live mode: apply the stack to files as they are saved at the microscope; AutoScript later
- [ ] Two files together, as composite images (difference, sum, mixing), probably after each is
      processed. How it works in the window is open
- [ ] Column fitting (2-D Gaussians on the peaks): not yet
- [ ] GPA strain maps: maybe, with column fitting
- [ ] DPC and iDPC from a segmented detector's own channel images (done for 4D data)
- [ ] Atom column finding: FFT-fed, with plane indexing and mouse feedback; may belong offline
- [ ] Colour map designer in OKLCH, and 2D colour maps
- [ ] Not wanted for now (Nick, 25 Nov): series align and average; saving and reapplying filter
      stacks as recipes; output of a chosen subset of images with a stack (batch)

## Set aside

One line each; the reasons are where the pointer says.
- Tool windows (and their extras for Background flatten and Channel mix): set aside 24 Nov, they
  competed with the settings bar (`docs/archive/tool_windows.md`)
- Automatic Bragg peak search: Nick wants peaks chosen by hand; on a real WS2 image it picked 106
  peaks, 11 of them finer than 60 pm. Find lattices (automatic search) too: it missed clear
  lattices on 4 of 11 real images (`docs/bragg_design.md`)
- The FFT filter's Gaussian shape and the shape choice (`docs/viewer.md`, FFT filter)
- A polygon FFT region: its sharp edge streaks the FFT (`docs/viewer.md`, FFT region)
- The View menu, the More fold in a filter row, the Open window pop-out (`docs/interface_design.md`)
- A filmstrip along the bottom instead of the browser column (`docs/archive/panel_redesign.md`)
- Looks A, B and C from the look study, on the `look-a`, `look-b` and `look-c` branches; dropped
  until after the panel redesign (`docs/archive/look_study_2026-11-23.md`)
- `.zspy` files (`PLANNING.md`, File reading and saving)
- Builds in `AppData\Local\stem-viewer`: AppData is hidden and meant for settings (`PLANNING.md`)
- Others, with results, are in `PLANNING.md` (search for "set aside") and `docs/4dstem_design.md`
