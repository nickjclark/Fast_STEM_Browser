# To do

The single status list. Roughly in priority order within each section. Results and reasoning are
in `PLANNING.md`; how the viewer works is in `docs/viewer.md`. Dated notes and reviews are in
`docs/archive/`.

## Now

- [ ] Panel redesign (edge strips, right column sections, Info with pins, histogram handles,
      settings bar, arrow keys, browser glides): Nick to try them and say what to change
- [ ] The view bar at the top is "completely jank" (Nick, 2026-11-24): find out from him why
- [ ] Go through each filter one at a time with Nick: its settings bar, its main settings, and its
      own view (`docs/tool_views.md`). Decisions waiting for this pass are marked "(tool pass)" below
- [ ] Finish the Mac checklist (`docs/mac_build.md`), and try the main screen on the Mac

- [ ] Review of 28 Nov (`docs/archive/review_2026-11-28.md`), on the branch `review-2026-11-28`:
      test it on the Ubuntu PC (`../STEM_Viewer_testing/`, outside git) and do the window's checks
      on the Mac, try its four new checks in the window, then merge into `main`. Then choose what
      to fix from its list. Questions for Nick on the Mac's speed changes: end of
      `docs/archive/mac_speed_2026-11-29.md`
- [ ] Second round of 28 Nov, also on `review-2026-11-28` (six more reviews in
      `docs/archive/review_2026-11-28/reaudit_*.md`). To try in the window:
      - Noise2Void: Train / Stop and Use as filter as large buttons at the foot of the panel
      - 4D: both panes the sum at first; click or drag on either pane picks what the other shows;
        Sum at each pane's top right goes back; right or middle drag pans; a click on the scan
        image while the patterns are read shows that pattern
      - the welcome when nothing is open, the window's title, no Swap over empty panes
      - a network folder that drops for a moment (the list should stay, with a line saying so)
- [ ] Third round of 28 Nov (Nick's answers), also on `review-2026-11-28`. To try in the window
      (the list is in `../STEM_Viewer_testing/mac.md`, "Third round"): Undo and Redo, Set scale
      and Unknown scale, Wiener / ABSF and Wiener (local), filters opening on their view, Bragg's
      Output and Outputs and carried lattices, Bragg's boxes, Save's Each output, Strain (GPA)
      and its Maps, the profiles under the FFT, Save CSV, the FFT during a video, Patch size in
      the bar, the 4D sign, hyperstack channels, the Noise2Void estimate
- [ ] Left from the sweep (`docs/archive/sweep_2026-11-29.md`): the window's smaller per-frame
      costs; one tick-mark helper (Nick's call: some axes would look different)
- [ ] Full-size 4D on the graphics card (`docs/4dstem_design.md`), left: SSB at full size 1.3 s
      against 1.0 s once the full-size copy is on the card; turning blocks into columns on the card
      (0.5 s of 2.4); whether to put the frames on the card in the background after reading; a
      card-friendly packing, so a card holds whole scans (first measure its size on the real scans)
- [ ] Rethink the tests and timings (Nick, 30 Nov): each open choice timed as two or three variants
      behind switches, on every machine, so the numbers decide; and time what the user waits for.
      The filters check (`--bench-layers`) times only how smoothly the window draws, not how long
      each filter's result takes to appear; a first try at timing that (30 Nov) gave impossible
      numbers (Patch-PCA's full result 0.003 s) and was undone: learn how results reach the screen
      first
- [ ] Test-only instructions for the other machines (the smaller-card Windows PC, the Ubuntu PC,
      the Mac), real files in the window; results into `../STEM_Viewer_testing/results/`; then the
      fixes in batches from one machine (Nick, 30 Nov)
- [ ] Interface pass (`docs/archive/interface_pass_2026-11-29.md`), left for Nick: one name for the
      filters' window-shape settings (needs the saved names mapped), a dozen naming choices, the
      Mac's delete key, and nine things to judge by looking
- [ ] Try in the window what the night review's fixes change
      (`docs/archive/full_review_2026-11-28_night.md`): a file hidden by the name filter
      (channels, Left and Right), Set scale on a 4D scan image, Rebuild from with centre of mass or
      SSB on screen, FFT measurements after Set scale, Strain's Maps and Bragg's Outputs on a large
      image with a fine lattice ("centre"), Undo after a Patch-PCA refit
- [ ] Audit of 26 Nov (`docs/archive/audit_2026-11-26.md`): choose what to fix. Nothing in the code
      was changed for it
- [ ] Noise2Void: try the view and the filter (`docs/viewer.md`, Noise2Void). Confirm or change
      the **Guess** points in `docs/n2v_plan.md`

## Build list from Nick's answers (28 Nov)

Nick answered the open decisions and the missing-features list on 28 Nov. In this order:

Research first, a short note for Nick before building
- [ ] Compare (two files) and several channels on screen (side by side and overlay), one design:
      `docs/compare_channels_design.md` (panes, linked pan and zoom, overlay, four open choices).
      Waiting for Nick; Compare is built after he has seen it

Filters
- [ ] Crop, bin and rotate in the filter list; filters above them work on the smaller image;
      comparisons and positions follow. The engine side is done (`Filter::output_info`,
      `apply_plane`, `layers::infos`, `tests/sizes.rs`). Where the window assumes the original's
      size (about 40 places, six would crash) and a way through:
      `docs/archive/crop_bin_rotate_window_2026-11-28.md`. Left, each step with tests: (2) the
      window drawing, measuring and FFT-ing the result at its own size, positions on the image
      below mapped through the layer; (3) Before/Residual/Split for a size-changing layer showing
      its input with the crop drawn on it; (4) saves at the result's size with its pixel size

Strain (GPA)
- [ ] GPA still to do: the main view in a diverging map for strain (now only in the Maps view);
      a choice for Nick, as the colour map would change by itself

Getting results out
- [ ] Figures for publication: panels, scale bars, a chosen size, colour bar, panel labels, fonts
      and line widths; PNG, TIFF, SVG/PDF
- [ ] Batch: the filter stack over a folder or chosen files, saved with a naming rule (last)

Noise2Void
- [ ] The three ways of working, each easy to follow, choosing sets of images and videos included:
      train on one image and apply to many; train on each image and apply to itself; train on a
      set and apply to it and others. Thousands of frames at a time must be fast
- [ ] Fast everywhere: training on the processor and on a Mac too (images up to 4096 px, mostly
      smaller)

Spectrum images
- [ ] The image in the main area, the spectrum in the bar under it; picks as in 4D (click a pixel,
      drag a rectangle, Sum); then EDS
- [ ] Files with several parts: a second list under the browser shows the file's channels,
      spectrum images and series, with thumbnails
- [ ] The energy table only when it fits in half the free memory, made smaller (running totals
      every few channels) and as fast as possible

Set aside (Nick, 28 Nov), kept for later
- Aligning and averaging series: no test data, and most series have something moving. Lining up a
  video's frames without averaging could come later
- Saved work between sessions (filters, lattices, measurements): it would need pruning and checks
  that the images still exist, could grow large, and would break as the program changes. An
  option to keep it in the settings folder if it comes back
- A node tree for filters: branching stacks, channels used as masks for others, mix sliders. A
  large rework; to think through as an optional advanced mode of the filter panel. Design:
  `docs/node_tree_design.md` (four steps, three choices for Nick)
- A column finder exact enough for column-based strain: GPA doesn't need one

Rules from Nick for this work: short labels, no explanations or caveats in the program; nothing
built without data or a reason to test it.

## Decisions for Nick

4D-STEM (`docs/4dstem_design.md`)
- [ ] The turn found from the centre of mass depends on the detector: on 094941, 48.6° and
      mirrored over a 40 px disc, 84.9° and not mirrored over the whole bright disc (the first
      detector the window gives). SSB uses it. Which is right? Nick: it should come from the
      metadata; the whole bright disc is probably right. Researched (build list): Nick to choose
      the automatic method. Also on the binning: held binned 4 x 4 (all a 24 GB Mac holds), the
      MIB gives 175.5° mirrored, and the Guess then a defocus of -1.0 nm (29 Nov, `ssb_check`)
- [ ] Which 4D filters are wanted (Bin, Crop, Centre, Hot pixels, Background, PCA denoising,
      Calibration were offered). Hot pixels, Centre patterns, Bin and Cross are built meanwhile
      (`docs/4dstem_design.md`, 4D filters)

Channels and spectrum images (`docs/spectrum_engine.md`)
- [ ] Several channels on screen: side by side, overlay, or both? Nick: both; needs thought, and
      probably the node tree later. Designed together with Compare (build list)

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
- [ ] Saving and exporting in general, and the keyboard shortcuts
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

- [ ] FFT mark and ruler colours must contrast on every image (Nick, 25 Nov)
- [ ] Display ideas from Nick: Log for images, a one-click contrast saturating 0.1 % at each end
- [ ] Tabs, split view, bottom panel and command palette from the layout design
- [ ] Later: docking panels (fixed places first, contents kept apart from where they sit); a key
      or button to see only the image

## Tools and filters (`docs/tool_views.md`)

- [ ] Bragg: the scripted window check has no steps for it yet
- [ ] Bragg: lattice labels on the image, labelling the reflections (spacings are in the list)
- [ ] Patch-PCA: flick through components one at a time with the eigen-template large
- [ ] Despike's marks of the pixels replaced, and Gaussian's ring on the FFT (both small)
- [ ] More options on filters that need them: list in `docs/tool_views.md`, What each filter lacks
- [ ] Better scan-line correction: only 24-36 % of the error removed on tight aligned lattices, and
      its effect is hard to judge. Shift needs a rework (Nick, 28 Nov: it doesn't work well on
      atomic images); off by default meanwhile
- [ ] Mains noise: test on a real line-synced image (0 of 593 local images); handle a harmonic that
      coincides with lattice rows; it assumes the fast scan runs along the rows
- [ ] Channel mix refuses channels of different sizes (it says so in its row)
- [ ] Non-local means runs but doesn't denoise well: improve or drop
- [ ] GPU versions of the filters where they are worth it (all run on the CPU now)

## Viewing and workflow

- [ ] Browse by metadata: sorting (filtering is done). Not by magnification (Nick: pixel size is
      better)

## Videos

- [ ] Test on 4k videos, and the 200- and 400-frame stacks in the Au on G folder (larger videos copy
      each frame to the GPU as it is shown, which may show at 4096 px)
- [ ] Contrast is fixed from the first finished frame
- [ ] Keep finished frames when a stack is changed back (a whole-video Patch-PCA run is lost too)
- [ ] Test the memory limit with a video too big for it, in the window
- [ ] Saving a video with Patch-PCA processes every frame, which can take a while
- [ ] Series over 2 GB (as float32) show only their first frames: very long ones would want
      streaming

## Files and saving

- [ ] TIFF not read yet: predictor, tiles or reversed bit order with 1 to 15 bits; 16-bit floats,
      64-bit integers, CMYK and YCbCr colour
- [ ] Saving with filters: all channels, not just one
- [ ] Saving the original without reading the whole file into memory
- [ ] Which metadata a saved `.hspy` must carry for HyperSpy and the Python app
- [ ] SER/EMI and MRC: check against reference readers
- [ ] Compressed files are decompressed whole each time they are opened (a thumbnail opens them
      once). Decompressing on several threads is set aside: 4 to 30 ms for the test files (a
      2048 px image 8 ms, a 9-frame series 30 ms), a few milliseconds for the work
- [ ] Online-only files can't be downloaded from the app
- [ ] Folder watching polls once a second rather than using the system's change notifications

## 4D-STEM (`docs/4dstem_design.md`)

- [ ] Leaving a 4D file throws away its detectors, results and optics settings (audit 26 Nov,
      usability second pass, 2)
- [ ] Full size on Linux (Windows done on the 9950X: the real-world check in
      `../STEM_Viewer_testing/` covers both)
- [ ] SSB with coma and higher aberrations, if wanted
- [ ] Later: raw MIB frames (`R64`), flyback frames, the WS2 4D files, ptychography results

## Spectrum images (`docs/spectrum_engine.md`)

- [ ] Automatic component count fails on real EELS (falls back to an unvalidated elbow)
- [ ] Randomized solver up to 11.5 % off on spectrum images

## Noise2Void (optional add-on; plan in `docs/n2v_plan.md`)

- [ ] By hand on the Mac: build with `LIBTORCH` set (`docs/mac_build.md`), then check the trainer
      uses the Mac's GPU (`crates/n2v_train/README.md`, "Mac") and the add-on download. Written,
      never built there: the trainer's C++ part, MPS, finding libraries through DYLD_LIBRARY_PATH
- Set aside: an add-on shared by every user of a computer, for people given the viewer (the
  viewer can't write to a system folder). People normally install it where they can write,
  and the install script covers the Ubuntu PC from its build folder
- [ ] One download per system for new users, holding the viewer and the trainer (and on Windows
      Microsoft's C++ runtime, which `scripts/build_share.ps1` puts beside the trainer)
- [ ] The NVIDIA add-on keeps every library in the package (4.4 GB); the trainer needs 3.6 GB of
      them. Keeping fewer is possible but untested on other cards
- [ ] Learning rate that doesn't rely on a known last step
- [ ] Judging free GPU memory on the Mac (the batch is never split there)
- [ ] Training speed on the Mac: PyTorch (MPS) against Burn's Metal route
      (`experiments/n2v_burn/README.md`)
- [ ] Why splitting a training batch hurts quality
- [ ] Later: step counts and denser blind-pixel grids
- [ ] Python n2v_stem misses GPU memory used by other programs on Windows (not changed)

## Code

Left from the code review of 23 Nov (`docs/archive/review_2026-11-23.md`) and the window audit
(`docs/archive/audit_2026-11-23_app.md`).
- [ ] Frames copied on the window's thread: with a slow filter not run on the whole video, while
      dragging a filter's slider, or moving frames while comparing (7 ms at 4096², measured).
      Moving it needs D3
- [ ] D1: one image view holding its image, view, stack and GPU state (started: an image pane is
      one thing, `app/src/pane.rs`)
- [ ] D2: split the large `App` into browser, image view, inspector, menus and tools, with one
      screen-to-image transform
- [ ] D3: one thread runtime with priority lanes, and one memory budget
- [ ] D4: slow filters own their panels, with throttled updates
- [ ] D5: a file format trait, so a new format doesn't touch several files
- [ ] Duplication: contrast, scale bars and units, reader layouts, grid and list code, FFT plans,
      three cancel types
- [ ] Bench and scripted modes behind a `dev-tools` feature, out of the shipped app
- [ ] Dead code: several small leftovers
- [ ] Tests to check for and add: reader layouts agree, viewer and saved calibration match, saved
      frame count, no files written by default, Mac and Linux checks

## Left from the reviews of 28 Nov

The first review's lists (`docs/archive/review_2026-11-28.md`, "Not fixed yet") and the second round's
notes (`docs/archive/review_2026-11-28/reaudit_*.md`) hold the detail, with file and line. What is
left, most important first:

Bugs and safety, set aside:
- [ ] Set aside (Nick, 29 Nov: leave): Noise2Void's Train after a run, Load model and Quit don't
      ask about a model not saved (`reaudit_workflow.md`, item 4)
- [ ] Set aside (Nick, 29 Nov: leave): Quit asks about nothing but a save: not training, an
      all-frames run or 4D results
- Set aside (Nick, 29 Nov): the folder watcher following the newest file: live acquisition work is
  for a later branch or program

Repetition and organisation (each note's "the rest" list): the 4D background-job plumbing (eight
near-identical blocks), every overlay drawn twice (screen and pictures), colouring written five
times, Velox metadata read in four copies, statistics and units tables in several places,
`App` with 103 fields.

## Speed on other computers, to choose what to optimise

Not tests (they pass or fail): timings, to find what is slow where. Each line names what to time,
on which kinds of computer, and what the answer decides. Run on: this PC (9950X, RTX 5090); the
other Windows PC; the Mac (Apple silicon, its own GPU); the Ubuntu PC (NVIDIA); and as a weak PC:
the same machines with `--threads 2` and `4`, the processor-only libtorch, and `--integrated` /
`--software` drawing. The kit in `../STEM_Viewer_testing/` (`speed_check.ps1` / `.sh`,
`n2v_speed.py`) does most of it; the rest is `--bench`, `--bench-layers` and the timing programs in
`crates/engine/examples/`. This PC's results in the kit are to be taken again (they are from
before the 28 Nov evening's speed changes).

- [ ] Browsing: the time to show the next image (`--bench`) for 1k, 4k and 16k EMD, DM4 and TIFF,
      from the file cache and from disk (`--uncached`), and thumbnails a second. Decides: whether
      reading in pieces or decoding in parallel pays (files item 7 of the review)
- [ ] Filters at 2048² and 4096² on 2, 4 and all threads (`layers_bench --threads N`). Decides
      which filters to work on next: Wiener / ABSF, the Gaussian local entropy, non-local means at
      large settings, Patch-PCA with large patches. The Mac and the 9950X are done
      (`docs/archive/mac_speed_2026-11-29.md`); the other machines to do
- [ ] The FFT pane and log-polar: time per new image and per drag of a filter's slider, on 2 and 4
      threads (not needed when nothing shows it: it is skipped then)
- [ ] 4D, the 17 GB 094941 scan and a 4 x 4 binned copy: open, hold, a detector drag step, a pick
      drag step on each pane, CoM, PCA and NMF (card and processor, 4 and all threads), SSB, Guess
      (`fourd_check`, `fourd_reduce_check`, `fourd_ui_costs`). Mac done
      (`docs/archive/mac_speed_2026-11-29.md`); 9950X in `docs/archive/sweep_2026-11-29.md`.
      Still for a 16 GB computer: which binning is held, and is there paging. Decides: f32 or f64
- [ ] The 2-D FFT on all threads with its thread limit at 4, 8, 16 and none (`fft_speed`,
      `STEM_FFT_THREADS`; in the kit's scripts), on the Mac and the Ubuntu PC. Decides: whether at
      most 8 threads, chosen on the 9950X, suits them. Mac (14 cores): 8 stays (10 is 10 to 15 %
      faster for the FFT alone, but the filters show no difference). Ubuntu PC to do
- [ ] 4D from a network share (`FOURD_HANDLES=1` on a local disk shows the same reading path):
      open and hold times. Decides: whether reading in larger blocks pays on a share
- [ ] Noise2Void: denoise 512² to 4096² and with Average flips, and one training step, on CUDA, the
      Mac's GPU, and the processor with 2, 4 and 8 threads (`n2v_speed.py`). Decides: float32, TF32
      or bfloat16; whether flips go as one batch; whether training on the processor is offered at all.
      The Mac has no libtorch yet (`docs/mac_build.md`, "The Noise2Void trainer"): Nick to install it
- [ ] Saving: 16-bit TIFF and compressed HSPY of a 4k image, a 16k image and a 100-frame series;
      peak memory as well as time (`export_check`). Decides: converting in blocks. Mac: 4k 0.14 to
      0.29 s, at most 380 MB; 16k 1 to 2 s, 16-bit TIFF peak 1.4 GB (with a Gaussian 3.4 GB);
      `.hspy` of 16k with a Gaussian 3.5 GB, the 100-frame series 0.9 GB. Still to do on a 16 GB
      computer
- [ ] Drawing: frame time at 4k zoomed out, video playback frames a second at 2k and 4k, with the
      card, `--integrated` and `--software`. Decides: whether the shader's averaging needs a
      cheaper path for weak graphics
- [ ] Start-up time from double-click to the first image, first launch and later. Decides: what
      to load later

## Platforms and sharing

- [ ] Ubuntu PC: run the checks in `docs/linux_build.md`
- [ ] Run the release workflow from the Actions tab on `review-2026-11-28` (a failing job's log
      names what was left)
- [ ] Real first launch and slower-PC test on another machine (a first launch with empty driver
      caches didn't finish in 70 s in an artificial test on Windows)
- [ ] Testers: unmanaged PCs or Teams screen share, as managed PCs block the unsigned program
- [ ] Code signing
- [ ] Set aside (Nick, 29 Nov: shelve): images held in memory in a smaller type than 32-bit
      float (perhaps float16, scaled), to halve what a 16-bit image takes
- [ ] The window's thread (`docs/archive/mac_speed_2026-11-29.md`): a 4D detector, iCoM or SSB
      result is sorted for its contrast on the window's thread (`fourd_show`: 1.7 ms at 256 x 256,
      4.7 ms at 512 x 512; to do in the seven workers that make the images; a radix sort is no
      faster than Rust's own sort); a 4096 px image not read ahead goes to the graphics card in
      one frame (64 MB, 7 ms on the Mac: `AT_ONCE_BYTES` at 32 MB would take two frames, or fill
      the buffer on the loader's thread)
- [ ] Mac trackpad (pinch to zoom, two fingers to pan): Nick to try how it feels
- [ ] Thread priority on the Mac and Linux (proposal): `background_priority` does nothing there.
      The Mac's "utility" class and Linux's `nice`, then judge in the window whether dragging stays
      smooth during 4D, Patch-PCA or a video
- [ ] Mac "Open with" and double-clicking files
- [ ] The share scripts (`scripts/build_share.ps1`, `build_mac.sh`, `build_linux.sh`) don't copy
      the notices next to the program
- [ ] Maybe: a web version for demos

## Housekeeping

- [ ] Project name, then rename `stem_browser` and the `browse_*` packages
- [ ] Licences of the Berkeley packages (only matters for porting code)

## Later or maybe

- [ ] Live mode: apply the stack to files as they are saved at the microscope; AutoScript later
- [ ] Two files together, as composite images (difference, sum, mixing), probably after each is
      processed. How it works in the window is open
- [ ] Column fitting (2-D Gaussians on the peaks). For strain it is set aside (build list): GPA
      doesn't need it
- [ ] DPC and iDPC from a segmented detector's own channel images (done for 4D data)
- [ ] Atom column finding: FFT-fed, with plane indexing and mouse feedback; may belong offline
- [ ] Colour map designer in OKLCH, and 2D colour maps
- [ ] Not wanted for now (Nick, 25 Nov): saving and reapplying filter stacks as recipes. Batch is
      on the build list (Getting results out); aligning series is set aside there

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
