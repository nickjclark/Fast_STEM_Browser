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

- [ ] Review of 28 Nov (`docs/archive/review_2026-11-28.md`): its changes are on the branch
      `review-2026-11-28`. Test it on the Mac and the Ubuntu PC (`../STEM_Viewer_testing/`, outside
      git), try its four new checks in the window, then merge into `main`. Then choose what to fix
      from its list. Mac: tests and timings done 29 Nov, with four speed changes on the branch
      (`docs/archive/mac_speed_2026-11-29.md`, questions for Nick at its end); the window's checks
      are still to do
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
- [x] The Mac's speed changes checked on the 9950X, and a sweep for speed and repeated code, 29 Nov
      evening (`docs/archive/sweep_2026-11-29.md`): frames read on every core through several
      handles on Windows, kept work for the FFT filter, Wiener / ABSF and Bragg, 4D Centre and Bin
      in one pass, 42 built-in tests fewer. Overnight on 30 Nov, done from its "Found, not
      changed": compressed series read a frame at a time; the passes after holding a 4D scan;
      Strain, scan lines, Despike and local Wiener keeping their first half; and 4D files on
      Windows read through handles (the notes' "Overnight, 30 Nov"). Still to do: the window's
      smaller per-frame costs; one tick-mark helper (Nick's call: some axes would look different)
- [x] The 4D window at full size on the 9950X (`--bench-4d`, the 17 GB MIB binned 4 x 4), 30 Nov:
      ready to use 2.7-2.8 s from opening, SSB at full size 0.84-0.99 s, PCA and NMF 10.3 and 13.9 s; the table is in `docs/archive/sweep_2026-11-29.md`
- [x] Full-size 4D PCA and NMF on the graphics card, 30 Nov: packing the full-size frames had put
      them on the processor only (PCA 1.2 s became 10.3 s on this PC). Now PCA 3.5 s (the first,
      putting the frames on the card) and NMF 2.6 s in the window; any card size, the processor
      doing what doesn't fit; `docs/4dstem_design.md` ("Full-size PCA and NMF on the graphics card")
- [ ] Left from that: SSB at full size 1.3 s against 1.0 s once the full-size copy is on the card;
      turning blocks into columns on the card (0.5 s of 2.4); whether to put the frames on the card
      in the background after reading; a card-friendly packing, so a card holds whole scans (scoped
      there, first measure its size on the real scans)
- [ ] Test-only instructions for the other machines (the smaller-card Windows PC, the Ubuntu PC,
      the Mac), real files in the window; results into `../STEM_Viewer_testing/results/`; then the
      fixes in batches from one machine (Nick, 30 Nov)
- [ ] Interface pass, 29 Nov (`docs/archive/interface_pass_2026-11-29.md`): wording changed; left
      for Nick: one name for the filters' window-shape settings (needs the saved names mapped),
      a dozen naming choices, the Mac's delete key, and nine things to judge by looking
- [x] Full review, night of 28 Nov (`docs/archive/full_review_2026-11-28_night.md`): 44 findings.
      All 33 bugs fixed on 29 Nov, the three that could close the program first ("Fixed on 29
      Nov" there). Speed items done in the speed pass: 34 to 37, 41, 43 and 44; the others say why
      not
- [ ] Try in the window what the night review's fixes change: a file hidden by the name filter
      (channels, Left and Right), Set scale on a 4D scan image, Rebuild from with centre of mass or
      SSB on screen, FFT measurements after Set scale, Strain's Maps and Bragg's Outputs on a large
      image with a fine lattice ("centre"), Undo after a Patch-PCA refit
- [x] Review of the branch's changes, late on 28 Nov (`docs/archive/review_2026-11-28.md`, "Fourth
      round"): all ten fixed on 29 Nov
- [ ] Audit of 26 Nov (`docs/archive/audit_2026-11-26.md`): choose what to fix. Nothing in the code was
      changed for it
- [ ] Noise2Void: try the view and the filter (`docs/viewer.md`, Noise2Void). Confirm or change
      the **Guess** points in `docs/n2v_plan.md`
- [x] A test that failed at the 26 Nov commit too:
      `tool_plots::tests::clicking_a_component_image_gives_its_number` (egui: "Dropped
      TexturesDelta with 1 unapplied deltas"). The test now clears the textures egui hands back
      (28 Nov, on `review-2026-11-28`); the clicks it checks were right

## Build list from Nick's answers (28 Nov)

Nick answered the open decisions and the missing-features list on 28 Nov. In this order:

Research first, a short note for Nick before building
- [x] 4D turn: read it from the metadata (the file and the folder 094941 came from); Nick expects
      the whole bright disc to be right; working it out from the patterns only as the fallback,
      and the window says which was used
      Researched (`docs/archive/research_2026-11-28.md`, 1): not in the metadata; curl is too flat
      on 094941; SSB's lattice strength points to about 55 degrees mirrored (or 112 unmirrored),
      not the whole disc's 85. Nick to choose the automatic method
- [x] Noise2Void on files with several channels and on spectrum images: what Nick's Noise2Void
      code does
      Researched (same note, 2): n2v_stem uses one network with a channel per detector,
      statistics per channel and per image; nothing for spectrum images
- [x] The EELS offset (Velox stores zero counts at about 100) and count weighting: do what
      HyperSpy does, offset taken off before PCA
      Researched (same note, 3): the file's intensityScale and intensityOffset give counts (zero at
      a stored 100, checked); HyperSpy then weights. Nick to choose what happens below zero
- [ ] One design for Compare (two files) and several channels on screen (side by side and
      overlay); Compare is built after Nick has seen it. Written: `docs/compare_channels_design.md`
      (panes, linked pan and zoom, overlay, four open choices); waiting for Nick

Quick changes
- [x] Scan-line Shift off by default; it needs a rework (doesn't work well on atomic images)
- [x] Reverse stays, kept in step with the histogram handles (removed only if its room is needed)
- [x] The FFT's and residuals' colour maps remembered like the image's
- [x] The name filter hiding the shown file: its image and the title stay, the arrow keys go on
      from where it would be; no message
- [x] 4D thumbnails: a 4D icon until made; a faster way to make them for each file type. Made in
      one read instead of two (rough and full were the same 4096 patterns); 0.5-0.8 s a file here
      already. On a share it is the 4096 reads that cost: measure there (speed list)
- [x] A selected filter opens on the view that suits it

Speed (Nick: speed over exact match)
- [x] Noise2Void denoising in bfloat16 where the card supports it (RTX 30 and later): twice as
      fast. Also on the processor where it has bfloat16 arithmetic, and channels-last there:
      training 2.3x and denoising 2.2x faster on this PC (`crates/n2v_train/README.md`). To time
      on a processor without bfloat16 (speed list)
- [x] Patch-PCA's large-patch products in 32-bit, and split by result across cores: 34,759
      patches of 125 px took 10.3 s on 32 threads, now 2.5 s (`crates/pca/README.md`)
- [x] Wiener and ABSF bordered to a size the FFT does fast: an even one, the smooth part's
      spectrum worked out from the edges (2 FFTs a pass instead of 4), a finer transpose. 2048 px:
      167 to 96 ms; 4096 px: 471 to 314 ms

Filters
- [x] Wiener and ABSF as one radial Fourier filter, Amplitude (ABSF) or Power (Wiener), its other
      settings in the bottom bar: Wiener / ABSF, Method
- [x] A real-space Wiener filter (local mean and variance in a window) among the ordinary filters:
      Wiener (local), 29 ms at 2048 px
- [x] Patch-PCA: automatic size 0.8 nm where 1 nm would be over about 64 px; the size in pixels
      under the slider; the slider in the bottom bar, not the side panel. Its view still needs
      work (with Nick, in the filter pass)
- [x] Patch-PCA: a component left out stays out after a refit only if a new component matches it (cosine 0.9)
- [ ] Crop, bin and rotate in the filter list; filters above them work on the smaller image;
      comparisons and positions follow. Not built yet (28 Nov): every result is assumed the
      original's size in about 40 places in the window and in the engine, video and saves. Plan:
      (1) done 28 Nov: `Filter::output_info` (size and pixel size after it) and `apply_plane`;
      the engine, slow layers and frame-by-frame work give each layer its own input's size and
      pixel size (`layers::infos`), tested with a test-only bin (`tests/sizes.rs`); no region
      previews past a size change. Where the window assumes the original's size (about 40
      places, six would crash) and a way through: `docs/archive/crop_bin_rotate_window_2026-11-28.md`;
      (2) the window drawing, measuring and
      FFT-ing the result at its own size, positions on the image below mapped through the
      layer; (3) Before/Residual/Split for a size-changing layer showing its input with the crop
      drawn on it; (4) saves at the result's size with its pixel size. Each step with tests

Bragg
- [x] One filter with an Output choice (Lattice 1, Lattice 2, ..., the rest); its view shows each
      output; Save writes each. Built 28 Nov: Output, the Outputs view, and Each output in Save
      (one file per output: `name`, `name_lattice1`, ..., `name_rest`)
- [x] Rectangle and polygon apertures drawn on the FFT, built 28 Nov: **+ Box** (a drag draws
      one, moved by its centre, sized by its edges) and **+ Polygon** (clicks place its points,
      a click on the first or a double-click closes it, moved by its centre); Keep or Remove;
      soft edge
- [x] A fitted lattice sets Patch-PCA's Peak distance by default (unless set by hand)
- [x] Measuring offers the fitted lattice's spacings and angle
- [x] Keep filters: the lattice comes to the next image with the filter off until Fit; each
      image's spots and lattices kept until the viewer closes; Fit easier to find. Built 28 Nov: Fit in the
      accent colour while off, Fit all

FFT
- [x] Radial and angle profiles under the ordinary FFT in the main area, as log-polar has (Nick to
      look at on screen)
- [x] The FFT follows a playing video, never slowing it (low-priority threads, frames skipped;
      to watch on a slow computer)

Scale
- [x] Measure › Set scale: an FFT spot or Bragg lattice and its known spacing, a line of known
      length, or a typed pixel size; for this image or every image in the folder at the same
      magnification; saved files carry it. Built 28 Nov: from an FFT spot, a line,
      a typed size or a Bragg lattice
- [x] An image without a scale shows "Unknown scale" in the scale bar's place, in the contrast
      colour; clicking it opens Set scale

Undo
- [x] Undo and Redo (Ctrl+Z, Ctrl+Y) for filters, Bragg spots and lattices, measurements, crops
      and scales; each image keeps its history until the viewer closes (crops when they exist:
      they will be filters, so covered)

Strain (GPA)
- [x] From two spots of a Bragg lattice, against a reference area: strain along the two spot
      directions; or exx, eyy, exy and rotation (axes can be turned); or hydrostatic strain,
      maximum shear and rotation. Built 28 Nov as the Strain (GPA) filter, against the whole
      image (its median); tested on made-up lattices
- [x] GPA, built 28 Nov: Axes turns x and y; the Maps view with strain in a diverging map and
      shear in OKLCH (hue its direction, once round per 90 degrees, lightness its size) with a
      key; tried on a twisted WS2 bilayer (`examples/gpa_check.rs`): Mask 0.2 was swamped by
      noise, 0.08 to 0.1 showed the domain-wall network, so the default is now 0.1
- [x] GPA reference area: Reference, Whole image or an Area dragged on the image (28 Nov)
- [ ] GPA still to do: the main view in a diverging map for strain (now only in the Maps view);
      a choice for Nick, as the colour map would change by itself

Getting results out
- [x] Tables as CSV: measurements, profiles, the radial profile, lattice spacings and angles
      (Save CSV… in the Measure panel, under the FFT, in Bragg's bar)
- [ ] Figures for publication: panels, scale bars, a chosen size, colour bar, panel labels, fonts
      and line widths; PNG, TIFF, SVG/PDF
- [ ] Batch: the filter stack over a folder or chosen files, saved with a naming rule (last)

Noise2Void
- [ ] The three ways of working, each easy to follow, choosing sets of images and videos included:
      train on one image and apply to many; train on each image and apply to itself; train on a
      set and apply to it and others. Thousands of frames at a time must be fast
- [ ] Fast everywhere: training on the processor and on a Mac too (images up to 4096 px, mostly
      smaller)
- [x] A time estimate before Train, from earlier runs on that computer, updated while training
      (shown once the trainer is running: the first run of a session has none)
- [x] Offline computers: install the add-on from a downloaded file, or copy its folder; the
      manual's steps very short

Spectrum images
- [ ] The image in the main area, the spectrum in the bar under it; picks as in 4D (click a pixel,
      drag a rectangle, Sum)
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
  large rework; to think through as an optional advanced mode of the filter panel. Designed 28 Nov:
  `docs/node_tree_design.md` (four steps, three choices for Nick)
- A column finder exact enough for column-based strain: GPA doesn't need one

Rules from Nick for this work: short labels, no explanations or caveats in the program; nothing
built without data or a reason to test it.

## Decisions for Nick

Patch-PCA
- [x] The automatic patch size (1 nm, as in the Python app) gave 123 px on a 12 Mx image. Keep it?
      Nick: 0.8 nm for the largest (build list)
- [x] Components left out are kept by number when the layer runs again with new peak or patch
      settings, so "component 2" can be a different pattern. Should a new fit clear the list?
      Nick: probably, but tricky; kept only if a new component matches (build list)
- [x] Should the Peaks view open by itself while a peak setting is dragged? Yes (Nick): it does

Filters (tool pass)
- [x] Scan-line Shift is on by default and unreliable: on 14 real images with known errors it
      removed them on 6, did nothing on 3 and made 5 worse (`docs/timings.md`, on Nick's
      machines only). Off by default until reworked? Nick: yes (build list)
- [x] What Wiener and ABSF should be. Nick: one radial Fourier filter with Amplitude or Power, and
      a real-space Wiener as well (build list)
- [x] Crop, bin and rotate change the image size, so they can't be ordinary filters: a separate
      geometry step before the filter stack? Nick: in the list; filters above work on the
      smaller image (build list)
- [x] Should a selected filter open on the view that suits it (as Bragg opens on the FFT)? Nick:
      yes (build list)

Bragg (`docs/bragg_design.md`)
- [x] Splitting two lattices: a duplicated filter with Keep and Remove swapped (built), or one
      filter giving both images? Nick: one filter (build list); branching filters set aside
- [x] Aperture shapes: circles only, or also the rectangle and polygon tools on the FFT? Nick:
      rectangles and polygons too
- [x] Should a lattice found in Bragg be offered to other tools (Patch-PCA's peak distance,
      measuring)? Nick: as an option, and to set the default
- [x] Should a fitted lattice go with Keep filters when changing image? Nick: yes, with the
      filter off until Fit; spots remembered per image for the session

Display and FFT
- [x] Is Reverse still needed, now the min and max handles can be dragged past each other? Nick:
      keep it unless its room is needed
- [x] Should the FFT's and residuals' colour maps be remembered too, like the image's? Nick: yes
- [x] The FFT doesn't update during video playback, only when it stops. Should it? Nick: yes
- [x] Where the FFT's radial and angular profiles go in the window (the log-polar view has them
      in the main area now). Nick: under the ordinary FFT too
- [x] Pixel size from a known lattice spacing on the FFT. Nick: yes, in Measure, with a typed
      pixel size and "Unknown scale" until set

Browser
- [x] When the name filter hides the selected file, should its image stay on screen? Nick: yes,
      with no message

Noise2Void (`PLANNING.md`, Noise2Void and GPU)
- [x] Denoising in float32 (now), TF32 (1.2x faster, values change by up to 0.006) or bfloat16
      (1.9x, up to 0.37)? Nick: speed over exact match, bfloat16
- [x] Typical image sizes for N2V. Nick: up to 4096 px, mostly smaller; single images most often,
      thousands of frames for sets of videos; the processor and the Mac must be fast too
- [x] The libtorch download on first use: what happens offline. Nick: install from a file, or copy
      the folder

4D-STEM (`docs/4dstem_design.md`)
- [ ] The turn found from the centre of mass depends on the detector: on 094941, 48.6° and
      mirrored over a 40 px disc, 84.9° and not mirrored over the whole bright disc (the first
      detector the window gives). SSB uses it. Which is right? Nick: it should come from the
      metadata; the whole bright disc is probably right. Researched (build list): Nick to choose
      the automatic method. Also on the binning: held binned 4 x 4 (all a 24 GB Mac holds), the
      MIB gives 175.5° mirrored, and the Guess then a defocus of -1.0 nm (29 Nov, `ssb_check`)
- [x] 4D files show in the browser like any other, with the summed counts as the thumbnail (a few
      seconds each to make). Is that right? Nick: yes, at the lowest priority, with a 4D icon
      until made
- [ ] Which 4D filters are wanted (Bin, Crop, Centre, Hot pixels, Background, PCA denoising,
      Calibration were offered). Hot pixels, Centre patterns, Bin and Cross are built meanwhile
      (`docs/4dstem_design.md`, 4D filters)

Channels and spectrum images (`docs/spectrum_engine.md`)
- [ ] Several channels on screen: side by side, overlay, or both? Nick: both; needs thought, and
      probably the node tree later. Designed together with Compare (build list)
- [x] Spectrum images: image in the main area and the spectrum in the settings bar, as proposed?
      Nick: yes, with a list of the file's parts under the browser
- [x] How much memory the energy table may use by default. Nick: only if it fits in half the free
      memory; make it smaller and the sums as fast as possible
- [x] PCA on raw EELS values or on counts. Nick: do what HyperSpy does; the offset taken off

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
- [x] Wiener and ABSF remove too little noise, by an amount that depends on image size (25 % of the
      true noise level at 128 px, 88 % at 2048 px). Caused by the FFT edge fix; Nick: a bug from
      the padding. Fixed 28 Nov: the noise measured on the image is scaled to the bordered
      FFT's area; the same share now comes off at 128, 512 and 2048 px
- [ ] Bragg: the scripted window check has no steps for it yet
- [ ] Bragg: lattice labels on the image (spacings are in the list)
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

## Videos

- [ ] Test on 4k videos, and the 200- and 400-frame stacks in the Au on G folder (larger videos copy
      each frame to the GPU as it is shown, which may show at 4096 px)
- [ ] Contrast is fixed from the first finished frame
- [ ] Keep finished frames when a stack is changed back (a whole-video Patch-PCA run is lost too)
- [ ] Test the memory limit with a video too big for it, in the window
- [ ] Saving a video with Patch-PCA processes every frame, which can take a while
- [ ] Series over 2 GB (as float32) show only their first frames: very long ones would want
      streaming. A series now opens on its first frame and the rest follows with a count (29 Nov)

## Files and saving

- [x] Read HyperSpy `.hspy`, images and series, checked against HyperSpy
- [x] Read TIFF, with Velox, Thermo Fisher and ImageJ metadata and pixels of 1 to 15 bits
- [ ] TIFF not read yet: predictor, tiles or reversed bit order with 1 to 15 bits; 16-bit floats,
      64-bit integers, CMYK and YCbCr colour
- [ ] Saving with filters: all channels, not just one
- [ ] Saving the original without reading the whole file into memory
- [ ] Which metadata a saved `.hspy` must carry for HyperSpy and the Python app
- [x] Old "no unit" shown for stacks already in the saved-thumbnail cache: every thumbnail made
      again once (29 Nov)
- [ ] SER/EMI and MRC: check against reference readers
- [ ] Compressed files are decompressed whole each time they are opened (a thumbnail now opens
      them once, not twice: 28 Nov). Measured 28 Nov: 4 to 30 ms for the test files (a 2048 px
      image 8 ms, a 9-frame series 30 ms), so decompressing on several threads is set aside: a few
      milliseconds for the work
- [x] Images above about 32,000 px per side get a shrunk copy of 8 x 8 or more, which every card
      takes (29 Nov)
- [x] The thumbnail cache is kept to 2 GB, least recently used going first (29 Nov)
- [ ] Online-only files can't be downloaded from the app
- [ ] Folder watching polls once a second rather than using the system's change notifications

## 4D-STEM (`docs/4dstem_design.md`)

- [x] Merlin MIB and HyperSpy/pyxem files, detectors, centre of mass, DPC and iDPC from four
      quadrants, PCA and NMF on the graphics card, SSB with Guess, 4D filters
- [x] Bug: a DPC, iDPC or SSB image couldn't be saved or exported (Save opened the MIB file as an
      EMD). Now saved from memory under its name, with the scan's pixel size (27 Nov)
- [ ] Leaving a 4D file throws away its detectors, results and optics settings (audit 26 Nov,
      usability second pass, 2)
- [x] Full size for every 4D tool when the scan doesn't fit (Nick, 29 Nov: no scratch file; binned
      while moving, full size if you wait): every frame packed in memory beside the binned copy
      (the 17 GB scan in 2.3 GB), each result made again from it a moment after things stop
- [x] Full size on the real 17 GB MIB, on the Mac (29 Nov, `docs/4dstem_design.md`)
- [ ] Full size on Windows and on Linux
- [ ] Full size: time on the 9950X (the SSE2 bit planes, and PCA's per-core sums, larger than an
      x86 core's cache); PCA's full-size passes (1.3 s each against 0.55 s to unpack)
- [ ] SSB with coma and higher aberrations, if wanted
- [ ] Later: raw MIB frames (`R64`), flyback frames, the WS2 4D files, ptychography results

## Spectrum images (`docs/spectrum_engine.md`)

- [x] Open Velox EELS spectrum images, with sums and energy windows, in the engine
- [x] Spectrum-image PCA connected to the file reader in the engine
- [x] Browser tiles marked EELS/EDS; Info lists the cubes
- [ ] Show spectrum images on screen, then EDS
- [ ] Several channels on screen at once (side by side and overlay): designed with Compare
      (build list, `docs/compare_channels_design.md`)
- [ ] Automatic component count fails on real EELS (falls back to an unvalidated elbow)
- [ ] Randomized solver up to 11.5 % off on spectrum images

## Noise2Void (optional add-on; plan in `docs/n2v_plan.md`)

- [x] N2V view (train, live image, Stop, Continue, presets, models) and the Noise2Void filter.
      Plan and messages in `docs/n2v_plan.md`
- [x] A remembered filter stack keeps its Noise2Void model beside the settings file (29 Nov)
- [x] Add-on downloaded by the viewer from pytorch.org (NVIDIA, processor only, Mac), only the
      libraries kept; Settings › Noise2Void add-on with Remove. One trainer for both Windows
      packages, checked on this PC with each (27 Nov)
- [ ] By hand on the Mac: build with `LIBTORCH` set (`docs/mac_build.md`), then check the trainer
      uses the Mac's GPU (`crates/n2v_train/README.md`, "Mac") and the add-on download. Written,
      never built there: the trainer's C++ part, MPS, finding libraries through DYLD_LIBRARY_PATH
- [x] Ubuntu PC: trainer built with the CPU-only package and checked on the processor, including
      drive.py and the viewer's real-trainer test (27 Nov)
- [x] Ubuntu PC: the NVIDIA add-on and training on the card work (Nick, 27 Nov)
- Set aside: an add-on shared by every user of a computer, for people given the viewer (the
  viewer can't write to a system folder). People normally install it where they can write,
  and the install script covers the Ubuntu PC from its build folder
- [x] `THIRD_PARTY_NOTICES.md`: fonts and PyTorch added; each release download gets every Rust
      library's licence files added by `scripts/third_party.py`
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

Freezes and progress (`reaudit_freezes_progress.md`), all done on 29 Nov:
- [x] A large image is copied to the card shrunk copy first, the rest in slices
- [x] A series opens on its first frame; the rest is read in pieces with a count ("reading 120 of
      800"), and given up once it isn't wanted
- [x] Measurements, the 4 x 4 shrunk copy, iCoM/iDPC and Noise2Void's whole pictures are worked
      out off the window's thread
- [x] 4D progress: reading moves frame by frame and says when it bins; SSB and PCA bars move;
      failures show under the image
- [x] Slow filters show their stage, how far and the time left; a filter that reports nothing
      moves the bar on from its last time at that size
- [x] Moving to another folder clears the old folder's files at once
- [x] Peaks and Component maps zoomed out are painted as one picture

Bugs and safety, done on 29 Nov unless set aside:
- [x] On a Mac the 4D hold is sized from free memory (`vm_stat`)
- [ ] Set aside (Nick, 29 Nov: leave): Noise2Void's Train after a run, Load model and Quit don't
      ask about a model not saved (`reaudit_workflow.md`, item 4)
- [ ] Set aside (Nick, 29 Nov: leave): Quit asks about nothing but a save: not training, an
      all-frames run or 4D results
- [x] The folder watcher no longer moves the selection to new files. Following the newest file is
      set aside (Nick, 29 Nov): live acquisition work is for a later branch or program
- [x] Patch-PCA and scan-line correction keep their last three results
- [x] One table of length units for every part of the viewer
- [x] HyperSpy files named `.hdf5` or `.h5` can be saved from, and Info shows them
- [x] The release workflow runs every test before packaging

Repetition and organisation (each note's "the rest" list): the 4D background-job plumbing (eight
near-identical blocks), every overlay drawn twice (screen and pictures), colouring written five
times, Velox metadata read in four copies, statistics and units tables in several places,
`App` with 103 fields.

## Speed on other computers, to choose what to optimise

Not tests (they pass or fail): timings, to find what is slow where. Each line names what to time,
on which kinds of computer, and what the answer decides. Run on: this PC (9950X, RTX 5090, done
28 Nov, `docs/archive/review_2026-11-28.md`); the other Windows PC; the Mac (Apple silicon, its own
GPU); the Ubuntu PC (NVIDIA); and as a weak PC: the same machines with `--threads 2` and `4`, the
processor-only libtorch, and `--integrated` / `--software` drawing. The kit in
`../STEM_Viewer_testing/` (`speed_check.ps1` / `.sh`, `n2v_speed.py`) does most of it; the rest is
`--bench`, `--bench-layers` and the timing programs in `crates/engine/examples/`. This PC's
results in the kit should be taken again after the 28 Nov evening's speed changes.

- [ ] Browsing: the time to show the next image (`--bench`) for 1k, 4k and 16k EMD, DM4 and TIFF,
      from the file cache and from disk (`--uncached`), and thumbnails a second. Decides: whether
      reading in pieces or decoding in parallel pays (files item 7 of the review)
- [ ] Filters at 2048² and 4096² on 2, 4 and all threads (`layers_bench --threads N`). Decides
      which filters to work on next: Wiener / ABSF (2048², Ryzen 9 9950X, 28 Nov 2026: 76 ms on
      32 threads, 144 ms on 2), the Gaussian local entropy, non-local means at large settings,
      Patch-PCA with large patches. Mac (M4 Pro, 29 Nov): as fast as the 9950X or faster for
      nearly every filter (Wiener / ABSF 53 ms at 2048², 118 ms at 4096²; Patch-PCA on Auto
      1.1 s at 4096²); the Gaussian local entropy made 1.6 to 1.8 times faster everywhere (4096²,
      window 9: 739 to 415 ms) and the median's bit select without BMI2 (a circle of radius 5,
      about 25 %); non-local means with large patches 1.6 times faster everywhere (patch 11,
      search 31, 2048²: 2.8 to 1.7 s; 4096² with the Mac busy, 8.2 to 5.2 s). Second round the
      same afternoon (`docs/archive/mac_speed_2026-11-29.md`): median 1.3 to 2.7 times faster,
      non-local means about the same once corrected (a review found its running sum wrong below bright pixels), Mains 1.4 to 1.8, Wiener / ABSF 1.1, all the same output. Nick chose all
      three (evening): Wiener / ABSF's border at the quickest FFT size (2304 for 2048 px, changes
      the edges), keeping what Strength doesn't change (a slider move about 2 times, up to a little
      over 4096 px), non-local means' 256 px tiles. Timed on the 9950X the same night
      (`docs/archive/mac_speed_2026-11-29.md`): 256 px tiles faster there too; the border sizes
      have their own rule on x86, where 4096 is not quick; the kept part now kept for two
      images, as the reduced preview pushed out the full image's (a move at 4096 px 213 to 95 ms)
- [ ] The FFT pane and log-polar: time per new image and per drag of a filter's slider, on 2 and 4
      threads. (Skipped when nothing shows it since 28 Nov: no measurement needed for that)
- [ ] 4D, the 17 GB 094941 scan and a 4 x 4 binned copy: open, hold, a detector drag step, a pick
      drag step on each pane, CoM, PCA and NMF (card and processor, 4 and all threads), SSB, Guess
      (`fourd_check`, `fourd_reduce_check`, `fourd_ui_costs`). Mac done 29 Nov
      (`docs/archive/mac_speed_2026-11-29.md`): 24 GB holds it binned 4 x 4 (2 x 2 forced, macOS
      compressed half of it: a pattern 87 ms); the products through faer, 2 to 3 times faster
      without AVX2; the Mac's graphics not used when the copy doesn't fit, which there it never
      does. Still for a 16 GB computer: which binning is held, and is there paging. Decides: f32
      or f64. faer's product beats the AVX2 blocks on the 9950X too (29 Nov: full size PCA 6.7 to
      4.7 s, NMF 9.1 to 6.7 s), so they were removed. AVX2 products done 28 Nov: processor-only
      PCA at full size 15.3 to 6.7 s, NMF 19.0 to 9.1 s on the 9950X; the turn with least curl in
      under 1 ms instead of 70
- [ ] The 2-D FFT on all threads with its thread limit at 4, 8, 16 and none (`fft_speed`,
      `STEM_FFT_THREADS`; in the kit's scripts), on the Mac and the Ubuntu PC. Decides: whether at
      most 8 threads, chosen on the 9950X, suits them. Mac (14 cores): 10 is 10 to 15 % faster
      than 8 for the FFT alone, but the filters show no difference, so 8 stays. Ubuntu PC to do
- [ ] 4D from a network share (`FOURD_HANDLES=1` on a local disk shows the same reading path):
      open and hold times. Decides: whether reading in larger blocks pays on a share
- [ ] Noise2Void: denoise 512² to 4096² and with Average flips, and one training step, on CUDA, the
      Mac's GPU, and the processor with 2, 4 and 8 threads (`n2v_speed.py`). Decides: float32, TF32
      or bfloat16; whether flips go as one batch; whether training on the processor is offered at all.
      The Mac has no libtorch yet (`docs/mac_build.md`, "The Noise2Void trainer"): Nick to install it
- [x] Patch-PCA at 2048² with 25 px and 123 px patches, 2, 4 and all threads: f32 for the
      randomised fit built 28 Nov (10.3 to 2.5 s on 32 threads, `crates/pca/README.md`)
- [ ] Saving: 16-bit TIFF and compressed HSPY of a 4k image, a 16k image and a 100-frame series;
      peak memory as well as time. Decides: converting in blocks (16k float to 16-bit TIFF needs
      about 3.5 GB extra now, estimate). Mac, 29 Nov (`export_check`): 4k 0.14 to 0.29 s, at most
      380 MB; 16k 1 to 2 s, and TIFF now written in bands of rows (16-bit peak 3.8 to 1.4 GB, with a
      Gaussian 6.2 to 3.4 GB; the same files); `.hspy` of 16k with a Gaussian peaks at 3.5 GB, the
      100-frame series at 0.9 GB. Still to do on a 16 GB computer
- [ ] Drawing: frame time at 4k zoomed out, video playback frames a second at 2k and 4k, with the
      card, `--integrated` and `--software`. Decides: whether the shader's averaging needs a
      cheaper path for weak graphics
- [ ] Start-up time from double-click to the first image, first launch and later. Decides: what
      to load later

## Platforms and sharing

- [x] Mac build: reported fine by Nick, 2026-11-23
- [x] Linux build on the Ubuntu PC
- [ ] Ubuntu PC: run the checks in `docs/linux_build.md`
- [x] Linux, Wayland: the window now has the app id `stem-viewer`, matching the menu entry
  (unchecked on screen)
- [ ] Run the release workflow from the Actions tab on `review-2026-11-28`: the share scripts'
      check was fixed on 28 Nov, and a failing job's log now names what was left
- [ ] Real first launch and slower-PC test on another machine (a first launch with empty driver
      caches didn't finish in 70 s in an artificial test on Windows)
- [ ] Testers: unmanaged PCs or Teams screen share, as managed PCs block the unsigned program
- [ ] Code signing
- [ ] Set aside (Nick, 29 Nov: shelve): images held in memory in a smaller type than 32-bit
      float (perhaps float16, scaled), to halve what a 16-bit image takes
- [ ] The window's thread, from the 29 Nov window review (`docs/archive/mac_speed_2026-11-29.md`):
      a 4D detector, iCoM or SSB result is sorted for its contrast on the window's thread
      (`fourd_show`: 1.7 ms at 256 x 256, 4.7 ms at 512 x 512; to do in the seven workers that
      make the images); a 4096 px image not read ahead goes to the graphics card in one frame
      (64 MB, 7 ms on the Mac: `AT_ONCE_BYTES` at 32 MB would take two frames, or fill the
      buffer on the loader's thread). A radix sort for the first was tried: no faster than
      Rust's own sort
- [x] Mac trackpad (Nick, 29 Nov: yes): a pinch zooms the image, the 4D panes, the FFT and
      log-polar, and two fingers pan, as in Preview; a mouse wheel still zooms
      (`pane::gesture`). For Nick to try: how it feels
- [ ] Thread priority on the Mac and Linux (proposal, 29 Nov): `background_priority` does nothing
      there. The Mac's "utility" class and Linux's `nice`, then judge in the window whether
      dragging stays smooth during 4D, Patch-PCA or a video
- [ ] Mac "Open with" and double-clicking files
- [x] Licence: `LICENSE` (GPL-3) and `THIRD_PARTY_NOTICES.md` are in the repository (checked
      28 Nov 2026)
- [ ] The share scripts (`scripts/build_share.ps1`, `build_mac.sh`, `build_linux.sh`) don't copy
      the notices next to the program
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
- [ ] Column fitting (2-D Gaussians on the peaks): not yet. For strain it is set aside (build list,
      28 Nov 2026): GPA doesn't need it
- [x] GPA strain maps: built 28 Nov 2026 as the Strain (GPA) filter, without column fitting
- [ ] DPC and iDPC from a segmented detector's own channel images (done for 4D data)
- [ ] Atom column finding: FFT-fed, with plane indexing and mouse feedback; may belong offline
- [ ] Colour map designer in OKLCH, and 2D colour maps
- [ ] Not wanted for now (Nick, 25 Nov): series align and average; saving and reapplying filter
      stacks as recipes; output of a chosen subset of images with a stack (batch). Superseded 28 Nov
      2026: batch is on the build list (Getting results out), and aligning series is set aside
      there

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
