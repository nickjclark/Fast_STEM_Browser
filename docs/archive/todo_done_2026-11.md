# Done up to 30 Nov 2026

The items done up to 30 Nov 2026, moved from `TODO.md`, under the headings they had there.

## Now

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
- [x] Full review, night of 28 Nov (`docs/archive/full_review_2026-11-28_night.md`): 44 findings.
      All 33 bugs fixed on 29 Nov, the three that could close the program first ("Fixed on 29
      Nov" there). Speed items done in the speed pass: 34 to 37, 41, 43 and 44; the others say why
      not
- [x] Review of the branch's changes, late on 28 Nov (`docs/archive/review_2026-11-28.md`, "Fourth
      round"): all ten fixed on 29 Nov
- [x] A test that failed at the 26 Nov commit too:
      `tool_plots::tests::clicking_a_component_image_gives_its_number` (egui: "Dropped
      TexturesDelta with 1 unapplied deltas"). The test now clears the textures egui hands back
      (28 Nov, on `review-2026-11-28`); the clicks it checks were right

## Build list from Nick's answers (28 Nov)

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

Getting results out
- [x] Tables as CSV: measurements, profiles, the radial profile, lattice spacings and angles
      (Save CSV… in the Measure panel, under the FFT, in Bragg's bar)

Noise2Void
- [x] A time estimate before Train, from earlier runs on that computer, updated while training
      (shown once the trainer is running: the first run of a session has none)
- [x] Offline computers: install the add-on from a downloaded file, or copy its folder; the
      manual's steps very short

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
- [x] 4D files show in the browser like any other, with the summed counts as the thumbnail (a few
      seconds each to make). Is that right? Nick: yes, at the lowest priority, with a 4D icon
      until made

Channels and spectrum images (`docs/spectrum_engine.md`)
- [x] Spectrum images: image in the main area and the spectrum in the settings bar, as proposed?
      Nick: yes, with a list of the file's parts under the browser
- [x] How much memory the energy table may use by default. Nick: only if it fits in half the free
      memory; make it smaller and the sums as fast as possible
- [x] PCA on raw EELS values or on counts. Nick: do what HyperSpy does; the offset taken off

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

## Files and saving

- [x] Read HyperSpy `.hspy`, images and series, checked against HyperSpy
- [x] Read TIFF, with Velox, Thermo Fisher and ImageJ metadata and pixels of 1 to 15 bits
- [x] Old "no unit" shown for stacks already in the saved-thumbnail cache: every thumbnail made
      again once (29 Nov)
- [x] Images above about 32,000 px per side get a shrunk copy of 8 x 8 or more, which every card
      takes (29 Nov)
- [x] The thumbnail cache is kept to 2 GB, least recently used going first (29 Nov)

## 4D-STEM (`docs/4dstem_design.md`)

- [x] Merlin MIB and HyperSpy/pyxem files, detectors, centre of mass, DPC and iDPC from four
      quadrants, PCA and NMF on the graphics card, SSB with Guess, 4D filters
- [x] Bug: a DPC, iDPC or SSB image couldn't be saved or exported (Save opened the MIB file as an
      EMD). Now saved from memory under its name, with the scan's pixel size (27 Nov)
- [x] Full size for every 4D tool when the scan doesn't fit (Nick, 29 Nov: no scratch file; binned
      while moving, full size if you wait): every frame packed in memory beside the binned copy
      (the 17 GB scan in 2.3 GB), each result made again from it a moment after things stop
- [x] Full size on the real 17 GB MIB, on the Mac (29 Nov, `docs/4dstem_design.md`)

## Spectrum images (`docs/spectrum_engine.md`)

- [x] Open Velox EELS spectrum images, with sums and energy windows, in the engine
- [x] Spectrum-image PCA connected to the file reader in the engine
- [x] Browser tiles marked EELS/EDS; Info lists the cubes

## Noise2Void (optional add-on; plan in `docs/n2v_plan.md`)

- [x] N2V view (train, live image, Stop, Continue, presets, models) and the Noise2Void filter.
      Plan and messages in `docs/n2v_plan.md`
- [x] A remembered filter stack keeps its Noise2Void model beside the settings file (29 Nov)
- [x] Add-on downloaded by the viewer from pytorch.org (NVIDIA, processor only, Mac), only the
      libraries kept; Settings › Noise2Void add-on with Remove. One trainer for both Windows
      packages, checked on this PC with each (27 Nov)
- [x] Ubuntu PC: trainer built with the CPU-only package and checked on the processor, including
      drive.py and the viewer's real-trainer test (27 Nov)
- [x] Ubuntu PC: the NVIDIA add-on and training on the card work (Nick, 27 Nov)
- [x] `THIRD_PARTY_NOTICES.md`: fonts and PyTorch added; each release download gets every Rust
      library's licence files added by `scripts/third_party.py`

## Left from the reviews of 28 Nov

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
- [x] The folder watcher no longer moves the selection to new files. Following the newest file is
      set aside (Nick, 29 Nov): live acquisition work is for a later branch or program
- [x] Patch-PCA and scan-line correction keep their last three results
- [x] One table of length units for every part of the viewer
- [x] HyperSpy files named `.hdf5` or `.h5` can be saved from, and Info shows them
- [x] The release workflow runs every test before packaging

## Speed on other computers, to choose what to optimise

- [x] Patch-PCA at 2048² with 25 px and 123 px patches, 2, 4 and all threads: f32 for the
      randomised fit built 28 Nov (10.3 to 2.5 s on 32 threads, `crates/pca/README.md`)

## Platforms and sharing

- [x] Mac build: reported fine by Nick, 2026-11-23
- [x] Linux build on the Ubuntu PC
- [x] Linux, Wayland: the window now has the app id `stem-viewer`, matching the menu entry
  (unchecked on screen)
- [x] Mac trackpad (Nick, 29 Nov: yes): a pinch zooms the image, the 4D panes, the FFT and
      log-polar, and two fingers pan, as in Preview; a mouse wheel still zooms
      (`pane::gesture`). For Nick to try: how it feels
- [x] Licence: `LICENSE` (GPL-3) and `THIRD_PARTY_NOTICES.md` are in the repository (checked
      28 Nov 2026)

## Housekeeping

- [x] Builds and programs in the visible folder `C:\STEM Viewer`, not AppData
- [x] The 3 GB of old N2V test results moved out of Dropbox, to
      `C:\STEM Viewer\old test results\n2v_burn_out` (delete when no longer wanted)

## Later or maybe

- [x] GPA strain maps: built 28 Nov 2026 as the Strain (GPA) filter, without column fitting

## 4D-STEM (closed while tidying, 30 Nov)

- [x] Full size on Windows (the 9950X, 30 Nov)
- [x] Full size: time on the 9950X (the SSE2 bit planes, and PCA's per-core sums, larger than an
      x86 core's cache); PCA's full-size passes (1.3 s each against 0.55 s to unpack). Done 30 Nov:
      the tests pass there; PCA and NMF at full size now run on the graphics card
