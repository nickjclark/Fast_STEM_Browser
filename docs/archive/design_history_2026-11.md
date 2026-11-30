# Design history, November 2026

Dated notes moved from the design docs on 30 Nov 2026: narrative, earlier versions and plans since built or overtaken. Each section is from one file; the text is as it was there, with the line numbers it had (its headings moved down three levels). The current design is in the file named.

## From PLANNING.md

### Opening lines (lines 3-5)

Started 2026-11-20, from a discussion in the Patch_PCA_denoise project.
Options that were set aside are kept here (marked "set aside") in case the
test results send us back to them.

### Scope, as first written (lines 30-40)

##### Scope

- First version: loading, viewing and the GUI (images: EMD, DM3/DM4), plus
  saving `.hspy` and export options.
- Spectrum images (EELS, EDS): in scope, but later.
- SER/EMI: none in Nick's files; add when someone sends one.
- 4D-STEM (MIB and HDF5): in scope from 25 Nov 2026, speed first. See `docs/4dstem_design.md`.
- Noise2Void: everything in `../n2v_options` except the Swin-UNet
  (Noise2Void, structN2V, DecoNoising, automatic memory handling). The
  network options are small changes; the hard parts are GPU memory
  handling and running on every platform.

### Approach: the experiments as planned (lines 42-75)

##### Approach: test the roadblocks first

Several parts could turn out to be impossible or too slow in Rust (the
biggest being replacing PyTorch). Before building the app, run a short
throwaway experiment on each risky part, with a clear pass/fail. Order by
risk:

1. **Noise2Void in Burn.** Port the depth-3, 32-channel U-Net and the N2V
   masking; train on one real image.
   - Run on: the Windows PC (RTX 4080 SUPER) with both Burn's CUDA and
     wgpu routes, the Ubuntu PC, the Mac (wgpu/Metal), and the CPU.
   - Pass: ms per step within an agreed factor of PyTorch (PyTorch: about
     60 ms bfloat16, 86 ms TF32, batch 16, crop 256; see
     `../n2v_options/notes/docs/hardware.md`), and denoised output close to
     the PyTorch result on the same image.
   - Also find out: whether free GPU memory can be read on each route (the
     automatic batch splitting needs it), what happens when memory runs out
     (error or slowdown), which precisions work on each route (bfloat16,
     float16, float32), and what an NVIDIA machine needs installed for the
     CUDA route (see "Noise2Void and GPU").
2. **HDF5 read and write.** With `hdf5-pure`: read the sample EMD and
   `.hspy` files, write a `.hspy`, and open it in HyperSpy.
   - Pass: pixel data, calibration and metadata match h5py/HyperSpy, and
     HyperSpy opens the written file with the right calibration.
3. **GUI look.** Build the same small mock-up in iced and egui (Slint
   optional): an image with a colour map and scale bar, an FFT, a line
   plot, a side panel with sliders.
   - Pass: Nick judges the screenshots.
4. **Packaging.** One app file built for Windows, Mac and Linux, started on
   a machine with nothing installed.

Machines available for testing: Windows PC (RTX 4080 SUPER, 16 GB) and
Ubuntu PC (NVIDIA), and Apple Silicon Macs (M2/M4). So the Mac route is
wgpu on Metal; CUDA is tested on the two PCs.

### Experiment 1: the first upsampling workaround (lines 85-87)

- Burn 0.22.1 cannot train through bilinear upsampling on its GPU
  backends (no backward pass). Worked around by building the 2x upsampling
  from slices, with the same arithmetic.

### Experiment 1: the upsampling fix (lines 111-115)

  Forward passes (applying a trained model) are as fast as PyTorch. The
  backward pass (training only) is 2-5x slower on every layer type: this
  is Burn's own GPU code, not ours, so it needs a better Burn release. The
  upsampling is now a fixed-weight transposed convolution (same numbers as
  bilinear to 1e-7), which fixed the forward pass.

### Experiment 1: the reading before the trainer was built (lines 214-222)

Current reading: train with tch-rs (libtorch).
libtorch is too big to put in the app file, so it would be downloaded on
first use of Noise2Void training, into a user folder, by the app itself:
users install nothing by hand. Cleanest shape: the training code in a
small separate helper program linked to libtorch, which the main app
starts, so the main app still runs (and opens files, denoises with
patch-PCA) without libtorch present. Rerun the Burn
experiment on new Burn releases; if its backward pass catches up, it
could replace libtorch.

### GPU acceleration: the add-on offer and Settings pane, as planned (lines 250-254)

- N2V training is the one optional add-on. The first time someone starts
  it, the app says what their machine needs and how big the download is,
  and offers to download it or use the CPU.
- A Settings pane shows the GPU found, what is in use, and the add-on's
  state, with buttons to install or remove it.

### Experiment 3: verdict and next steps (lines 293-301)

- Nick's verdict: both look janky, and they lack the file browser and the
  rest of a real layout. Neither toolkit chosen yet. The mock-ups used
  default themes and no layout design, so the next step is to design the
  layout first, then build one styled mock-up of it.
- Layout design: `experiments/layout/DESIGN.md` (VS Code-style regions,
  where each Python-app feature goes, workflows, shortcuts, how tools plug
  in, speed rules with time targets, open choices for Nick) and a
  clickable mock-up, `experiments/layout/mockup.html` (opens in a web
  browser, fake images). For Nick to judge before any toolkit work.

### Browser speed: the recommended design (lines 326-330)

- Recommended design: list one folder at a time; show the rough thumbnail
  at once, then the full-quality one, working on the visible files first;
  save thumbnails keyed by path, size and modified time; show Dropbox
  online-only files with a cloud mark and never open them unasked; watch
  the folder for new files (wait until a file stops growing).

### Browser prototype: gaps and plans (lines 400-405)

- Gaps: no tabs, split view, bottom panel or command palette yet (waiting
  for Nick's view of the look). The look is Nick's to judge.
- Later, in a Settings pane (Nick's request, not needed yet): saving
  thumbnails to disk as an option, off by default; choosing where they are
  saved, moving the existing files there; a button to empty the saved
  thumbnails.

### Browser prototype: the file browser as planned (lines 412-418)

- File browser to build: the operating system's own dialog for Open Folder
  and Open File, plus drag and drop; Back, Forward and Up, a clickable
  path, and subfolders in the grid for moving around. With no arguments it
  starts empty with an "Open folder" button. Recent folders only when the
  user turns on "Remember my folders and settings", as they need saving.
  Set aside: our own Places list and favourites (Nick: use the system's
  dialog).

### Filter layers: Wiener and ABSF answer (lines 441-443)

- ABSF and Wiener use our own definitions, checked only against our own
  numpy versions. Answered 28 Nov 2026 (Nick): one filter, Wiener / ABSF,
  with a Method setting, and a real-space Wiener (local) as well.

### Filter layers: Nick's first test and the second round (lines 451-471)

- Nick's first test: very good and fast; likes the layers. To do: test on
  a slower PC; more options on many filters, including window shapes; one
  very clear Gaussian/DoG/radial FFT filter; filters also listed in the
  Filters menu; non-local means runs but doesn't
  denoise well. Scan-line correction is hard to judge and doesn't help
  with the strong 50 Hz noise on `HAADF_15MX_0042.dm4`.
- That 50 Hz noise is a sideways wobble locked to the mains. The scan
  timing in the file (3 us dwell, 600 us flyback, line sync off) predicts
  it at 0.3556 cycles per line; measured 0.3558. The scan-line layer gives
  each line one shift, but this wobble changes along the line (about 0.6
  of a mains cycle per line). A test correction using the timing, in
  Python on this one image, cut the 50 Hz line wobble from 0.98 to 0.20 px
  and raised the share of FFT power in the strongest peaks by 14.6%.
  Sideways only.
- Second round, now in the viewer: the Filters menu; one clear FFT
  filter with a live plot; window shapes and more options; a Mains noise
  layer; a thread limit for imitating slower PCs. On that image the layer
  takes the 50 Hz wobble from 0.98 to 0.13 px and raises the FFT peak
  share by 20.6%. The 150 Hz part is real (9.8 pm, tracking 3x the mains);
  no vertical part was found. Line sync is tested on synthetic images only,
  and the layer refuses a harmonic that coincides with lattice rows.

### Noise2Void and GPU, as first written (lines 621-683)

##### Noise2Void and GPU

Built 27 Nov 2026; the plan and the trainer's messages: `docs/n2v_plan.md`.

- Requirement: fast training. The best results so far come from retraining
  on every image, so per-image training time is what matters.
- Requirement: for single-image denoising (the main use), the user sees the
  denoised image update every iteration and stops when it looks good
  enough. To work out: denoising only the visible part each step to keep
  this cheap, and a learning rate that doesn't rely on a known last step.
- Requirement: N2V is an optional extra on top of the app. It must work for
  users with nothing set up, and for users without a GPU.
- This project doesn't tune N2V settings: it only needs to run them fast.
  Runtime tests use very few steps, so nobody waits minutes.
- Current code is PyTorch (`../n2v_options`, about 3,200 lines). This is the
  hardest part of the port.

What PyTorch currently does that the Rust version must cover:

- Choosing the device (CUDA, then Apple MPS, then CPU).
- Shipping NVIDIA's libraries (why a PyTorch install is ~2 GB), including
  cuDNN's hand-tuned convolutions. Burn writes its own GPU code, so it may
  be slower; experiment 1 measures this.
- Reporting free GPU memory: the automatic batch splitting relies on it.
  If a route can't report it, the per-pixel memory figures already
  measured (932 and 1,892 bytes per pixel when denoising) could stand in.
- Mixed precision (bfloat16): likely on Burn's CUDA route; probably only
  float32/float16 on wgpu.
- The Windows slowdown when GPU memory spills into system memory is NVIDIA
  driver behaviour under CUDA; wgpu (DirectX/Vulkan) may behave
  differently.

Options:

1. Burn (was preferred; set aside after experiment 1: 3x too slow for
   training on CUDA, 11x on wgpu): pure Rust, supports training,
   runs on CUDA or wgpu.
   wgpu uses any GPU (NVIDIA, AMD, Intel, Apple Metal); CUDA doesn't exist
   on Macs, so this is the only GPU route for Mac users. Rewrite the N2V
   U-Net in Burn; it can import PyTorch weights for checking. Downsides:
   young, API changes, no published training benchmarks against PyTorch
   found (measure in experiment 1).
2. Candle (Hugging Face): pure Rust, CUDA, NVIDIA-focused, weaker training
   support.
3. tch-rs (Rust bindings to libtorch): closest to the existing code, but
   ships ~4 GB of libraries (CUDA build) and is tied to one libtorch
   version per tch release. Now the lead option for training: it passed
   experiment 1 at PyTorch speed. Plan: download libtorch on first use.
4. ONNX Runtime: applying models only, no training; another C++ library.
   Set aside, since training is needed.
5. Stopgap: the Rust app runs the existing Python N2V code as a separate
   program (as `../n2v_options` already does for remote training over
   SSH). Only useful on machines with Python and PyTorch installed.

- CUDA packaging: the Rust CUDA crates load CUDA at runtime, so one app
  file can use an NVIDIA GPU when there is one and fall back otherwise.
  To check: Burn's CUDA route likely compiles GPU code while running using
  NVIDIA's NVRTC library, which ships with the CUDA toolkit, not the
  driver. If so, either ship NVRTC with the app or use wgpu on NVIDIA too.
- Patch-PCA GPU path (CuPy today): answered. It is matrix multiplies plus
  QR and a small SVD (randomized SVD, `core.py` `_randomized_svd`), no GPU
  SVD solver needed. Start CPU-only with faer, measure, and add a GPU path
  only if needed.

### Build order, as first written (lines 738-755)

##### Build order

1. The four experiments above. Done on Windows; Mac and Linux still to run.
2. Thin end-to-end version: open an EMD or DM file, show it with correct
   calibration, pan and zoom, FFT, save `.hspy`, packaged as one app file.
   Done on Windows.
3. Port the core maths (patch-PCA, peak finding, FFT tools), tested against
   the Python version. Patch-PCA, peak finding and FFT filters are in.
4. Rest of the GUI. In progress: see `TODO.md`.
5. Noise2Void (route chosen by experiment 1).
6. Spectrum images (EELS, then EDS).

Set aside: making the Rust core callable from Python, so the existing GUI
could switch over bit by bit. It would give the Python app a compiled part
per platform, bringing back the packaging problem, and reference tests
don't need it.

A full port with file readers is a matter of months, not weeks.

### Open questions, as first written (lines 757-820)

##### Open questions

The ones still waiting for an answer are also in `TODO.md`, Decisions for Nick.

- Training through tch-rs on the Mac (MPS), including how to judge free
  GPU memory there.
- Why splitting a training batch hurts quality, and how to avoid it.
- Training speed on the Mac, PyTorch (MPS) against Burn's Metal route
  (instructions in `experiments/n2v_burn/README.md`).
- N2V step counts and denser blind-pixel grids: test later, not a goal of
  this project for now.
- Filters as layers (Nick's idea): like History, but you can change it. A
  simple ordered list holding filters, PCA, N2V and channel mixing, with
  the original data untouched. Each layer works on the result of the one
  below; a channel-mix layer picks its channels in its own settings. No
  visible graph: it must be intuitive.
- First filters as layers: Gaussian blur, median, band-pass (low, high or
  band; Butterworth or Gaussian shape, the Gaussian one being difference
  of Gaussians), ABSF, Wiener, FFT peak mask (Bragg filter), Sobel, local
  entropy, non-local means, CLAHE, despike, channel mix, scan-line
  correction, and background flatten (fitted plane, polynomial, large
  Gaussian or rolling ball).
- Scan-line correction has two parts. Brightness: remove each line's
  irregular offset, keeping sharp periodic changes, which are real when
  atom rows run along the scan. Shift: remove fast line-to-line sideways
  jitter, keeping the slow trend so a tilted lattice isn't straightened.
  A strength setting and a "show what was removed" view.
- DPC and iDPC from four quadrants of 4D-STEM data are built
  (`docs/viewer.md`, 4D-STEM). Left for later: DPC/iDPC from a segmented
  detector's own channel images. GPA strain maps: built 28 Nov 2026, the
  Strain (GPA) filter.
- Colour maps: built. CMasher's 37 sequential and 12 diverging maps (BSD-3),
  exact Inferno and Viridis, Reverse and a live preview. Default torch.
  See `docs/viewer.md`.
- Far future idea (Nick): a colour map designer. Build perceptually uniform
  maps in OKLCH, previewed live on a real image: a path through the 3D
  colour space, shown in 3D and edited on a hue/chroma disc at each
  lightness. CAM16-UCS works behind the scenes to even out the steps. 2D
  maps later, as there's no 2D map data for now.
- DM3/DM4 on a big, old folder (`2025 Au on G LC OrgSolv/Au on G
  Tracking/data`, 2023-2025): all 1,003 files synced so far open, with no
  crashes or errors (98 DM3, 905 DM4; 512 to 4096 px; 98 stacks of up to
  100 frames). First frame: median 4.9 ms, max 39 ms.
  199 of them compared with HyperSpy's reader: size, frame count, scale,
  unit and first-frame mean all match. Only first frames were checked.
  99 files (mostly stacks) show scale 1 with no unit in both readers, but
  stacks hold the real calibration in `ImageTags.plane info...calibration`
  (e.g. 0.0504 nm per pixel). The viewer now reads it there, unlike
  HyperSpy: of the 265 files with no unit once all had synced, 264 gain
  a calibration. All 1,170 files have now synced and give thumbnails: 9.6 s
  for the whole folder on 4 threads when first read (rough thumbnails),
  1.4 s at full quality once the files are in Windows' memory.
- The download-on-first-use design for libtorch: where it goes, how it is
  updated, what happens offline. Where and offline answered 28 Nov 2026:
  the Noise2Void add-on, beside the viewer or in a chosen folder; offline,
  install from a file or copy the folder. How it is updated is still open.
- Saving: which metadata must a written `.hspy` carry so HyperSpy and the
  Python app read it the same way as their own files?
- Project name.
- Typical image sizes for N2V (affects how practical training on the
  user's GPU, or CPU, is). Answered 28 Nov 2026 (Nick): up to 4096 px,
  mostly smaller; single images most often, thousands of frames for sets
  of videos; the processor and the Mac must be fast too.
- Licences of the Berkeley packages (only matters for porting code).

## From docs/interface_design.md

### Status line (lines 3-5)

**Status:** the main screen is built, as described below; how to use it is in `docs/viewer.md`. How
it looks is for Nick to judge. Patch-PCA's and Bragg's specialised views are built; the others are
designed one at a time with Nick (`docs/tool_views.md`).

### Build plan heading (lines 110-112)

##### Build plan for the main screen

Built in stages. Each is one commit, made only when it builds and all tests pass.

### To decide and the build order (lines 277-289)

##### To decide

Open questions are in `TODO.md`, Decisions for Nick. The panel redesign's notes, other programs
and Nick's answers are in `docs/archive/panel_redesign.md`; Nick chose to build straight into the
app rather than a mock-up first.

##### Build order

1. Main screen: panes, tools bar, compact layers, hidden info panels.
2. Comparing: After, Before, Residual, both splits, shared pan and zoom, shared contrast.
3. FFT: always visible and calibrated, follows you as you flick, with spot marks and a region tool.
4. The specialised views, one at a time, each designed with Nick first.

## From docs/tool_views.md

### Status line (lines 3-5)

Status: proposal for Nick, written overnight 24 to 25 November 2026. Nothing here is decided
unless it says built. Each tool gets a view made for its own job; there is no shared frame.
Options set aside are kept with the reason.

### Opening views and the two-curve profile (lines 29-33)

Each tool opens on the view that suits its main setting, as Bragg opens on the FFT (built 28 Nov;
the list is in `docs/viewer.md`, Comparing).

In Split image, a line profile is plotted for both halves on one plot, Before and After in two
colours, so the effect of a setting on column contrast and width reads directly. Built overnight.

### Patch-PCA (lines 57-63)

###### Patch-PCA (built overnight)
Peaks (on its input, following the peak settings live), Components (variance plot, components and
example patches, large) and Component maps (each patch coloured by one component's weight), and
Before showing where the patches come from. Still to do, from the Python app's steps: flicking
through components one at a time with the eigen-template large. Built overnight: leaving out
single components (right-click), the centre spike fix. Built overnight: the square one patch covers, drawn round the peak under
the pointer in the Peaks view. Starting to drag Peak distance or Peak threshold opens Peaks.

### Wiener / ABSF (line 75)

One filter since 28 Nov (Nick: the same idea on the power or the amplitude). Settings: Strength;

### FFT peak mask (Bragg) (line 80)

Rebuilt 25 Nov (`docs/bragg_design.md`): the FFT of its input beside the image, apertures placed

### Strain (GPA) (lines 87-89)

Settings: Output, Mask, Axes; its two spots come from a Bragg lattice. Maps (built 28 Nov): every
map at once, strain and rotation in a diverging map, shear in OKLCH with its key. Reference:
Whole image, or an Area drawn on the image (built 28 Nov). Missing: the main view in a diverging

### Order I'd suggest (lines 147-151)

##### Order I'd suggest

1. Patch-PCA: Nick tries it; then component flicking (leaving components out is done).
2. Despike's marks, and Gaussian's ring on the FFT (both small).
3. Bragg's rewrite, with lattice-assisted picking: done, as of 28 Nov 2026 (`docs/bragg_design.md`).

## From docs/bragg_design.md

### The whole document as it was (design for Nick, with the build notes added on 25 Nov) (lines 1-167)

#### Bragg filter and lattice tools: design for Nick to go through

The design of the rebuilt FFT peak mask (Nick, 25 Nov). The hand tools are built; how to use them
is in `docs/viewer.md`, What tools add. Open questions are in `TODO.md`, Decisions for Nick.

Nick's answer: build it and try it. Order: the hand tools first (snapping, hexagon, rectangle,
orders, fit, keep and remove), then the automatic lattice search as a trial on real files. The
search may not work well enough; if so it is set aside, and the hand tools stand on their own.

##### What was built (25 Nov)

The hand tools, as in this design, are in the viewer; `docs/viewer.md` says how to use them.
- **Engine.** The spot finding and lattice fitting already in `crates/engine/src/lattice.rs` are
  used for everything, so other tools share them:
  - a click snaps with `FftMap::snap`
  - lattices are listed with `lattice_spots`
  - the moiré comes from `moire`
  - hexagon and rectangle fits use `fit_lattice`

  The filter's model is in `crates/engine/src/layers/bragg.rs`. The mask is
  `spectral::bragg_mask`, with Keep and Remove.
- **Window:** `app/src/layers_ui/bragg_ui.rs` (the FFT beside the image, placing, dragging, the
  list in the settings bar).
- **Overlay colours:** `contrast_colours` in `app/src/layers_ui/layer_views.rs`, as described
  below.

Differences from this design:
- Softness is shared by every aperture. Each spot or lattice can have its own radius.
- The moiré is turned into a lattice of its own with **+ Moiré** beside the twist line.
- Split image puts Before and After side by side to the right of the FFT. Split FFT shows as
  for any filter.
- The window steps have tests that run without a window. The scripted window check has no
  steps for Bragg yet; none were run.

**Set aside: Find lattices** (the automatic search, `lattice::find_lattices`). It tries the
strongest spots, alone as hexagons and in pairs, as the start of a fit, and keeps the fit that
explains most spots. It then sets those spots aside and looks again. It is kept in the engine
with its test and a trial program (`crates/engine/examples/lattice_search_check.rs`), but it is not in
the window.

On made-up images it finds two twisted lattices in 5 ms. On 11 real images (twisted WS2 with
graphite from the TB-WS2 project, the WS2 4k image, a Kasia image) it was not reliable enough:
- **At first** it reported false lattices on most images: oblique or rectangular ones using 4
  of 40 predicted spots, with cells such as 0.09 or 5.8 nm.
- **Tightened:** a lattice must use 5 spots and 45 % of those it predicts, an oblique one 10
  and 60 %. Then 6 images gave plausible results:
  - two twisted WS2 layers at 4.05° and 4.33°
  - WS2 with graphite (0.251 nm) at 10.0°
  - single WS2 lattices

  4 images gave nothing although their FFTs show clear lattices, among them 8MX_HAADF_0027
  and HAADF_0343. Their FFTs have strong vertical streaks from scan noise, and the spots of a
  distorted lattice fall just under the 45 % bar.
- One image gave a 0.72 nm hexagon besides the two WS2 layers, which may or may not be real.

Picking a spot by hand and letting the hexagon fit do the rest works on all of these. The search
could come back if the streaks were taken out of the FFT first (or the spots on them ignored).

##### What it is for
- Keep chosen FFT spots and remove the rest (a Bragg-filtered image), or remove chosen spots and
  keep the rest.
- Find the lattices in an image by themselves.
- Split two lattices apart: a twisted bilayer, or two materials on top of each other. Each one
  becomes its own image.
- Suggest the moiré (supermoiré) of two lattices and mark where its spots fall.

##### Layout while the filter is selected

```
┌──────────────────────────────────────┬────────────────────────────┐
│                                      │                            │
│   FFT of the filter's input          │   Image                    │
│   (always Before, the larger side)   │   After by default; the    │
│                                      │   view bar switches it to  │
│   apertures, lattice points,         │   Before, Residual, Split  │
│   moiré spots drawn here             │                            │
│                                      │                            │
├──────────────────────────────────────┴────────────────────────────┤
│ Lattice A ●  hex  0.316 nm  12.0°  orders [−][+]  Keep ▾   [Fit]  │
│ Lattice B ●  hex  0.316 nm  13.1°  orders [−][+]  Remove ▾ [Fit]  │
│ Spots ●      3 single                              Keep ▾         │
│ [Find lattices]  [+ Hexagon]  [+ Rectangle]  [+ Spot]   Aperture ○ 0.8 nm⁻¹  Soft ──●── │
└───────────────────────────────────────────────────────────────────┘
```

- The FFT and the image sit side by side and share the main area. The divider between them can be
  dragged.
- The bottom bar has one row per lattice, then the tools. A lattice's colour dot matches its marks
  on the FFT.
- Before and After are no longer the same choice as which picture is in the main area. The FFT is
  always of the input. The image side shows After unless switched.

##### The objects
- **Spot:** one aperture on one FFT spot, with its mirror spot always included.
- **Lattice:** two basis vectors in the FFT, a shape (hexagonal, rectangular or oblique) and an
  order. Order 1 is the basis spots; each [+] adds the next ring. Every spot of a lattice gets
  an aperture.
- **Aperture:** a circle with a radius and a soft edge. The radius and softness are shared by
  default, and a lattice can have its own.
- Each lattice or group of spots is set to Keep or Remove.

##### Working on the FFT
- Click near a spot: an aperture snaps onto the peak there, with sub-pixel accuracy.
- Drag an aperture to move it. Drag its rim to change the radius. Right-click it to delete.
- **+ Hexagon:** click one spot. The other five are found at 60°, each snapped to its peak, and
  the lattice is fitted to all six.
- **+ Rectangle:** click two spots along the two axes. The lattice is fitted to them and to the
  spots they predict.
- **[+] / [−] orders:** add or remove the next ring. Every new spot is snapped to its peak and the
  basis is refitted to all of them, so the higher orders correct the basis.
- Drag any lattice point to move the whole lattice. The other points follow, and **Fit** snaps it
  back onto the peaks.

##### Finding lattices by themselves
1. Find spots: the FFT's local maxima, over its smooth background. This is the same spot finder
   Patch-PCA's automatic distance uses (`columns.rs`), moved to one module for every tool.
2. Find lattices: try pairs of strong spots as basis vectors, and keep the pair whose lattice
   explains the most spots, weighted by strength. Remove those spots and repeat for a second
   lattice.
3. For each lattice, report its spacing, angle and shape.
4. With two lattices, also report the angle between them (the twist) and the difference in
   spacing (the mismatch).

Plain automatic picking of every spot stays set aside: on a real WS2 image it picked 106 spots.
This step finds lattices, not spots.

##### Moiré
With two lattices A and B, the moiré spots are the differences of their spots: gA − gB for
matching orders. They are drawn on the FFT in a third colour, with the moiré period and angle
shown as numbers. **+ Moiré lattice** turns them into a lattice of their own, to keep or remove
like the others.

##### Splitting two lattices
Lattice A on Keep and B on Remove gives A's image; the other way round gives B's. A Duplicate
button adds a second Bragg filter with the same lattices and Keep and Remove swapped, so both
images exist side by side in the filter list.

##### Shared with other tools
- The spot finder and lattice fit go in one engine module. It is used by:
  - Bragg
  - Patch-PCA's automatic distance
  - measuring on the FFT
  - strain mapping, Strain (GPA), built 28 Nov from a fitted lattice's first two spots
- The shape tools (rectangle, circle, polygon) Nick asked for under 5 draw the regions. Bragg's
  apertures are circles drawn with the same tool.

##### Overlay colours (for this and every overlay)
Today's rule picks one colour, the strong colour furthest from the colour map in OKLab. Many
overlays need several at once: lattices A and B, moiré, measurements. The new rule:
- Choose N colours together. Each is as far as possible in OKLab from the colour map's colours
  and from the colours already chosen. A greedy search over a fine grid of the sRGB gamut, with
  lightness kept high enough to read.
- Every mark gets a thin outline in black or white, whichever is further from the mark's own
  colour. The outline carries contrast where the colour alone can't.
- Colours stay the same while the colour map stays the same, so a lattice doesn't change colour
  when another is added. New ones are only appended.

##### Questions for Nick
1. Answered, as built: the image side follows the view bar (After, Before, Residual, Split), and
   the FFT side is always Before.
2. Answered (Nick, 28 Nov): one filter. Built as Output (Keep/Remove, Lattice 1 to 4, The rest),
   the Outputs view, and Save's Each output; Duplicate stays.
3. Answered, as built: the moiré can be made a lattice of its own to filter with (**+ Moiré**).
4. Answered (Nick, 28 Nov): rectangles and polygons too. Rectangles built as **+ Box** (a drag
   draws one; soft edge as the discs) and polygons as **+ Polygon** (clicks place the points).
5. Answered (Nick, 28 Nov): yes, as an option and to set the default. Built: a fitted lattice
   sets Patch-PCA's Peak distance unless set by hand, and Measure › Set scale offers it.

## From docs/compare_channels_design.md

### Status line (lines 3-4)

Status: proposal for Nick (28 Nov 2026). Nothing here is built. Compare is built after Nick has
seen this.

### The node tree pointer (line 71)

In the node tree (set aside, `TODO.md`):

## From docs/node_tree_design.md

### Status (lines 3-8)

Status: design for Nick (28 Nov 2026). Built on 29 Nov: any filter can read a second level of
its stack (step 1's engine part), the joins Mask and Blend (step 2), and Nodes in the Filters
panel, the stack shown as boxes with a wire for each second level (a first part of step 3:
it shows and selects; branches, joins drawn by hand and outputs are still to come). Nick: "branching filters, like a
node tree, as an advanced option could be interesting: processing different channels and
applying them as masks for others with mix sliders. A big rework, so OK for now."

### On screen, as first written (lines 51-54)

- **Filters panel:** a "Tree" switch beside the list, off by default.
- **The tree:** drawn in the main area in place of the image while it is being edited, or in
  the bottom panel. Nodes are boxes with their main setting; a wire is dragged from one box's
  output to another's input.

### Built heading (line 72)

##### Built, 29 Nov

## From docs/n2v_plan.md

### Opening lines (lines 3-7)

Built 27 Nov: the view, the filter and the trainer (`crates/n2v_train`). Background,
measurements and the choice of libtorch are in `PLANNING.md` ("Experiment 1 results", "Noise2Void and GPU"); the test program it grows from is
`experiments/n2v_tch`. Points marked **Guess** are best guesses for Nick to confirm or change.

##### Nick's answers (27 Nov)

### Live view speeds (lines 72-79)

- A training step takes 43 ms; denoising 1024² takes 0.06-0.1 s, 4096² about 1 s (RTX 4080
  SUPER). On an RTX 5090 (28 Nov): a step 27.5 ms; denoising in bfloat16 1024² 18 ms and 4096²
  277 ms, in float32 (older cards, or `N2V_FLOAT32=1`) 512² 12 ms, 1024² 38 ms, 2048² 125 ms,
  4096² 487 ms, 1024² with Average flips 118 ms. On a Ryzen 9 9950X's processor (32 threads,
  bfloat16): a step 0.55 s, denoising 1024² 0.24 s (`crates/n2v_train/README.md`). The image
  updates about once a second. Up to 2048² the whole image is denoised each time; larger images
  update only the part on screen (plus 64 px of context), and the whole image when training
  ends or stops.

### Results heading (line 201)

Results (27 Nov, RTX 4080 SUPER):

### Later: platforms (lines 217-221)

##### Later

- Mac (MPS): built and run on an M4 Pro, 29 Nov 2026 (`crates/n2v_train/README.md`, "Mac"). The
  Ubuntu PC is done (27 Nov 2026, in `TODO.md`): the trainer checked on the processor, and
  training on the NVIDIA card works.

## From docs/spectrum_engine.md

### Detector offset (lines 112-118)

  9-44% of values lie below it. This engine returns raw values, as `velox_emd.py` does, and the PCA is matched to
  HyperSpy on raw values. Poisson weighting assumes values are counts, so the offset may be
  distorting the weighting and may be why the automatic count fails. That has not been tested.
  Researched 28 Nov 2026 (`docs/archive/research_2026-11-28.md`, 3): the file's
  `intensityScale` and `intensityOffset` give counts (zero at a stored 100). Nick: take the
  offset off before PCA, as HyperSpy does; what happens below zero is still his to choose. Not
  built yet.

### Decided line (line 146)

6. Decided 28 Nov 2026 (Nick, `TODO.md`): the table only when it fits in half the free memory,

### Spectrum-image view (lines 152-153)

It would be a tool view of its own, designed with Nick (28 Nov 2026: yes, as below, with a list
of the file's parts under the browser), using the pieces already built:

### Several channels (line 163)

Nick (28 Nov 2026): both side by side and overlay. The design, with Compare, is in

## From docs/engine_features.md

### Metadata formats (lines 106-107)

- Magnification, detector, dwell time, voltage, date and time, image size, pixel size and frame
  count, for DM3, DM4 and Velox EMD (old and new layouts), without reading pixel data.

### Channel naming (lines 136-137)

Not done yet: the reader's channel-naming code is private, so this module has its own copy of the
Velox display-name lookup. The two could be merged later.
