# STEM viewer in Rust — planning notes

Started 2026-11-20, from a discussion in the Patch_PCA_denoise project.
Options that were set aside are kept here (marked "set aside") in case the
test results send us back to them.

Current status and the full to-do list are in `TODO.md`; how the viewer works is in
`docs/viewer.md`.

## Where files go

Everything for the project outside Dropbox is in one visible folder, `C:\STEM Viewer`, with a
README. Set aside: `AppData\Local\stem-viewer`, because AppData is hidden and meant for settings,
not build files or programs.

## The idea

An open-source, standalone STEM image viewer and workbench in Rust, with
Noise2Void and other new features. A ground-up rebuild, not a clone of the
current Python app (Patch_PCA_denoise: PyQt5 + HyperSpy, about 1,350 lines
of maths/IO plus 4,100 lines of GUI): designed to be extensible, very fast,
and with a logical layout. The Python app is the reference for behaviour
and numbers, not for structure or layout.

Why: the existing tools (Fiji/ImageJ, Velox, GMS) are poor at this, and
Nion Swift mainly opens Nion's own format, which most people don't use.
There is a real gap for a fast, modern viewer that opens STEM formats
natively, gets calibration right, and has FFT and denoising tools built in.

## Scope

- First version: loading, viewing and the GUI (images: EMD, DM3/DM4), plus
  saving `.hspy` and export options.
- Spectrum images (EELS, EDS): in scope, but later.
- SER/EMI: none in Nick's files; add when someone sends one.
- 4D-STEM (MIB and HDF5): in scope from 25 Nov 2026, speed first. See `docs/4dstem_design.md`.
- Noise2Void: everything in `../n2v_options` except the Swin-UNet
  (Noise2Void, structN2V, DecoNoising, automatic memory handling). The
  network options are small changes; the hard parts are GPU memory
  handling and running on every platform.

## Approach: test the roadblocks first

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

### Experiment 1 results so far

Code and how to run it: `experiments/n2v_burn/` (README there).

- PyTorch baseline on the Windows PC, `4MX_HAADF_0006.dm3`, 1000 steps,
  batch 16, crop 256: float32 104 ms/step (4.0 GB peak), bfloat16 62.5
  ms/step (2.1 GB). Two float32 runs with different seeds differ by 0.16 x
  the image's standard deviation (RMS): the yardstick for "same result".
- Burn 0.22.1 cannot train through bilinear upsampling on its GPU
  backends (no backward pass). Worked around by building the 2x upsampling
  from slices, with the same arithmetic.
- Burn results, same training, float32 (Windows PC):

  | Route | ms/step | GPU memory | Difference from PyTorch |
  |---|---|---|---|
  | CUDA | 303 | 10.5 GB | 0.17 |
  | wgpu (DirectX 12) | 1171 | 10.1 GB | 0.17 |
  | Vulkan | 1279 | 10.1 GB | 0.17 |

  Quality passes on every route (difference about the seed-to-seed 0.16;
  training loss 0.618 against PyTorch's 0.615-0.623). Speed and memory
  fail: CUDA 3x slower than PyTorch float32 (5x than bfloat16), wgpu and
  Vulkan 11-12x; memory 2.5x. wgpu is the only GPU route on the Mac.
- Where the time goes (`--bench`, CUDA, batch 16 x 256 px, ms):

  | | Burn | PyTorch |
  |---|---|---|
  | whole network, forward | 27.7 | 27.5 |
  | whole network, forward + backward | 301 | 106 |
  | conv 3x3 96->32, forward + backward | 43.9 | 14.0 |
  | conv 5x5 1->32, forward + backward | 10.3 | 2.8 |
  | BatchNorm, forward + backward | 7.8 | 2.8 |
  | upsampling, forward + backward | 14.8 | 3.0 |

  Forward passes (applying a trained model) are as fast as PyTorch. The
  backward pass (training only) is 2-5x slower on every layer type: this
  is Burn's own GPU code, not ours, so it needs a better Burn release. The
  upsampling is now a fixed-weight transposed convolution (same numbers as
  bilinear to 1e-7), which fixed the forward pass.
- wgpu on the NVIDIA card: even a single convolution is 9x slower than
  PyTorch. Still to measure on the Mac, against PyTorch on the same Mac
  (MPS), which Nick reports is already slow there.
- Burn's CUDA route needs CUDA toolkit files (`libdevice`) for some
  operations (its random-number generator failed without them). A
  normal user machine has only the driver: the app would have to ship
  them or avoid those operations.
- Burn compiles and tunes its GPU code on the first run: the first training
  step took about 90 s on CUDA.

- Why Burn trains slowly: Burn on its libtorch backend (PyTorch's own GPU
  kernels underneath) is just as slow (forward + backward 334 ms against
  PyTorch's 106; one convolution's backward 43 ms against 14). So the gap
  is in how Burn builds the backward pass, not in GPU kernels.
- Half precision in Burn (every float in bfloat16, no mixed precision):
  157 ms/step, 6.0 GB, and a worse result (loss 0.647, difference 0.21).
- Burn's persistent kernel cache (`persistence` feature, `cubecl.toml`)
  cut the first step only from 61 s to 50 s.
- **tch-rs (Rust calling libtorch directly) passes:**
  `experiments/n2v_tch/`, the same network, masking and training loop.

  | | ms/step | Difference from PyTorch | Loss |
  |---|---|---|---|
  | tch-rs float32 (libtorch default, probably TF32) | 89.7 | 0.15 | 0.611 |
  | tch-rs float16 forward pass, float32 weights | 53.8 | 0.15 | 0.611 |
  | PyTorch float32 / TF32 / bfloat16 | 104 / ~86 / 62.5 | 0.16 (seed to seed) | 0.615-0.623 |

  Two traps found: on Windows the CUDA part of libtorch is dropped at link
  time unless forced (`build.rs` in `n2v_tch`), and the program then
  silently runs on the CPU; and tch-rs's default weight initialisation is
  not PyTorch's (fixed: uniform +-1/sqrt(fan in), as PyTorch).
- libtorch 2.9 with CUDA 12.8 for Windows: 2.9 GB download, 4.1 GB of DLLs
  to ship (torch_cuda 0.9 GB, cuBLAS, cuDNN, cuFFT, cuSOLVER, ...). No
  CUDA toolkit needed on the user's machine. To check: the Mac (libtorch
  from the PyTorch wheel, MPS device) and Linux builds; reading free GPU
  memory through tch-rs.

- **Faster per-image training** (N2V retrains on every image, so this is
  the number that matters). Whole run on a 1024x1024 image, start to
  finish, including denoising:

  | | Per image |
  |---|---|
  | PyTorch, n2v_stem defaults | 66.4 s |
  | tch-rs float16, as above | ~56 s |
  | tch-rs bfloat16 + channels-last layout + next batch prepared on a second thread, 1000 steps | 43.7 s |
  | the same, learning rate 1e-3 and 500 steps | 22.4 s |

  - bfloat16 with channels-last is 26% faster per step, and PyTorch gets
    the same gain (58.7 to 43.2 ms/step): n2v_stem could switch it on too.
    Rust itself only saves about 1 s of start-up.
  - Learning rate 1e-3: 500 steps reach what 1000 do at 1e-4, judged by
    closeness to a 4000-step PyTorch run. Held on six more images (HAADF
    and BF, 512 to 4096 px, 2 seeds each): as close as the default on all,
    closer on three. 1e-3 for 1000 steps was closest on every image (one
    tie). 2e-3 for 300 steps was worse than the default on four of six.
    Not yet judged by eye: side-by-side crops for Nick in
    `experiments/n2v_tch/compare_images/`.
  - 1024x1024, whole run: default 43.3 s, 1e-3 for 500 steps 21.9 s. Only
    this image's timings were undisturbed; the others shared the PC with
    the browser benchmarks.
  - GPU memory handling ported to tch-rs. Denoising a 4096x4096 image in
    one pass filled 15.8 of 16 GB and spilled 21.4 GB into system memory
    (97 s). Split into tiles it peaks at 6.0 GB and takes 0.94 s. Tiled
    output matches whole-image output to 1.7e-6, and PyTorch from the same
    weights to 1.9e-6.
  - With another program holding 8 or 13 GB of GPU memory, training and
    denoising at 1024 and 4096 px all completed (4096 denoise under 1 s,
    training 40-44 ms/step). Without the handling, denoising took 208 s
    at 8 GB and was stopped at 240 s at 13 GB.
  - Free memory: on Windows, CUDA's own figure missed another program's
    8 GB (reported 14.64 GiB free, really 6.89), and n2v_stem relies on
    that figure. The Rust version takes the lower of CUDA and the driver
    (NVML). On the Mac neither exists: fixed 4 GiB per pass for now.
  - Open problem: splitting a training batch to fit memory hurts quality,
    in PyTorch too (difference from the reference 0.06 unsplit, 0.09 in
    parts of 8 crops, 0.14 in parts of 4; one image, two seeds). Cause not
    yet tested. A nearly full GPU runs fast but may give a worse result.
  - Starting from weights trained on another image only helped when it was
    the BF image recorded at the same time as the HAADF (250 steps then
    matched 1000 from scratch).
  - Set aside: channels-last in float16 or float32 (2-3x slower, BatchNorm
    is slow in that layout); cuDNN autotuning (re-tunes for each new
    shape, costing ~25 s); CUDA graphs (1-2% in PyTorch, not reachable
    from tch-rs); torch.compile (needs Triton, not on Windows); stopping
    when the held-out loss levels off (too noisy, stopped too early).
  - Denoising (28 Nov, RTX 5090, one model, 1024²): it ran in float32 on
    the channels-last weights kept for training, and emptied the GPU
    memory cache around every image: 64 ms. Keeping the cache 42 ms (the
    same output); a channels-first copy of the weights for denoising 34 ms
    (3e-5 at most on an image of about 100). Both done; the cache goes back
    to the driver after 2 s with no command. Both of these change the
    output: bfloat16 18 ms (0.37 at most, 0.35 %), done 28 Nov 2026
    (Nick: speed over exact match); TF32 28 ms (0.006 at most, 0.007 % of
    the output's spread), set aside as bfloat16 was chosen. Set aside:
    cuDNN autotuning (with the cache kept, the tile size changes with the
    free memory and every new size is tuned again: 5-8x slower).

Current reading: train with tch-rs (libtorch).
libtorch is too big to put in the app file, so it would be downloaded on
first use of Noise2Void training, into a user folder, by the app itself:
users install nothing by hand. Cleanest shape: the training code in a
small separate helper program linked to libtorch, which the main app
starts, so the main app still runs (and opens files, denoises with
patch-PCA) without libtorch present. Rerun the Burn
experiment on new Burn releases; if its backward pass catches up, it
could replace libtorch.

Using a PyTorch the user already has: tch-rs is tied to one exact version
(tch 0.22 needs libtorch 2.9.0), so it can't use the conda PyTorch on this
PC (2.14.1). Sizes on this PC: the official libtorch has 4.1 GB of DLLs;
the conda-forge PyTorch about 2.6 GB (most of it in the environment's
`Library\bin`, not the `torch` folder). In the official one, PyTorch's own
libraries are about 1.1 GB; the rest is NVIDIA's.

Set aside: the app finding an existing Python with PyTorch and training
there through n2v_stem. Nick: too much setup. N2V must work for users with
nothing installed.

N2V add-on download sizes (official libtorch 2.9, compressed): Windows
NVIDIA 2.71 GB, Linux NVIDIA 3.62 GB, Windows CPU 0.18 GB, Linux CPU
0.17 GB, Apple silicon 0.07 GB (to confirm it includes the Metal route).
The conda-forge NVIDIA packages on this PC (PyTorch 2.14.1) are about
1.9 GB to download, and conda-forge also has 2.9.1 for Windows. To test:
building the training against that leaner set; tch-rs needs a matching
PyTorch version. AMD and Intel GPUs have no route through these downloads
on Windows, so they would use the CPU at first.

GPU acceleration as the user should see it:

- Display and 4D PCA and NMF use the graphics card through wgpu, which is
  built into the app and runs on NVIDIA, AMD, Intel and Apple GPUs; the
  filters, the FFT and Patch-PCA run on the processor. None of it needs
  setting up.
- N2V training is the one optional add-on. The first time someone starts
  it, the app says what their machine needs and how big the download is,
  and offers to download it or use the CPU.
- A Settings pane shows the GPU found, what is in use, and the add-on's
  state, with buttons to install or remove it.

### Experiment 2 results (HDF5)

Code: `experiments/hdf5_pure/` (README there). Passes: pure-Rust HDF5 is
viable; `hdf5-metno` and the C library are not needed.

- Tested on 13 files: 7 Velox EMDs (images, the gzip crop, EELS spectrum
  images) and 6 `.hspy` (4 picked at random from the analysis folders).
  Checked against h5py: every dataset by checksum, every attribute.
- `hdf5-pure` 0.48 (reading): all 1138 datasets and 1021 attributes
  identical (JSON-in-uint8, variable-length strings, non-ASCII text). As
  fast as h5py (2048x2048 image 2.2 ms against 4.9 ms; 100x2048x100 EELS
  cube 110 ms against 84 ms). Cannot write h5py-style booleans, so
  HyperSpy rejects axes with `navigate` written as integers (works only if
  they are left out).
- `rust-hdf5` 0.7 (writing): reads identically too but 10x slower; writes
  `.hspy` files HyperSpy opens with data, axes, units, title, metadata
  and booleans correct, with or without shuffle + gzip (11 of 11 checks).
- Plan: `hdf5-pure` for reading, `rust-hdf5` for writing `.hspy`.
  Fallback: `hdf5-pure` alone, leaving out the axis booleans.
- Notes: both write the newer HDF5 layout (superblock v3), which h5py and
  HyperSpy read but HDF5 before 1.10 cannot. `hdf5-pure`'s simple open
  reads the whole file into memory; use its streaming open for big files.

### Experiment 3 status (GUI look)

Code: `experiments/gui_mockups/` (README there). The same viewer in iced
0.14 and egui 0.37: the HAADF image with colour maps, a scale bar that
follows the zoom, pan and zoom; the FFT and its radial average plot; a
side panel with colour-map menu, contrast and gamma sliders, and two
dummy buttons. Default themes only, no styling work.

- Screenshots for Nick to judge: `experiments/gui_mockups/screenshots/`
  (dark grey, dark inferno, light grey for each toolkit). The programs
  can also be run: see the README.
- iced: 284 lines, no ready-made plot widget for 0.14 (axes drawn by
  hand), some drawing-order workarounds. egui: 159 lines, plot ready-made
  (`egui_plot`). Both about 15 MB, start in 1-2.6 s.
- Nick's verdict: both look janky, and they lack the file browser and the
  rest of a real layout. Neither toolkit chosen yet. The mock-ups used
  default themes and no layout design, so the next step is to design the
  layout first, then build one styled mock-up of it.
- Layout design: `experiments/layout/DESIGN.md` (VS Code-style regions,
  where each Python-app feature goes, workflows, shortcuts, how tools plug
  in, speed rules with time targets, open choices for Nick) and a
  clickable mock-up, `experiments/layout/mockup.html` (opens in a web
  browser, fake images). For Nick to judge before any toolkit work.

### Browser speed results (fast browsing comes first)

Code: `experiments/browser_speed/` (README there). Reading DM3/DM4 with
`openreadout-em` 0.4 (pure Rust, MIT/Apache, also reads SER/EMI, MRC and
EMD) and EMD with `hdf5-pure` in streaming mode. On 7 files the pixels and
calibration match HyperSpy exactly. 256 px thumbnails, files already in
the OS cache unless marked:

| | EMD | DM3/DM4 |
|---|---|---|
| list a folder | 2-3 ms (501 files) | under 1 ms per folder |
| metadata only | 0.6 ms | 0.6 ms |
| rough thumbnail (every n-th pixel), 16 threads | 2,800 files/s | 2,100 files/s |
| full-quality thumbnail, 16 threads | 400 files/s | 210 files/s |
| first read from disk, 16 threads (rough / full) | 510 / 125 files/s | 420 / 41 files/s |
| saved thumbnail (cache hit) | 0.07 ms | 0.07 ms |

- No roadblock: a folder of hundreds of images can show thumbnails in
  well under a second.
- Rough thumbnails show false moire on atomic-resolution images, so they
  only stand in until the full-quality one arrives.
- Previews already inside the files (Velox JPEG, DM RGBA) show the
  operator's zoomed view with flat contrast: set aside as thumbnails.
- Recommended design: list one folder at a time; show the rough thumbnail
  at once, then the full-quality one, working on the visible files first;
  save thumbnails keyed by path, size and modified time; show Dropbox
  online-only files with a cloud mark and never open them unasked; watch
  the folder for new files (wait until a file stops growing).
- Must handle: online-only placeholders (590 of 644 files in TB-WS2),
  truncated files, EMDs that hold only a spectrum or a complex image, and
  EMDs holding several images (one had 11).

### Experiment 4 status (packaging, Windows only so far)

- The GUI mock-ups as built need Microsoft's C++ runtime
  (`VCRUNTIME140.dll`), which a fresh Windows may lack. Building with
  `RUSTFLAGS="-C target-feature=+crt-static"` puts it inside the program:
  the egui mock-up then needs only DLLs that come with Windows, is the
  same size (16 MB), and runs. Not yet tried on a machine with nothing
  installed (Windows Sandbox would do, but needs an admin to switch on).
- egui (eframe 0.37) draws through wgpu (DirectX 12 / Vulkan / Metal) by
  default. Still to check: machines without proper GPU drivers (remote
  desktops, VMs). Mac and Linux builds: `docs/mac_build.md`, `docs/linux_build.md`.
- The browser prototype (below) builds the same way: 18 MB, only Windows'
  own DLLs.
- Rust stores source file paths in the program for its error messages, so
  normal builds contain the Windows user name. Anything shared must be
  built with `scripts/build_share.ps1`, which removes
  those paths and stops with an error if the user name is still there.
  Error messages still give the file and line. The Mac and Linux build
  scripts do the same.
- Mac: `scripts/build_mac.sh` builds `STEM Viewer.app` on the Mac, outside
  Dropbox; built and reported fine by Nick (2026-11-23). It detects
  online-only Dropbox files through the Mac's "dataless" file flag,
  untested on a real Dropbox.
- Linux: built and installed on the Ubuntu PC (`scripts/build_linux.sh`,
  `scripts/install_linux.sh`, `docs/linux_build.md`).
- Managed PCs: on a colleague's university PC, Defender's attack surface
  reduction rule "Block executable files from running unless they meet a
  prevalence, age or trusted list criteria" stopped the program, set by
  the administrator. An installer alone won't help, since it is also a new,
  unknown program and so is what it installs. Each new build is a new
  file to that check. A signed build may help but isn't guaranteed to.
- Getting feedback without working around the rule: testers
  on PCs that aren't university-managed; Mac and Linux builds; testers
  driving the viewer on Nick's PC through a Teams screen share. To try: a
  web version (egui can run in a browser through WebGPU), with files
  staying on the user's PC. Likely slower, with memory limits, and N2V
  training wouldn't work there. Not tested.

### Browser prototype (working, on real files)

Code: `app/` and `crates/engine/`; manual in `docs/viewer.md`, timings in `docs/timings.md` and
screenshots in `docs/screenshots/` (both on Nick's machines only). A
toolkit-independent core (readers, thumbnail scheduler, disk cache,
read-ahead, online-only detection, folder watching) and a thin egui UI
styled after the layout mock-up. The core would work under any toolkit.
Windows PC, files already in the OS
cache:

| | Result |
|---|---|
| start-up to first frame | 0.55-0.63 s |
| screen of thumbnails, empty cache / from cache | 0.08-0.26 s / 6-17 ms |
| key press to next image drawn (1k-4k images) | median 0.55 ms, max 1.5 ms |
| key held at 30/s on 4096x4096 images | median 0.59 ms, read-ahead kept up |
| frame time dragging contrast on a 4096x4096 image | 0.7-0.8 ms |
| frame time scrolling the grid at normal speed | median 0.7 ms, 95% under 2.5 ms |

- Second round: flinging the grid at up to 30,000 points/s shows no blank
  tiles (median frame 0.6 ms; a 64 px copy of every file seen is kept in
  one shared texture); images over 8,192 px are drawn in 4096 px tiles
  (16,384 x 12,288: contrast drag 0.8 ms/frame); multi-frame files have a
  frame slider and playback; compressed EMDs open.
- Reads not yet in the OS cache (imitated by bypassing it, NVMe drive): a
  jump to an unread 4096x4096 image takes 45-61 ms; flicking with
  read-ahead stays at 0.5 ms. Network shares and USB disks not measured.
- Gaps: no tabs, split view, bottom panel or command palette yet (waiting
  for Nick's view of the look). The look is Nick's to judge.
- Later, in a Settings pane (Nick's request, not needed yet): saving
  thumbnails to disk as an option, off by default; choosing where they are
  saved, moving the existing files there; a button to empty the saved
  thumbnails.
- By default the app saves nothing on the user's computer (Nick): no
  settings, no last or default folder, no thumbnail cache. Only files the
  user explicitly saves or exports are written. Remembering settings and
  saving thumbnails are opt-in options in Settings. The one exception:
  Noise2Void's step times (`n2v_times.json`, beside the settings file),
  kept after a run of 20 steps or more for the estimate before Train.
- File browser to build: the operating system's own dialog for Open Folder
  and Open File, plus drag and drop; Back, Forward and Up, a clickable
  path, and subfolders in the grid for moving around. With no arguments it
  starts empty with an "Open folder" button. Recent folders only when the
  user turns on "Remember my folders and settings", as they need saving.
  Set aside: our own Places list and favourites (Nick: use the system's
  dialog).

### Filter layers in the viewer (first version)

Code: `crates/engine/src/layers/`; full tables in `docs/timings.md` (on Nick's machines
only). A list of
layers in the right-hand panel: add, edit, reorder, switch off, delete,
with a before/after toggle. The original data is never changed. 18 filters
now (`Registry::builtin`; the first ones are listed under Open questions). Windows PC, 4096x4096 image, default
settings:

| | Result |
|---|---|
| preview while dragging a slider | 3-32 ms |
| full-resolution result | 15-257 ms |
| frame time during a drag | median under 1 ms, worst 6 ms |
| memory, stack of 5 layers | 408 MB |

- Not live: non-local means at its largest patch and search (0.6 s
  preview, 3.9 s full, with progress and Stop).
- Scan-line correction recovers only 24-36% of the added error on tight
  lattices aligned with the scan (up to 90% when tilted). Needs a better
  method.
- ABSF and Wiener use our own definitions, checked only against our own
  numpy versions. Answered 28 Nov 2026 (Nick): one filter, Wiener / ABSF,
  with a Method setting, and a real-space Wiener (local) as well.
- Everything runs on the CPU. The GPU measured only slightly faster for
  Gaussian (16 against 19 ms) and FFT (45 against 55 ms); no GPU route is
  built.
- Gaps: channel mix not timed at 4k. The look is Nick's to judge.
- Set aside: the automatic Bragg peak search. Nick wants peaks chosen by
  hand; on a real WS2 image it picked 106 peaks, 11 of them finer than
  60 pm.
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
- 4k timings, approximate as other builds were running. 2 threads:
  previews 3-95 ms, full 24 ms-1.6 s, mains 1.2 s. 4 threads: previews
  2-58 ms, full 20-880 ms, mains 0.65 s. Largest non-local means: about
  20 s and 13 s. Filters are still CPU-only. Running without the main GPU
  is not confirmed on a real screen.

## Rust or C

- Decision: Rust.
- C has no package manager: every library and the build on three platforms
  would be set up by hand, which is the kind of setup trouble this project
  is meant to remove.
- The needed libraries exist in Rust (GUI, FFT, linear algebra, neural
  network training) and mostly don't in C. Training in C would mean
  libtorch (C++).
- Rust turns most memory mistakes into compile errors instead of crashes or
  wrong images.
- Cost: a harder first few weeks (the borrow checker) and slower builds.
- The realistic alternative is C++ (Qt, libtorch), which has the same build
  problems.

## What Rust gets us

- One app file per platform: no Python install, no pip, no launcher
  scripts. This removes most of the field failures the Python launchers
  have had.
- A fast interface: instant startup, real threads, smooth pan and zoom on
  large images.
- The core maths won't get much faster. numpy's SVD and FFT already run
  in optimised compiled code; faer (linear algebra) and rustfft are about
  as fast.
- Still needed whatever the language: code signing (Apple developer
  account, a Windows certificate). Otherwise Gatekeeper and SmartScreen
  will warn on an unsigned app. Check whether the SignPath Foundation's
  free signing for open-source projects applies.

## Licence

- Decision: GPL-3.
- RosettaSciIO and HyperSpy are GPL-3; code ported from them stays GPL,
  which is fine. GPL also means nobody can take the viewer, close it and
  sell it.
- HS_load (the EELS reader) is Nick's own code.
- Related, for the existing Python project: once a licence is chosen
  there, the release zip bundles HyperSpy (GPL), so GPL rules apply when
  it is distributed.

## GUI framework

Decided: egui. The working viewer uses it, styled, and Nick has been
testing it. iced and Slint are set aside for now, not ruled out; the
reading, thumbnail, scheduling and filter parts in `crates/engine/` have no
GUI code and would be reused unchanged under either, and the GPU image view
(`app/src/view.rs`) is plain wgpu and would move with small changes.

How they compared before the choice:

- iced: looks better out of the box; plotting through its canvas or
  plotters-iced. Pre-1.0, its API changes between releases, a harder
  learning curve (Elm-style app structure), fewer ready-made widgets.
- egui: quicker to build tool-style interfaces with many panels, sliders,
  plots and image views; has a plotting add-on (egui_plot). The default
  look is a developer tool; Nick's concern is that it will look janky. It
  can be styled (the Rerun data viewer is built on it) but that takes
  work.
- Slint: built for polished interfaces, stable 1.x, GPL licence option.
  Not yet looked at in detail.
- For the image view itself (pan, zoom, colour map on large float images)
  all three need custom drawing code.

## File reading and saving

EMD and DM3/DM4 are required from the start. Saving must write `.hspy`
(HyperSpy-compatible HDF5) for interoperability, plus export options
(PNG, TIFF, SVG, `.npy`).

What Nick's files use (checked with h5py, 2026-11-20):

| Type | Count | HDF5 features |
|---|---|---|
| DM4 / DM3 | 880 / 320 | not HDF5 |
| EMD (Velox) | 581 | 120 checked: all superblock v0, chunked, no compression |
| `.hspy` | 7,594 | 150 checked: all superblock v0, chunked, shuffle + gzip |
| MIB | 2 | not HDF5 |

The one EMD with gzip is the 512-px crop made by
`../n2v_options/notes/tools/crop_velox_emd.py`, not a Velox original.
`HS_load/20251009 2339 SI 10 nm.emd` is truncated (326 of 438 MB); the copy
in `HS_load/09102025 Data/` is whole.

HDF5 options:

- Chosen after experiment 2: `hdf5-pure` for reading, `rust-hdf5` for
  writing `.hspy` (it writes the booleans HyperSpy needs). Both pure Rust,
  both young (about 55 releases each): pin versions and keep the reference
  tests.
- `hdf5-metno` (fallback): wraps the C library libhdf5 (the same one h5py
  uses) and can compile it into the app. Users install nothing, but the
  build machine needs a C compiler and CMake, plus a one-off fight to
  build on all three platforms. Reads and writes everything.
- Set aside: our own read-only reader ported from pyfive (pure-Python,
  read-only, BSD licence, a few thousand lines; jsfive is a JavaScript
  port). It covers everything in the table, but it can't write, and saving
  `.hspy` is now required.

Format notes:

- DM3/DM4 and SER/EMI are plain binary formats: pure Rust, no library.
  `openreadout-em` (pure Rust, MIT/Apache) already reads DM3/DM4,
  SER/EMI, MRC and EMD, and matched HyperSpy in the browser test.
- Velox images: `Data/Image`, uncompressed chunks, metadata as JSON in
  uint8 datasets plus variable-length strings.
- Velox EELS spectrum images (`Data/EelsSpectrumImage`): RosettaSciIO
  ignores them; Nick's reader in `../HS_load` handles them (layout, energy
  and spatial calibration, low/core-loss detection: see its DESIGN.md).
  Port this, and consider offering it upstream to RosettaSciIO.
- Velox EDS spectrum images (`Data/SpectrumStream`): a Thermo Fisher event
  stream inside plain uint16 datasets. Needs a decoder, ported from
  RosettaSciIO. Not an HDF5 problem.
- Berkeley EMD is a documented convention on top of HDF5; py4DSTEM and its
  file library are open-source references.
- TIFF (`.tif`, `.tiff`) is read with the `tiff` crate (pixels of 1 to 15 bits unpacked by our
  own code), with Velox, Thermo Fisher and ImageJ metadata; checked against tifffile
  (`docs/timings.md`, Readers, on Nick's machines only).
- HyperSpy `.hspy` is read (2026-11-25), with hdf5-pure like EMD; checked against HyperSpy's
  own reading on files it wrote and on a real file (`crates/engine/tests/hspy.rs`).
- Set aside: `.zspy` (HyperSpy's Zarr format: a folder or zip of chunk files, compressed with
  Blosc by default). Reading it needs a Zarr reader and a Blosc decoder, which in Rust means the
  `zarrs` crate and its many dependencies, or Blosc through C. None of Nick's folders hold one.

## Testing

- Covering every file variant is impossible; the aim is coverage of what
  people actually use, plus safe failure.
- Reference tests: for each sample file, record what RosettaSciIO/h5py
  returns (pixel data, calibration, metadata) as `.npy`/JSON files once,
  and check the Rust reader matches exactly.
- Unsupported files must give a clear message ("this EMD uses X, not
  supported yet, please send the file"), never a crash or garbage. Each
  file sent in becomes a new test case.
- The maths (patch-PCA, FFT, peak finding) is checked against the Python
  version, but within a tolerance: the patch-PCA decomposition starts from
  random numbers and its components can come out with flipped signs, so
  compare reconstructed images, not raw components.
- Functions from SciPy and scikit-image to reproduce and match:
  `gaussian_filter`, `median_filter`, `uniform_filter1d`,
  `peak_local_max` (its border and flat-peak rules change which peaks are
  found).

## Noise2Void and GPU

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

## Feature direction (Nick, 2026-11-23)

- **PCA:** patch-PCA is useful but isn't the core of the app. PCA for
  spectrum images must be in. One streamlined tool with the same controls
  for manual and fully automatic use. Multichannel only offered when
  several channels are loaded. Faster peak search on large images.
  Built in `crates/pca/`. Patch-PCA is in the viewer (the Filters menu):
  each setting is a value or Auto, with Stop, a scree plot and a peaks
  overlay; on videos it runs on the current frame, with a button for all
  frames. 4k with Auto: first result 1.7 s, final 6.2 s, changing the
  component count 0.2 s. Spectrum-image PCA is connected to the Velox EELS
  reader in the engine, with no on-screen tool yet.
  Spectrum-image PCA matches HyperSpy on 4 real EELS cubes (singular values
  within 5e-14). Peak search finds identical peaks to Python: 4k from
  0.86-4.3 s to 0.07-0.09 s on 4 threads; a dense 8k test from 510 s to
  0.29 s. Patch-PCA is within 0.02-2.3% of Python at 10-12 components and
  5-13% at automatic counts, mostly solver randomness. Open problems: the
  automatic component count fails on real EELS and falls back to an
  unvalidated elbow (3-5 components); the randomized solver is up to 11.5%
  off on spectrum images, so Auto uses the exact one unless memory forces
  otherwise. EDS is untested.
- **Saving:** HyperSpy-compatible HDF5, but not called "hspy" in the app.
  Built in `crates/save/` (HDF5, TIFF, PNG, clipboard image, CSV,
  safe saving), and connected to the viewer's File menu. Round trips through
  HyperSpy match. Default compression shuffle + gzip level 2: a 4k image
  saves in 140 ms (39 ms uncompressed). Files are saved as `.hspy`
  (Nick's choice), which opens with plain `hs.load`. Saving from the viewer
  passed 17 of 17 HyperSpy checks (DM4, 100-frame stack, 11-channel EMD).
  Not yet tried by hand: the native save dialog, its overwrite warning and
  the real clipboard. Saving the original reads the whole file into
  memory, and stops with a message if it won't fit; processed saves cover
  one channel.
- **Videos:** Left/Right change file, Up/Down step through frames. Layers
  are applied to the whole video silently in the background, starting
  from the current frame, so it scrolls and plays smoothly once finished.
- **Live:** yes, after the main build. For now it loads files as they are
  saved. A version using AutoScript may come later.
- **Measuring:** essential, with a slick GUI. FFT fitting: add triangular
  and rectangular sets of spots, fit lattices, show which spot is which
  reflection on the image, give spacings.
- **Browsing:** filter and sort by the files' metadata. High priority.
- **Compare:** before/after filtering and between images, by keyboard
  flicking or side by side, panning and zooming together.
- **Batch:** less urgent, and almost never a whole folder. More useful:
  the stack applies as you scroll through images, with subsetting for
  anything you do want to output.
- **Export:** yes.
- **Series align and average:** a future option.
- **Atom column finding:** maybe later. Very hard to do reliably except on
  the best images or simplest structures, so it may belong offline. If
  attempted: FFT-fed, combined with plane indexing, with visual tools and
  mouse feedback.

## Build order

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

## Open questions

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
