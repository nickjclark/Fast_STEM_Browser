# fsb_pca

A PCA library for STEM data, with no GUI. The viewer uses patch-PCA as a layer
(`crates/engine/src/layers/pca_layer.rs`). Spectrum-image PCA runs in the engine
(`crates/engine/src/spectrum/`) but has no on-screen tool yet.

- **Patch-PCA:** denoises an atomic-resolution image.
- **Multichannel patch-PCA:** denoises several registered channels together, with shared patch
  positions. Only applies when more than one channel is passed in.
- **Spectrum-image PCA:** decomposes an (x, y, energy) cube with Poisson weighting, as HyperSpy
  does, reading it a block at a time within a memory limit.
- **Peak search:** finds the same peaks as the Python app, much faster.

## Using it

Every control is a value or `Auto`. `Auto` fills in what the manual route would use, and the
filled-in values come back in the result. Typing those values in gives the identical image
(there is a test for this).

```rust
use fsb_pca::{Control, Setting, patch::{self, PatchSettings}};

// Fully automatic
let r = patch::run(&[&image], w, h, nm_per_px, &PatchSettings::default(), &Control::none(), &mut |_| {})?;

// The same tool with two settings fixed
let s = PatchSettings { components: Setting::Value(12), half: Setting::Value(20), ..Default::default() };
let r = patch::run(&[&image], w, h, nm_per_px, &s, &Control::none(), &mut |_| {})?;

// Another number of components, without refitting
let again = r.model.rebuild(20, &[], 0, &Control::none())?;
```

```rust
use fsb_pca::spectrum::{self, CubeSlice, SpectrumSettings};

let cube = CubeSlice { data: &counts, nx, ny, ne };      // or your own block reader
let pca = spectrum::fit(&cube, nx, ny, &SpectrumSettings::default(), &Control::none())?;
pca.explained_ratio();                                   // scree plot
pca.suggestion;                                          // suggested number of components
pca.map(0);                                              // component 0 over the scan
pca.spectrum(0);                                         // component 0 along energy
pca.rebuild_block(start, &[0, 1, 2], &mut out);          // rebuild spectra block by block
```

| Module | Main calls |
|---|---|
| `patch` | `resolve`, `run`, `PatchModel::rebuild` |
| `spectrum` | `fit`, then `map`, `spectrum`, `explained_ratio`, `rebuild_block` |
| `peaks` | `robust_threshold`, `find_peaks`, `subpixel_offsets` |
| `lattice` | `estimate_spacings` |
| `decomp` | `decompose`, and the `RowSource` trait for reading data in blocks |

**Patch-PCA controls:** patch size, peak distance, peak threshold, smoothing, components,
Poisson scaling, sub-pixel alignment, solver, passes, peak channel. There are also a list of
components to leave out and a central-spike mask. `run_marked_on` finds the first pass's peaks on a separate image (the
viewer's layer passes its own input there, and cuts the patches from the level it was told).

**Spectrum-image controls:** components, Poisson weighting, components to keep, solver, memory
limit.

### In the viewer

`run` matches the viewer's slow-layer route: it checks for cancel, reports progress and publishes
results as it goes. On large images it publishes a quick result from a subset of patches first.

Work runs on the current rayon thread pool, so the viewer's pool sets the thread limit.

## Results

On an M4 Pro Mac: Patch-PCA on Auto with the quick
preview, 4096 px 0.48 s, a 15 Mx 4096 px image 0.48 s, 2048 px with 61 px half patches 0.28 s. On a
Mac the big products go through Apple's Accelerate, elsewhere through faer.

Windows 11, Ryzen 9 7950X, 127 GB RAM. Other programs were running, so treat times as
approximate. Python's peak search runs on one thread.

### Peak search

Time for smoothing, threshold and search together, in seconds.

| Image | Peaks | Python | Rust, 1 thread | Rust, 4 threads | Rust, 16 threads | Peak list |
|---|---|---|---|---|---|---|
| BF 4096² | 43,624 | 3.96 | 0.26 | 0.082 | 0.069 | identical |
| HAADF 4096² | 47,397 | 4.26 | 0.22 | 0.070 | 0.060 | identical |
| HAADF 4096², 0263 | 4,086 | 0.86 | 0.28 | 0.083 | 0.058 | identical |
| HAADF 4096², 15 Mx | 2,760 | 0.86 | 0.31 | 0.087 | 0.068 | identical |
| Synthetic 8192² | 555,025 | 510 | 0.98 | 0.29 | 0.23 | identical |
| Synthetic 16384² | 2,220,100 | **not run** | 4.25 | 1.34 | 0.83 | **no Python reference** |

- **Tolerance:** none needed. Every list compared has the same peaks in the same order. The
  smoothed 4096² images are bit-identical to scipy's.
- Flat tops, ties, a saturated block and a constant image also give identical lists.
- The 8192² test image is unusually dense in peaks, and nearly all of Python's time is inside
  `peak_local_max`. Don't read its ratio as the typical speed-up. The real 4096² images are the
  better guide: 3 to 19 times faster on one thread, 10 to 60 times on four.

### Patch-PCA against the Python app

Difference between the two denoised images, as a percentage of the image's standard deviation.
Cases are central 1024² crops unless marked.

| Case | Components | Rust vs Python |
|---|---|---|
| HAADF, full 4096² (Python 9.9 s, Rust 4.0 s) | 12 | 0.023% |
| HAADF | 12 | 0.11% |
| BF | 12 | 2.3% |
| HAADF, smaller patch | 12 | 0.12% |
| HAADF, smaller patch, sub-pixel | 12 | 0.07% |
| HAADF, two passes | 12 | 0.45% |
| 15 Mx image | 12 | 1.0% |
| HAADF + filtered iDPC together | 2 | 0.0002% or less |
| HAADF + two DF segments together | 10 | 0.04% or less |
| HAADF, automatic | Rust 49, Python 50 | 4.8% |
| BF, automatic | 26, 26 | 5.9% |
| HAADF, smaller patch, automatic | 55, 51 to 55 | 10% |
| 15 Mx image, automatic | 40, 39 | 13% |
| HAADF + two DF segments, automatic | Rust 49, Python 45 | 0.9 to 3.3% |

- **The larger differences at high component counts are mostly solver randomness.** Both
  programs use a randomized solver by default, and it is unreliable for the weak components
  near the noise. In the case checked, Python differed from the exact answer by 9.2% and Rust
  by 8.0%. Python's automatic count also changed between runs of the same case (51, then 55).
- **With the exact solver, Rust matches numpy's exact answer to 0.0003%** (smaller patch, with
  and without sub-pixel).
- A full 4096² image with 47,398 patches takes 4 s on 4 threads and 431 MB. With the quick
  result on, the first image appears after 1.4 s and the final one at 6.0 s.
- **Large patches (Ryzen 9 9950X).** The randomized solver's products are in 32-bit floats,
  summed over blocks in 64-bit. Each product, and the column sums, is split into runs of its
  result, one core each, rather than faer spreading every product over every core. On a 2048²
  lattice with 34,759 patches of 125 x 125 (`pca_tool patch ... min_distance=6 sigma=1.8`):

  | | faer over every core | Runs, one core each |
  |---|---|---|
  | 4 threads | 4.4 s | 3.0 s |
  | 32 threads | 10.3 s | 2.5 s |

  The two images differ by 5e-5 at most on a spread of 50; the singular values by 2e-9.
  `STAGES=1` makes `pca_tool patch` print each stage's time.

### Spectrum-image PCA against HyperSpy

Four real Velox EELS cubes (40 x 120 and 128 x 128 scans, 2048 channels), plus a synthetic cube
with 4 known components. HyperSpy used `normalize_poissonian_noise=True` and its full SVD.

| Check, exact solver | Worst of all 5 cubes |
|---|---|
| Singular values, top 32 (relative error) | 5e-14 |
| Spectra and maps, top 32 (1 minus match) | 1.4e-13 |
| Signs of the top 10 components | all the same |
| Rebuilt cube at 3, 10, 25 components (error relative to the data's standard deviation) | 4.8e-7 |

| Cube | HyperSpy | Rust, 4 threads | Auto components | HyperSpy elbow |
|---|---|---|---|---|
| 40 x 120, range 1 | 1.5 s | 0.44 s | 4 | 4 |
| 40 x 120, range 2 | 1.5 s | 0.44 s | 4 | 4 |
| 128 x 128, range 1 | 4.1 s | 0.69 s | 5 | 5 |
| 128 x 128, range 2 | 4.1 s | 0.71 s | 3 | 3 |
| Synthetic, 4 true components | 0.15 s | 0.03 s | **4** | 5 |

**Memory:** a generated 1024 x 1024 x 1024 cube (4 GB as float32) with a 1 GB limit peaked at
206 MB, took 33 s on 4 threads, and found its 5 true components.

## Known gaps

- **Automatic component count on real EELS is not validated.** The noise-edge estimate works on
  synthetic Poisson data but gives absurd counts on all four real cubes (307 to 1370), so `Auto`
  falls back to HyperSpy's elbow there. The elbow gave 3 to 5, with no ground truth to confirm
  it, and it can miss weak real components.
- **The randomized solver is inaccurate for spectrum images beyond the strongest components.**
  Rebuild error reached 1.0% at 3 components, 7.3% at 10 and 11.5% at 25. `Auto` uses the exact
  solver whenever it fits the memory limit (up to about 9,400 channels at the default 4 GB).
- At automatic component counts, patch-PCA results differ from the Python app by 5 to 13%,
  for the reason above.
- Not tested: EDS spectrum images. No GPU path.
- Data is held as float32, so integer counts above 16.7 million lose precision.
- NaN or infinite values are refused with an error.
- `HS_load/20251009 2339 SI 10 nm.emd` could not be opened: the file is shorter than its header
  says.

## Running the checks

On Windows only. The Python checks are in `verify/pca/` at the top of the project, listed with
the others in [verify/README.md](../../verify/README.md). They read sample images and spectrum
images from folders beside this project, and the Python app's code (`../Patch_PCA_denoise`); the
paths are in `make_inputs.py` and `common.py`. Their data goes to `pca_core_out` in the
temporary folder. `common.py` looks for `pca_tool` under `CARGO_TARGET_DIR` (outside any synced
folder; `C:\STEM Viewer\build` when unset).

```
set "CARGO_TARGET_DIR=C:\STEM Viewer\build"
cargo test -j 4 --release
cargo build -j 4 --release -p fsb_devtools --bin pca_tool
cd ../../verify/pca
python make_inputs.py                 # exports the test data
python check_peaks.py                 # 4096² images and awkward cases
python check_peaks.py --rust-16k      # adds the 16k Rust-only timing
python check_peaks.py --python-8k     # adds the 8k comparison; Python takes over 8 minutes
python check_patch.py haadf_k12 bf_k12 small_k12 subpix_k12 passes_k12 fine_k12 multi2 multi3_k10
python check_patch_4k.py
python check_si.py cube17_0           # also cube17_1, cube4_0, cube4_1, synth
```

Run Python from an activated conda environment, or with its `Library\bin` folders on `PATH`.
