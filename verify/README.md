# Checks against other programs

These compare this program's numbers with the earlier Python app (Patch-PCA denoise), HyperSpy,
SciPy, scikit-image, tifffile, Pillow and ImageJ. They were run when each part was written and
are run again only when the maths or the file handling they cover changes. They are not part of
`cargo test`.

Most read sample files kept beside the project folder (never committed) and skip files that are
kept online only. They need a Python with numpy; the others they import are named at the top of
each file. The Rust tools they call are in `crates/devtools`, one program built with
`cargo build --release -p fsb_devtools`, which puts it in the `release` folder of
`CARGO_TARGET_DIR`; its first argument names the tool (`fsb_devtools layers_dump ...`). The commands below are run from the project folder.

## Filters and the engine (`engine/`)

| Check | Compares | Run |
|---|---|---|
| `check_filters.py` | Every filter's output on a crop of a real image with SciPy, numpy and scikit-image | `fsb_devtools layers_dump <image> <folder>`, then `python engine/check_filters.py <folder>` |
| `check_mains.py` | The mains-noise correction on a real DM4 with the Python proof of concept's own measures | `fsb_devtools mains_eval <image.dm4> <out.f32>`, then `python engine/check_mains.py <image.dm4> <out.f32>` |
| `spectrum_check.py` | The spectrum-image engine (sums, windows, PCA) with `velox_emd.py` and HyperSpy | `fsb_devtools spectrum_check <folder> <crop> <file.emd>...`, then `python -I engine/spectrum_check.py <HS_load folder> <folder>` |
| `fourd_nmf_check.py` | 4D NMF (Poisson-scaled) with HyperSpy's: misfits and the components matched one to one | `DUMP=<folder> BINS=4 fsb_devtools fourd_reduce_check <file.hdf5> <components>`, then `python -I engine/fourd_nmf_check.py <file.hdf5> <folder>` |
| `element_map_check.py` | The Element map box on an EDS file with HyperSpy's integration window (the counts read with h5py) | `fsb_devtools element_map_check <folder> <file.emd> <elements>...`, then `python -I engine/element_map_check.py <file.emd> <folder> <exspy xray_lines.json>` |
| `tiff_reference.py` | Writes tifffile's reading of a folder of TIFFs, which the TIFF test then compares with this program's | `python engine/tiff_reference.py <folder>`, then `TIFF_TEST_DIR=<folder> cargo test -p fsb_engine --test tiff` |
| `npy_reference.py` | numpy's reading of a folder of `.npy` files (and arrays of every type and order it writes there), which the NumPy test then compares with this program's | `python -I engine/npy_reference.py <folder>`, then `NPY_TEST_DIR=<folder> cargo test -p fsb_engine --test npy` |
| `blosc_files.py` | Writes the small Blosc-compressed 4D files (every codec, byte and bit shuffle) in `crates/engine/tests/blosc`, made by c-blosc, which the 4D tests read | `python -I verify/engine/blosc_files.py crates/engine/tests/blosc` |

## Patch-PCA, spectrum-image PCA and peak search (`pca/`)

Windows only. They read sample images and spectrum images from folders beside the project, and
the Python app's code from `../Patch_PCA_denoise` (paths in `make_inputs.py` and `common.py`).
Their data goes to `pca_core_out` in the temporary folder. Results are in
[crates/pca/README.md](../crates/pca/README.md).

| Check | Compares |
|---|---|
| `make_inputs.py` | Writes the test images and cubes for the others; run it first |
| `check_peaks.py` | Peak positions and time with SciPy and scikit-image (`--rust-16k`, `--python-8k` add larger sizes) |
| `check_patch.py <cases>` | Patch-PCA, one channel and several, with the Python app and with numpy's exact SVD |
| `check_patch_4k.py` | One full 4096 px Patch-PCA with the Python app |
| `check_si.py <case>` | Spectrum-image PCA with HyperSpy's decomposition (`cube17_0`, `cube17_1`, `cube4_0`, `cube4_1`, `synth`) |

```
cargo build --release -p fsb_devtools
cd verify/pca
python make_inputs.py
python check_peaks.py
python check_patch.py haadf_k12 bf_k12 small_k12 subpix_k12 passes_k12 fine_k12 multi2 multi3_k10
python check_patch_4k.py
python check_si.py cube17_0
```

## Saving (`save/`)

| Check | Compares | Run |
|---|---|---|
| `check.py` | Files written by `roundtrip` (HSPY, TIFF, PNG, CSV) read back with HyperSpy, h5py, tifffile and Pillow | `fsb_devtools roundtrip <folder> synth\|real\|export\|speed`, then `python -B save/check.py <folder> <same word>` |
| `imagej_check.groovy` | The exported TIFFs opened with ImageJ's own reader | With Fiji's `ij`, `groovy` and `groovy-json` jars and `-Djava.awt.headless=true` |
| `check_save.py` | File > Save on a real DM4, a DM stack and a multichannel EMD, loaded back with `hs.load` | `python save/check_save.py <fast_stem_browser or fsb_devtools> <empty folder>` |

More on `roundtrip` in [crates/save/README.md](../crates/save/README.md).

## Noise2Void

The trainer's checks stay in `crates/n2v_train/check/`: `tests/ops.rs` reads its reference values
from `check/ref/`, written by `check/make_reference.py` from n2v_stem. See
[crates/n2v_train/README.md](../crates/n2v_train/README.md).
