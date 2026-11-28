# Contributing

## Setup

Install [Rust](https://rustup.rs) and clone the repository. If the clone is inside a synced
folder (Dropbox, OneDrive, iCloud), set `CARGO_TARGET_DIR` to a directory outside it.

## Project layout

| Path | Contents |
|---|---|
| `app/` | GUI (egui) |
| `crates/engine/` | File readers, thumbnails, filters, 4D-STEM, spectrum images |
| `crates/pca/` | Patch-PCA and spectrum-image PCA |
| `crates/save/` | Saving and export |
| `crates/colormaps/` | Colour maps |
| `crates/gpu/` | GPU compute (wgpu) |
| `crates/n2v_train/` | Noise2Void trainer (separate program, requires libtorch) |

See [docs/code_map.md](docs/code_map.md) for details.

## Tests

```
cargo test --workspace
```

Tests generate their own data. Tests marked `#[ignore]` need the Noise2Void trainer or network
access: `cargo test -- --ignored`.

## Timing

The timing programs are in `crates/engine/examples/` (each says how to run it at the top).
Switches for comparing paths on one computer:

| Variable | Effect |
|---|---|
| `RAYON_NUM_THREADS=N` | Use N threads |
| `STEM_NO_GPU=1` | 4D PCA and NMF on the processor, not the graphics card |
| `STEM_NO_AVX2=1` | 4D products without AVX2 |
| `STEM_FFT_THREADS=N` | FFTs on at most N threads (8 by default; `examples/fft_speed.rs`) |
| `N2V_FLOAT32=1` | Noise2Void in float32, not bfloat16 |
| `FOURD_HANDLES=1` | 4D files read through file handles, as from a share |

## Style

- Formatting is manual; `rustfmt.toml` disables `cargo fmt`. Match the surrounding code.
- Keep UI text short. Explanations belong in [docs/viewer.md](docs/viewer.md).
- Update the docs with user-facing changes.
- Never commit microscope data.

## Pull requests

Branch from `main` and open a pull request. One change per pull request.

Releases: [docs/releasing.md](docs/releasing.md).
