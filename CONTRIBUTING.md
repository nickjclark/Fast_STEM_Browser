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
| `crates/devtools/` | Timing runs and checks on real files (built only on request) |
| `verify/` | Checks against the Python app, HyperSpy and other Python libraries |

See [docs/code_map.md](docs/code_map.md) for details.

## Adding a filter

Implement the `Filter` trait (`crates/engine/src/layers/filters.rs` has short examples; Patch-PCA,
the FFT peak mask and Strain (GPA) are in `pca_layer.rs`, `bragg.rs` and `gpa.rs`) and add one line
to `Registry::builtin` in `crates/engine/src/layers/mod.rs`. Its controls, previews, caching and
cancelling then work without further code. Slow filters (Patch-PCA, Noise2Void) use the same trait
with `slow()` and `iterate()`; `crates/engine/tests/layers.rs` checks this with a fake slow filter
that is in no menu. A filter that changes the image's size implements `output_info` and
`apply_plane` (`layers/geometry.rs`).

## Tests

```
cargo test
```

This builds and tests everything but `crates/devtools`. `cargo test --workspace` builds the
timing and check programs there too.

Tests generate their own data. Two tests are marked `#[ignore]`: the real Noise2Void trainer
(`crates/engine/tests/n2v.rs`, with `STEM_N2V_TRAINER` naming the program) and the add-on's
download (`crates/engine/tests/n2v_addon.rs`, about 200 MB). Run them with
`cargo test -p fsb_engine -- --ignored`.

The trainer is outside the workspace and has its own tests: see
[crates/n2v_train/README.md](crates/n2v_train/README.md). The checks against the Python
app, HyperSpy and other Python libraries are in `verify/`, one line each in
[verify/README.md](verify/README.md). They are run only when the maths they cover changes, and
read sample files kept outside the project.

## Timing

The timing programs, and the programs that check the engine on real files, are in
`crates/devtools/src/bin/`, one per file; each says how to run it at the top. They are left out
of `cargo build` and `cargo test`; build one with
`cargo run --release -p fsb_devtools --bin <name> -- <arguments>`. On
Windows the viewer gets its memory from mimalloc: a timing program measures what the viewer does
only if it does too, with the lines marked "Memory from mimalloc" in `layers_bench.rs`
(the allocator, and `fsb_engine::tune_memory()` first in `main`).
Switches for comparing paths on one computer:

| Variable | Effect |
|---|---|
| `RAYON_NUM_THREADS=N` | Use N threads |
| `STEM_NO_GPU=1` | 4D PCA and NMF on the processor, not the graphics card |
| `STEM_4D_BIN=N` | Hold a 4D file binned at least N x N, with the full-size copy packed beside it (to test that on a small file; `--bench-4d` in `docs/viewer.md`) |
| `STEM_FFT_THREADS=N` | FFTs on at most N threads (8 by default; `fft_speed`) |
| `N2V_FLOAT32=1` | Noise2Void in float32, not bfloat16 |
| `FOURD_HANDLES=1` | 4D files read through file handles, as from a share (`fourd_check`) |

## Style

- Formatting is manual; `rustfmt.toml` disables `cargo fmt`. Match the surrounding code.
- Keep UI text short. Explanations belong in [docs/viewer.md](docs/viewer.md).
- Update the docs with user-facing changes.
- Never commit microscope data.

## Pull requests

Branch from `main` and open a pull request. One change per pull request.

Anything given to other people is built with the scripts in `scripts/` (see the build notes),
which remove the builder's folder paths from the programs.

Releases: [docs/releasing.md](docs/releasing.md).
