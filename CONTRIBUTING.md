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

Known failure: `tool_plots::tests::clicking_a_component_image_gives_its_number`.

## Style

- Formatting is manual; `rustfmt.toml` disables `cargo fmt`. Match the surrounding code.
- Keep UI text short. Explanations belong in [docs/viewer.md](docs/viewer.md).
- Update the docs with user-facing changes.
- Never commit microscope data.

## Pull requests

Branch from `main` and open a pull request. One change per pull request.

Releases: [docs/releasing.md](docs/releasing.md).
