# Working on the viewer

## Set up

Install Rust (https://rustup.rs; on Windows, Visual Studio Build Tools with C++ first) and clone
the repository. If your copy is in a synced folder (Dropbox, OneDrive, iCloud), set the
environment variable `CARGO_TARGET_DIR` to a folder outside it: Rust's build folder holds
gigabytes rewritten on every build, and syncing it breaks builds.

The per-system notes are in `docs/windows_build.md`, `docs/mac_build.md` and
`docs/linux_build.md`.

## The code

A Cargo workspace:

| Folder | What it is |
|---|---|
| `app/` | The window: everything drawn on screen (egui) |
| `crates/engine/` | File reading, thumbnails, layers and filters, 4D-STEM, spectrum images. No window code |
| `crates/pca/` | Patch-PCA and spectrum-image PCA |
| `crates/save/` | Saving and exporting |
| `crates/colormaps/` | Every colour map |
| `crates/gpu/` | Large matrix products on the graphics card (wgpu) |
| `crates/n2v_train/` | The Noise2Void trainer: a separate program, outside the workspace, built against libtorch |

`docs/code_map.md` says where to look for each part.

## Tests

```
cargo test --workspace
```

The tests make their own small files, so no microscope data is needed. Some tests are marked
`#[ignore]`: they need the Noise2Void trainer and libtorch, or download from pytorch.org. Run
them with `cargo test -- --ignored` when you change that part. The trainer has its own tests,
run from `crates/n2v_train` with `LIBTORCH` set (see its README).

Known failure: `tool_plots::tests::clicking_a_component_image_gives_its_number` in `app` fails at
the moment (listed in `TODO.md`).

The `examples/` programs and the `verify/` and `scripts/` Python checks compare results against
real microscope files and other programs (HyperSpy, the earlier Python app). They expect sample
files in folders beside the project, so most changes don't need them.

## How the code is kept

- The layout is kept by hand, not by `cargo fmt`: `rustfmt.toml` turns it off, so formatting on
  save in an editor changes nothing. Follow the code around your change.
- Text in the window is short, like labels in any program: names, numbers, brief status and
  error messages, no explanations or tooltips. What things do goes in `docs/viewer.md`.
- When you change what the user sees or does, update `docs/viewer.md`; when you move code, update
  `docs/code_map.md`.
- Options tried and dropped stay in the docs, marked "set aside" with the reason.
- Never commit microscope data. `.gitignore` covers the usual formats; tests make their own files.
- Python scripts that edit files open them with `encoding='utf-8', newline=''`, so line endings
  don't change (the repository uses LF everywhere).
- Builds given to other people come from `scripts/build_share.ps1`, `scripts/build_mac.sh` or
  `scripts/build_linux.sh`, which remove the builder's folder paths from the programs.

## Sending changes

Work on a branch and open a pull request against `main`. Say what the change does for the user,
and how it was checked. Keep each pull request to one change.
