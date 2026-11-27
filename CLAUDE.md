# Working notes for this project (read me first)

Open-source STEM image viewer and workbench in Rust, plus new features
(Noise2Void). A ground-up rebuild of an earlier Python app (Patch-PCA denoise),
not a clone: extensible, very fast, with a logical layout. The Python app is
the reference for behaviour and numbers only.
See `PLANNING.md` for the decisions so far, the test results, the build
order. The status, the open decisions and the full to-do list are in `TODO.md`.
How to build, test and contribute: `CONTRIBUTING.md`.

Code layout: `app/` (the viewer's window), `crates/engine/` (file reading,
thumbnails, layers, filters, 4D-STEM, spectrum images), `crates/pca/`,
`crates/save/`, `crates/colormaps/` (every colour map), `crates/gpu/` (large
matrix products on the graphics card), `crates/n2v_train/` (the Noise2Void
trainer, a separate program). Where each part is: `docs/code_map.md`.
The user manual is `docs/viewer.md`;
build notes are `docs/windows_build.md`, `docs/mac_build.md` and
`docs/linux_build.md`, build scripts in `scripts/`. Dated notes and reviews
are in `docs/archive/`.

## Rules for everyone
- The code's layout is kept by hand: `cargo fmt` is turned off in `rustfmt.toml`.
- Python edit scripts open files with `encoding='utf-8', newline=''`, so line
  endings don't change.
- Microscope data is never committed. Tests make their own small files; checks
  against real files read them from outside the project.
- Rust's build folder must not be inside a synced folder (Dropbox, OneDrive,
  iCloud): set `CARGO_TARGET_DIR` to a folder outside it.
- Write plainly: say what the user will see and do, not internal names. Labels
  and tooltips short; explanations go in the docs.
- Keep the docs up to date. Don't delete options that were set aside: mark
  them "set aside" with the reason, as test results may send us back.
- Anything given to other people is built with the scripts in `scripts/`,
  which remove the builder's folder paths from the programs.

Personal notes (preferences, machines, sample-data folders) go in
`CLAUDE.local.md`, which is not committed.
