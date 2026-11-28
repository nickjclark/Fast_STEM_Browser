# Second audit, 28 Nov 2026: the smaller crates, the tests and examples, the build and release files

pca, gpu, save, colormaps, n2v_train; tests and examples across the workspace; Cargo.toml files, scripts/,
`.github/workflows/release.yml` and the build docs. Read-only, by one reviewer; nothing in the first review is
repeated. Traced / Read / Possible as in the first review. Line numbers as of mid-afternoon 28 Nov.

## Bugs

1. **A trainer built before today makes Noise2Void denoising wait for ever in the new viewer.** Since
   `96942e5` the client waits for a reply carrying its own request number; older trainers never send one, and
   nothing checks the trainer matches (`ready`'s version is 0.0.0 everywhere). Old trainers stay in place:
   `build_linux.sh:72-77` copies `n2v_train` only when built and `install_linux.sh:28-32` installs whatever is
   there; `build_share.ps1:72-74` only warns, then `:87-93` passes an old `release\n2v_train.exe` as clean. The
   Load model preview passes `&|| false` as its stop, so that thread never ends. Fix: a protocol number in
   `ready`, refused on mismatch; scripts delete a trainer they didn't build; the preview gets a real stop. Traced.
2. **Save model writes over the user's file in place**: the trainer does `std::fs::write(path, ...)`
   (`n2v_train/src/lib.rs:89`), so a full disk, a dropped share or a killed trainer leaves a cut-short file.
   Paths go through `to_string_lossy`. Fix: `session.save(None)` and `save_core::safe::write_atomic`; load from
   bytes. Traced.
3. **The Windows share check can't see a non-ASCII folder or user name**: `build_share.ps1:89` decodes with
   `[Text.Encoding]::ASCII`, so `C:\Users\José` never matches. Decode as UTF-8. Traced.
4. **The release workflow publishes without running a test**; the trainer's tests are outside the workspace.
   Add a test job that `release:` needs. Read.

## The rest

5. **save_core's safety checks are never run by `cargo test`**: they live in `examples/roundtrip.rs:795-943`
   and exit 0 on FAIL. Move them to `crates/save/tests/safety.rs`; add Unicode, read-only, missing-folder
   cases; `safe.rs:121-131` builds the `\\?\` path through `to_string_lossy`.
6. **GPU: the many-piece path is never tested** (`gpu/lib.rs:685-728` is always one piece): the path a 17 GB
   matrix takes. Make the piece size a parameter for the test.
7. **GPU: two products at once on one `Matrix` would corrupt each other** (`lib.rs:425-429`, `:589-591`,
   `:629`); no path reaches it today. A `Mutex<()>` held through `mul`/`mul_t`. Latent.
8. **The save example's real-file checks test a copy of the metadata code** (`roundtrip.rs:332-558` vs
   `export.rs:252-401`, which has since gained the size guards).
9. **pca_core's searching route is used only by tests and the command-line tool**; the README says
   otherwise; `lattice.rs:35` `par_chunks_mut(0)` panics when the bin factor exceeds the width (a pixel size in
   metres labelled nm).
10. **Patch-PCA's two run functions repeat three pieces** (`patch.rs:786-794` = `:858-866`, `:683-688` =
    `:868-873`, `:804-818` ≈ `:877-891`).
11. **The Mac and Linux build scripts repeat ~42 lines** (`build_mac.sh:16-63` ≈ `build_linux.sh:17-70`);
    `build_share.ps1` defaults to this PC's folders and builds against cu128 while the workflow uses the CPU
    package.
12. **Model files have no format number, and loading runs every training check** (`model.rs:133-155`,
    `:194`): a tightened training rule would make old models unloadable even for denoising. No test of
    `to_bytes`→`from_bytes`.
13. **Versions set by hand in seven places**, nothing checks them against the tag.
14. **Docs out of step**: CONTRIBUTING still lists the test fixed today; Mac trainer said untested though
    every release builds one; `pca/README.md:168`'s `set CARGO_TARGET_DIR="..."` is broken; code_map omits
    `pca_core::par`.
15. **Patch-PCA's block products still ask for every core** (`decomp.rs:346`, `:383`, `:518`: `Par::rayon(0)`).
    Use `par::par_for`. Possible.
16. **GPU `mul` and `mul_t` are the same 35 lines**; `fill_into` starts `available_parallelism()` OS threads at
    normal priority per piece, ignoring the 4D pool.
17. **save: `to_f32`/`to_f64` and `copy_block`/`place_block` written twice each.**
18. **Export memory is larger than thought**: a 16k² float image saved as 16-bit TIFF needs ~3.5 GB beyond
    the viewer's copy (`model.rs:184-195`, `tiff.rs:304-325`, `:261-280`, `render.rs:134-164`).
19. **Engine tests repeat their set-up** (three Velox EMD writers, two `wait_until`, eight RNGs);
    `app/examples/draw_speed.rs` compiles `src/view.rs` a second time.
20. **Duplicate dependencies**: png 0.17 in the app only for the dev screenshot (save uses 0.18);
    `debug = false` is the default.
21. **save_core public items unused** (`to_dib`, `HDF5_FORMAT_NAME`, `HDF5_EXTENSION`, `clipboard_image`).
22. **"reflect" means two edge rules** (`dsp.rs:48` scipy reflect; `peaks.rs:366` numpy reflect).
23. **Patch-PCA copies every channel's final image twice** (`patch.rs:817`, `:889`).
24. **Trainer odds and ends**: `full_float32` not panic-safe (TF32 stays off after a caught OOM); a panic used
    to report "not enough GPU memory"; `no_oom` swaps the process-wide panic hook.
25. **Workflow hygiene**: all jobs get `contents: write`; libtorch zips unchecked; no Rust cache.

## Overall

The crates are careful (worded errors, atomic saves, NaN refused, bounds checked, GPU falls back). The weak
points are at the boundaries: trainer and viewer versions, the three build scripts and the workflow, and
bombproof checks that live in examples and Python scripts instead of `cargo test`.
