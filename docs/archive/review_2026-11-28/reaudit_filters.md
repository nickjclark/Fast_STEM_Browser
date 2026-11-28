# Second audit, 28 Nov 2026: the filters and layer stack (crates/engine/src/layers, columns, measure, lattice)

Read-only, by one reviewer; nothing in the first review (`filters_fft.md`) is repeated. Traced / Read /
Possible as in the first review. Paths relative to `crates/engine/src/`. Line numbers as of commit 9c3d9ea.

## Bugs

1. **Patch-PCA's and scan-line correction's stored results each hold one entry, shared by every layer,
   video run and save.** `pca_layer.rs:116-120` (`fit`, `peaks`), `:142`, `:373-380`, `:506-517`, `:535`;
   `filters.rs:457-459`, `:598-600` (`ScanLines::last`). The registry holds one filter object per filter and
   every layer refers to it ("Add a second pass" too, `app/src/layers_ui.rs:1076-1077`). With two Patch-PCA
   passes, pass 1's Components views fall back to the sample patches; changing pass 1 fits again from scratch
   (0.2-13 s); switching passes redoes the FFT spacing and flattening. A video run or save replaces both
   entries every frame. `Fit.input` keeps a full-size image alive. Fix: keep the last 3 (as `MAINS_KEPT`),
   `Fit.input` a `Weak`. ~25 lines. Traced.
2. **Four unit tables disagree**: `layers/mod.rs:67-78` (`ImageInfo::nm_per_px`), `measure.rs:31-41`,
   `lib.rs:46-54` (`fmt_len`), `save/src/render.rs:110-118`. Only measure.rs trims and knows "Å" as U+212B and
   "angstrom": for such a file measuring reports nm while the filters treat the image as uncalibrated (FFT
   filter cut-offs in px, Patch-PCA's automatic patch size falls back, Wiener's chart in cycles per pixel).
   Fix: one `nm_per_unit`. Read.
3. **A result of the wrong size from any filter takes down the stack and blames the first layer**
   (`engine.rs:650-652`: `Plane::new` panics on a length mismatch outside `guarded`; `show_after_crash`
   blames the first enabled layer, `:950`; same in `video.rs:449`). Fix: check the length and make it that
   layer's error. ~4 lines. Traced.
4. **The FFT view turns any bin holding a NaN or inf pixel into 0 with the mean left in**
   (`fft_view.rs:388-397`): a black hole whose edges ring across the FFT; the lattice FFT counts such pixels as
   the mean (`lattice.rs:157-165`), so they disagree. Read.
5. **A flat image above ~16.8 million gets an empty contrast range** (`engine.rs:714`, `loader.rs:171`:
   `lo + 1.0` rounds back to `lo` in f32 above 2^24); the Display section divides by zero
   (`app/src/display.rs:368`). Fix: `lo + lo.abs().max(1.0) * 1e-6`. Read.
6. **A settings file or calibration can hang or overflow**: (a) Bragg's per-object radius unlimited
   (`bragg.rs:89`) and `stamp_discs` never checks Stop (`spectral.rs:798-839`): a saved radius of 1e6 loops
   ~1e13 times. (b) `fft_view::bin_factor` has no upper limit (`:128`): a scale in metres labelled nm bins by
   ~1.5e8; absurd scales overflow `(i+1)*bin` and `bin*bin` (`:389`, `:394`). Possible.

## The rest, by value

7. **The filter check covers one size at defaults** (`filter_check.rs`, 96x80; `bad_pixels.rs` one NaN). One
   test over every registered filter: sizes 1x1, 1x7, 7x1, 2x3, 17x13, 257x1; constant 0, constant 3e9, ramp,
   NaN at 16383, all NaN, +-inf; defaults, every number at its min and max, every choice; inside
   `catch_unwind`, w*h finite values or a message. ~70 lines.
8. **Wiener, ABSF and Bragg: the periodic/smooth split needs no full FFTs of its own**
   (`spectral.rs:185-212`, `:411-426`): FFT(p) = X - V/d, and V from two 1-D FFTs of the edge differences, so
   9 full FFTs become 5; same output to rounding; about 40 % of these filters' time (estimate); lowers peak
   memory too. ~40 lines, medium risk. Traced (path); estimate.
9. **Display statistics computed and stored in many places**: `engine::display_stats` (`:708-723`) =
   `loader::loaded_from` (`:166-178`); the (sorted, hist, hist_range) trio in five structs; `percentile`
   twice; full sorts for one or two values in `dsp::robust_range` (`:579`), `count_levels` (`:471`),
   `columns::Candidates::find` (`:141`), `save::render::percentiles`. One `stats` module. ~-50 lines.
10. **Two ways of snapping a click to an FFT spot**: `spectral::SpotMap` (`:636-720`) for rulers, and
    `lattice::FftMap::snap` on a second FFT for Bragg (`app/src/layers_ui/bragg_ui.rs:301`);
    `FftMap::from_magnitude` (`lattice.rs:200`) exists for this. ~-120 lines, 64-100 MB. Medium risk.
11. **lattice.rs mixes four jobs** (spot map `:68-480`, least squares `:753-955`, fit `:957-1497`, twist/moiré/
    search `:1499-1692`): split into `lattice/{map,lsq,fit,search}.rs`; `twist`'s doc on `lattice_spots`;
    `predicted` and `lattice_spots` list the same reflections.
12. **The crate's general FFT code lives in `spectral.rs`**; `real_plan`, `complex_plan` (`:32-54`) and
    `Dct::get` (`dsp.rs:710`) put never-emptied stores in front of planners that already cache;
    `scanline.rs:97`, `:188` make a planner per call. One `crate::fft` module.
13. **Spectrum helpers three times** (`spectral.rs:460`, `:591`, `mains.rs:696`); `lattice.rs:173-181` and
    `fft_picture` (`spectral.rs:733`) build the centred picture in the slow order.
14. **Window functions copied**: `lattice::window_weights`/`window_lobe` (`:98-119`) copy
    `fft_view::Window::weights`/`lobe` (`:63-97`); six more hand-built Hann windows; `scanline.rs:198`
    computes ~262k cosines per call.
15. **ABSF and Wiener compute the ring background twice** (`spectral.rs:502`, `:589`).
16. **Mains: ~200 tiny parallel steps per measurement** (`mains.rs:358`, `:333`, 9 calls at `:399-401`): the
    faer-stall pattern; run them in sequence and parallelise over nulls and harmonics. Possible.
17. **Wiener and ABSF are two copies of one filter** (`filters.rs:302-374`; `spectral.rs:549-577`). ~-45 lines.
18. **fft_view.rs near-duplicates**: `as_loaded`/`polar_loaded`, `levels`/`polar_levels`, `reduced`/`reduced_any`.
19. **measure.rs: `stats` is `stats_where` with every pixel** (`:337-375`). ~-35 lines.
20. **Non-local means inner loop** (`restore.rs:446-457`): a running vertical sum; ~10-20 %. Possible.
21. **Dead code**: `spectral::fft_picture` (`:724`), `spectral::bragg` (`:751`), `SpotMap::new`/`snap`
    (`:669-684`) test-only; `PatchPca::apply` (`pca_layer.rs:469`) uncalled.
22. **Four linear solvers**: `dsp::solve` (`:932`), `mains::solve` (`:655`), `scanline::solve3` (`:158`),
    `lattice::invert`.
23. **Edge mirroring and the NaN check three times each**: `dsp::reflect`, `spectral::reflect` (`:336`),
    `measure::smooth`'s `fold` (`:217`); `require_finite`/`require_finite_for` (`filters.rs:175-190`),
    `bragg.rs:151`.
24. **Patch-PCA's live Peaks view builds the whole settings struct** (`pca_layer.rs:384` → `system_ram()`
    `:212`): a `sysctl` process per update on a Mac.
25. **Test helpers repeated**: ~7 random generators, ~10 synthetic images, a two-line filter set-up ~15 times.
26. **Test time limits about one Windows time slice** (`tests/layers.rs:238`, `:336` <20 ms, `:579` <40 ms,
    `:425` <200 ms): can fail on a busy PC with no bug. Possible.
27. **A throwaway request rebuilt every frame** (`engine.rs:337`, `:385`, `:410`).
28. **`video::process_plane` keeps every level's image for the whole stack** (`video.rs:423`, `:458`): 64 MB
    per layer per frame at 4k during videos and saves.
29. **Misplaced comments**: `pca_layer.rs:217`, `spectral.rs:1-2`; code_map's "A filter" row omits `dsp.rs`,
    `restore.rs`, `spectral.rs`.
30. **`ImageInfo` from a loaded image built in four places in the app.**

## Overall

The calculations are careful (edges match scipy, previews scaled, many numerical tests). The weak points are
structural: state kept inside the one shared filter object as single-entry stores; the same FFT, statistics
and window code rewritten per module (four spot finders, three centring loops, eight Hann windows, five copies
of the statistics trio, four unit tables); bombproofing resting on tests at one image size. About 600 lines
could go.
