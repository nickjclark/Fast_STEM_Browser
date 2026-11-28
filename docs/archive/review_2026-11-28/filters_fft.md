# Review: image processing in the engine

Read-only review at commit `4b25e49`. Nothing was changed, built or run, and every cost is an
estimate from the code. Area covered: `crates/engine/src/layers/` (mod.rs, engine.rs, filters.rs,
dsp.rs, spectral.rs, bragg.rs, mains.rs, scanline.rs, fft_view.rs, video.rs), `lattice.rs`,
`columns.rs`, `measure.rs`, `export.rs` and `crates/colormaps/`. `pca_layer.rs` and `restore.rs`
were read only where the reviewed code calls into them.

Items already listed in `docs/archive/audit_2026-11-23_engine.md`, `docs/archive/audit_2026-11-26.md`,
`docs/archive/review_2026-11-23.md` or `TODO.md` are left out: H1 (noise scaling), the 9 FFTs of
Wiener/ABSF, the FFT filter's repeated DCT, Bragg's early return, A17, B7/B8 thread and memory caps,
L2, Patch-PCA sharing the pool, FFT plans per call in scan-line and centre of mass, and cached FFT
magnitudes.

How sure each finding is:
- **Traced**: the code path was followed.
- **Read**: from reading the code, without following every path.
- **Possible**: plausible, not shown.

Severity is one of bug, speed, memory or tidy.

---

## Ranked summary

1. **M1. Slow-layer results are never freed when you leave an image** (`engine.rs:771`, `:193`).
   Every copied Patch-PCA keeps its full-size result for the whole session, outside the 4 GB
   budget: about 64 MB per 4k image visited. memory · Traced
2. **S1. Scan-line correction is several times slower than it needs to be** (`scanline.rs:284-306`, `:241-247`, `:312-346`).
   Each of its 10 passes reinterpolates every pixel through 4 integer divisions, and its
   correlations are scalar sums. That is about 10-20 s of single-core work at 4096², roughly 5-10 s
   on a 4-core PC. speed · Read
3. **B1. A result for old settings can be shown as the finished one** (`engine.rs:320-325`, used by `layers_ui.rs:956`, `:692-705`).
   A result published just before a settings change is still collected afterwards and shown as
   final. The Stop button and progress bar then disappear for the new full run. bug · Traced
4. **S2. Video Channel mix re-reads the other channels at every run** (`video.rs:224-231`, `:387-402`).
   Each restart (every slider release) reads up to 2 GB per weighted channel from disk before
   frame 1, outside the video budget. speed/memory · Traced
5. **B2. One NaN pixel can empty Patch-PCA's peak search** (`columns.rs:122`, via `pca_layer.rs:141`).
   `columns::flatten` blurs with no NaN check. At spacings above about 12 px the blur goes through
   the DCT, so the whole flattened image becomes NaN and the peaks are silently wrong or missing.
   bug · Read
6. **S3. Mains does its correlations one value at a time, and re-measures on every Strength change** (`mains.rs:158-166`, `filters.rs:878`, `mains.rs:927-937`).
   `dot_into` is a scalar f32 reduction, so the compiler can't vectorise it, even in the AVX
   builds. Each Strength change also repeats a full segment-shift pass just for the "left" note.
   speed · Read
7. **B3. A thin FFT region can show a white FFT** (`fft_view.rs:584`, `:488-504`, `:761`).
   The FFT view's centre disc is a circle sized by the region's shorter side, so on a thin region
   it covers the whole FFT. The limits fall back to 0..1, so the picture is white, and clicks
   inside the disc find no spot. bug · Traced
8. **S4. Each new Peak distance sorts a million samples** (`columns.rs:141-144`).
   `Candidates::find` fully sorts about 1M samples, single-threaded, for a background level that
   doesn't depend on the distance: about 60 ms per step while dragging. speed · Traced
9. **S5. The 2× FFT padding is averaged away on screen** (`fft_view.rs:144-147`, `:457-477`).
   For images of 2048 px or more, the padded 4096² FFT is reduced back to 2048² for display. That
   costs about 4× the transform and 64 MB per FFT for a picture that looks unpadded. speed · Read
10. **B4. On an image with NaN pixels, Mains does nothing and says "below noise"** (`dsp.rs:419-425`, `mains.rs:170`).
    `np_median` can return NaN when its input has NaN, so Mains' normalised image becomes all NaN.
    bug · Traced (np_median), Possible (how often)
11. **S6. Images of 1.3-1.6 MP shown whole are filtered twice** (`engine.rs:684-696`, `:874-913`).
    The "region preview" covers the whole image at full resolution and is cached under a different
    key, so the full run repeats it. speed · Traced
12. **S7. Gaussian-shaped Local entropy costs window² per pixel** (`dsp.rs:615-651`).
    That is about 2,600 steps per pixel at window 51: 3-6 s at 4k on 16 cores, 30 s or more on 2
    pool threads, with no progress shown. speed · Read
13. **W1. Work started from plain threads runs on rayon's global pool** (`layer_tools.rs:210-214`, `bragg_ui.rs:297-301`).
    The tool-data thread and Bragg's FFT map both do this. That pool uses every core at normal
    priority, outside the engine's thread limits: the live Patch-PCA peak search on a 4k image
    competes with the window. weak PC · Read
14. **M2. FFT filters need about 7× the bordered image in memory at once** (`spectral.rs:76-93`, `:411-426`).
    A 16k² image needs about 7.5 GB. If an allocation fails the program aborts, and `guarded`
    can't catch that. memory · Read
15. **S8. A small FFT region still costs a full 4096² transform** (`fft_view.rs:567`, `:579`).
    A 64-px region is padded to the whole image's grid, so a live region drag updates at only a
    few frames per second on a 4-core PC. speed · Read
16. **S9. Wiener and ABSF's Noise tab repeats the input's FFT on every Strength change** (`filters.rs:286-300`, `layer_tools.rs:194`).
    Only the "level taken off" line depends on the strength. speed · Read
17. **B5. The results cache key doesn't include the pixel size** (`engine.rs:250-262`, `:486-501`).
    The FFT filter's cut-offs, the rolling-ball radius and Bragg all read the pixel size. Any
    in-session calibration change would bring back stale results. bug-in-waiting · Possible
18. **B6. Stop on a full-resolution run doesn't stay stopped** (`engine.rs:354-357`, `:832-833`, `:843`).
    The next result from a running slow layer restarts the stopped work, with no Stop button
    shown. bug · Traced
19. **B7. Despike's preview uses the wrong window size** (`filters.rs:959`).
    Despike doesn't scale its radius for reduced previews (Median does), so the preview uses a
    window up to 4× wider than the final result. bug (preview only) · Traced
20. **W2. Previews don't adapt to a slow PC** (`engine.rs:25-31`, `:311-319`).
    The preview size is fixed at about 1 MP. A pan or zoom during a long full-resolution run gets
    no new region preview. weak PC · Read
21. **M3. The first spot click on an FFT builds a 67 MB complex copy of it** (`spectral.rs:650-667`, `fft_view.rs:263`).
    The 33 MB of spot data it leaves is kept with every cached FFT. memory · Read
22. **T1. Small bookkeeping leaks** (`engine.rs:218-219`, `:648-656`, `:169-182`).
    The error and note maps are never pruned, and the cache counts a shared plane once per key.
    tidy · Traced
23. **T2. Some filters do full work for nothing** (`spectral.rs:549-577`, `bragg.rs:148-150`).
    Wiener and ABSF at strength 0 still do the full FFT work, and an empty Bragg copies the
    image. tidy · Traced
24. **T3. `Colormap::rgb` doesn't check its index** (`colormaps/src/lib.rs:119-124`).
    It relies on its callers clamping. tidy · Read
25. **T4. Smaller fragile spots** (`app/src/layers_ui.rs:745`, `lattice.rs:140`, `video.rs:135-139`).
    The image identity is `frame + version`, the lattice FFT only bins by frequency when the unit
    is exactly "nm", and `Video::start` with 0 frames would panic. tidy · Read

---

## Correctness

### B1. A result for old settings can be shown as the finished one, and Stop disappears

- **Where:** `engine.rs:320-325` (the new-settings branch of `submit_compare`), `engine.rs:751-760`
  (`publish`); the window's side is in `app/src/layers_ui.rs:904-905`, `:956-965` and `:692-705`.
- **What happens:**
  - When the settings change, `submit_compare` bumps the generation but leaves any unread
    `Published` in `sh.out`.
  - In one window frame the app submits first (`layers_ui.rs:904`) and polls after (`:956`). So a
    full result published for the previous settings since the last frame is taken as the current
    one.
  - `take()` checks only `r.source`, not `r.content`. It installs the stale plane as the full
    result and sets `waiting_full = false`.
  - The progress bar and Stop button are drawn only while `waiting_full` is true
    (`layers_ui.rs:1044`), so they vanish for the whole of the new full run. For a slow
    full-resolution filter such as NLM at 4k, nothing then shows it is still working.
  - The old result stays on screen until the new preview arrives.
  - `publish` has the same race in a smaller window: it checks the generation, then works out
    `chain` and the notes before writing.
- **Who it affects:** saving is protected (`finished_frames` checks `result_key`) and so is the
  video hand-over (`offer` checks `content`), so this is about the display only.
- **Fix:** in the new-settings branch, set `*self.sh.out.lock() = None` after bumping the
  generation. In `publish`, write `out` only if the generation still matches, checked under the
  `out` lock. Optionally compare `r.content` in the window's `take`.
- **Severity:** bug. **Confidence:** Traced.

### B2. One NaN pixel can empty Patch-PCA's peak search

- **Where:** `columns.rs:121-124`, called from `pca_layer.rs:141` without a finiteness check.
- **What happens:**
  - The background blur uses `dsp::gaussian` with σ equal to the lattice spacing in pixels.
  - For σ above about 11.9 px (radius over 48), it takes the DCT path (`dsp.rs:109`). There a
    single NaN or infinite pixel reaches every output pixel, which is the H4 failure in a place
    the H4 fix didn't cover.
  - Spacings of 13-23 px are typical at high magnification (see the doc comment in columns.rs).
  - `flat` then becomes all NaN:
    - `Candidates::find` filters NaN out of the background sample, so the background becomes 0;
    - `find_peaks` compares NaN heights;
    - Patch-PCA ends up with no peaks or arbitrary ones, and no message.
  - The lattice FFT (`lattice.rs:145-168`) already treats NaN as the mean, so the spacing comes
    out right and only the search fails.
- **Fix:** in `flatten`, either refuse non-finite input as the other filters do
  (`require_finite_for`), or replace NaN by the image mean before blurring and put NaN back after.
- **Severity:** bug. **Confidence:** Read (path traced; NaN input is plausible from float files
  or a layer below).

### B3. A thin FFT region can show a white FFT

- **Where:** `fft_view.rs:584` (`dc_radius`), `:488-504` (`levels`), `:761` (`make_polar`), and
  `:263` (passed to `SpotMap` as the centre radius).
- **What happens:**
  - The centre disc left out of the limits is a circle, sized from the region's shorter side:
    `(lobe + 2.5) · n / min(bw, bh)`.
  - For a 400 × 10 px region on a 4k image (bin 2, n = 4096), `bh = 5` gives a disc of
    4.5 × 4096 / 5 ≈ 3,690 FFT pixels, larger than the FFT itself.
  - `levels` then finds no maximum outside the disc and falls back to (0, 1). Real magnitudes are
    thousands, so the picture is saturated white, and the log limits are (-1, 0).
  - Log-polar reports "impossible", and `find_spot` ignores every bin.
  - A 400 × 40 region still excludes everything within about 45 % of Nyquist from the white
    limit, so real spots in that range saturate.
- **Fix:** use an elliptical disc with radii `(lobe + 2.5) · n / bw` and `· n / bh`, as
  `lattice::FftMap` already does with `lobe: [lx, ly]`. Apply it in `levels`, `signed_levels`,
  `SpotMap::from_magnitude` and the polar `r_min`.
- **Severity:** bug. **Confidence:** Traced.

### B4. On an image with NaN pixels, Mains measures nothing and says "below noise"

- **Where:** `dsp.rs:419-425` (`np_median`, the min/max fold for 65,536 values or more) and
  `mains.rs:169-177` (`normalised`). Mains' `apply` (`filters.rs:872`) has no finiteness check.
- **What happens:**
  - `lo` and `hi` are written as `if a < b {a} else {b}`, so a NaN that is the last value of a
    16 K chunk, or the second argument of the reduce, makes the minimum NaN.
  - `!(mx > mn)` is then true, and `np_median` returns NaN.
  - `normalised` gives `(v - NaN)/s`, so the whole image is NaN and every segment is dropped.
    Every harmonic reads "below noise (0.000 px, 0.0 ×)" and the image is passed through
    unchanged.
  - This is rare for one NaN pixel, likely for an image with a masked region.
  - Despike survives the same NaN only because `f64::max` ignores NaN.
- **Fix:** fold `mn` and `mx` over finite values only (`v.is_finite()`), and leave NaN out of the
  counts. Or make Mains refuse non-finite input with a clear message.
- **Severity:** bug. **Confidence:** Traced (`np_median`); Possible (how often it happens).

### B5. The results cache key doesn't include the pixel size

- **Where:** `engine.rs:250-262` (`root_key` and `content_key` hash only `src.id` and the layer
  settings) and `:486-501` (`chain`).
- **What happens:**
  - Several filters read `cx.info`:
    - the FFT filter turns its calibrated cut-offs into pixels with `px_len()`
      (`filters.rs:204-214`);
    - the rolling ball does the same (`filters.rs:437`);
    - Bragg uses `info.w` and `info.h`;
    - Patch-PCA's automatic patch size uses the pixel size.
  - If the calibration of an image changed during the session while its identity stayed the
    same, cached results made at the old pixel size would come back. One way would be the TODO
    item "pixel size from a known lattice spacing". Another is a 4D-STEM image whose scan step is
    edited without a new version: `fourd_ui.rs:890-893` takes the step into `meta.scale`.
- **Fix:** hash `info.scale`, `info.unit` and `info.timing` into `root_key`.
- **Severity:** bug-in-waiting. **Confidence:** Possible.

### B6. Stop on a full-resolution run doesn't stay stopped

- **Where:** `engine.rs:354-357` (`stop_current`), `:832-833` (`emit` sets `dirty`), `:842-843`
  (the end of a slow run sets `dirty`) and `:853-858`.
- **What happens:**
  - `stop_current` only bumps the generation. The window also sets `waiting_full = false`, which
    hides the Stop button.
  - If a slow layer in the stack is running (Patch-PCA below an NLM, say), its next result, or
    its end, sets `dirty`. The worker then re-runs the same request under the new generation.
  - `st.settled` is still true, so the full-resolution work the user stopped starts again at
    once, with no progress bar or Stop button shown.
- **Fix:** keep a "stopped" mark on the request in `St` that `stop_current` sets and a new
  `submit` clears. While it is set, the worker publishes the result that includes the slow
  layer's new output only at preview level.
- **Severity:** bug. **Confidence:** Traced.

### B7. Despike's preview uses the wrong window size

- **Where:** `filters.rs:959`: Despike passes `v[1].num() as usize`, where Median uses
  `scaled_radius(r, step)` (`:126`).
- **What happens:** on a quarter-size preview, a radius-2 despike uses a window of 5 × 5 reduced
  pixels, which is 20 × 20 original pixels. The preview's outlier test therefore differs from the
  final result's. This is separate from A17, which is about region previews.
- **Fix:** `scaled_radius(v[1].num(), cx.step).max(1)`.
- **Severity:** bug (preview only). **Confidence:** Traced.

---

## Memory

### M1. Slow-layer results are never freed when you leave an image

- **Where:** `engine.rs:764-772` (`sync_slow`), `:185-201` (`SlowJob.latest`) and `:795-808`.
  The window side is `app/src/layers_ui/follow.rs:131`: a carried layer gets a new id.
- **What happens:**
  - `slow.retain(|id, j| j.running || j.source != req.src.id || …)` keeps every job whose source
    is not the current image.
  - Keep filters is on by default, and each image's copy of the stack has new layer ids. So every
    image where Patch-PCA auto-ran (after `SLOW_QUIET`) leaves a `SlowJob` holding its
    full-resolution `latest` plane and its report, which includes the peaks.
  - The planes are counted in the cache while they sit there. Evicting them from the cache
    doesn't free them, because the job still holds an `Arc`.
  - Flicking through 50 4k images is about 3.2 GB pinned; 100 2k images is about 1.6 GB. None of
    it is ever released in the session.
  - On an 8-16 GB PC this, together with the 4 GB cache and the 2 GB series, leads to swapping or
    allocation aborts.
- **Fix:** count `latest` against the cache budget, or keep at most N finished jobs for other
  images (least recently used) and drop the `latest` of the rest. Recomputing on return is what
  happens anyway once the cache entry is evicted.
- **Severity:** memory (high on weak PCs). **Confidence:** Traced.

### M2. FFT filters need about 7× the bordered image in memory at once

- **Where:** `spectral.rs:76-93`, where `rfft2` keeps `rows` and the transposed `data` alive
  together, and `:411-426`, where `Bordered::run` holds `x`, `p`, `s` and `out` around two
  spectra.
- **What happens:**
  - One spectrum (`nx·h` complex values) is about the size of one f32 image.
  - Peak use is about two spectra plus four or five f32 images of the bordered size:
    - about 0.5 GB at 4k;
    - about 2 GB at 8k;
    - about 7.5 GB at 16k².
  - The cache budget doesn't cover these temporary buffers. A failed allocation aborts the
    process, and neither `guarded` (`mod.rs:93`) nor `catch_unwind` can catch an abort.
  - The reader was made safe for this (H5), but the filters weren't.
- **Fix:** transpose in place, or write the row FFT straight into the transposed layout. Drop
  `x` before the second pass. Check `memory_room` for the expected peak before full-resolution
  FFT filters and refuse with a message.
- **Severity:** memory. **Confidence:** Read (numbers estimated).

### M3. The first spot click on an FFT builds a 67 MB complex copy of it

- **Where:** `spectral.rs:650-667` (`SpotMap::from_magnitude`) and `fft_view.rs:263`.
- **What happens:** at n = 4096 it builds a 2049 × 4096 complex array (67 MB) from the
  magnitude, only to run `background_power` on `|z|²`. It then keeps a 33 MB `power` array inside
  the cached `FftImage`, on top of the 64 MB `mag` the audit already lists.
- **Fix:** run the ring means directly on `mag²`, and build `power` without the complex copy.
- **Severity:** memory. **Confidence:** Read.

### S2 (memory part)

- **What happens:** video Channel mix reads each weighted channel whole, up to 2 GB
  (`MAX_SERIES_BYTES`), on top of the video budget (`video.rs:393-394`).
- **Who it affects:** on an 8 GB PC the budget is RAM/4 = 2 GB. Two other channels are then 4 GB
  beyond it, so `floats()` refuses or the PC swaps. Details under S2.

---

## Speed

### S1. Scan-line correction is several times slower than it needs to be

- **Where:** `scanline.rs:284-306` (`unshift`), `:229-259` (`measure_shift`) and `:308-347`
  (`estimate_shifts`).
- **What happens:**
  - Each of the 10 passes calls `unshift` for every line from `src`. Each output pixel takes 4
    `at()` calls, each a `reflect`, which is a 64-bit `rem_euclid` by a value only known when it
    runs. That is about 67 M integer divisions per pass at 4096², about 1-2 G cycles.
  - The fast path for whole shifts still goes through `reflect` for every pixel.
  - `measure_shift` sums its products as a scalar f32 reduction (`.sum()`), so it can't be
    vectorised: 13 lags × about 4,100 values per line.
  - Estimate: about 10-20 s of single-core time per run at 4k. That is about 1 s on a 16-core PC
    and about 5-10 s on a 4-core PC with 2 pool threads, for every settled change of Strength or
    an option.
- **Fix:**
  - Pad each row once (`dsp::pad_row` with MAX_SHIFT + 2) and index it directly, as
    `mains::resample` does.
  - Use a dot product with several accumulators, after taking the mean off once.
  - Skip lines whose total didn't change.
  - Together these should give about 5-10×.
- **Severity:** speed. **Confidence:** Read.

### S2. Video Channel mix re-reads the other channels at every run

- **Where:** `video.rs:224-231` (each `Run` gets a new, empty `ChannelStore`) and `:387-402`
  (`frames_up_to(n)` reads the whole channel, up to 2 GB). The window restarts the run whenever
  the stack changes (`layers_ui.rs:944-948`).
- **What happens:** every slider release on a video with Channel mix re-reads every weighted
  channel's whole series from disk before frame 1 is processed. For a 4k series on a network
  drive that can be tens of seconds, and memory goes up to 2 GB per channel beyond the budget
  (see M2's note above).
- **Fix:** read the other channel's frame on demand, as `engine.rs` `FileChannels`
  (`frames_range(f, 1)`) and export's `FrameFeed` do. Or keep the store across runs of the same
  file and channel.
- **Severity:** speed/memory. **Confidence:** Traced.

### S3. Mains does its correlations one value at a time, and re-measures on every Strength change

- **Where:** `mains.rs:158-166` (`dot_into`) and `filters.rs:872-884` (`apply`), which calls
  `mains::residual` (`mains.rs:927-937`).
- **What happens:**
  - `dot_into` is wrapped in `multiversion!`, but its loop is one f32 sum
    (`s += a*b`). The compiler never reorders floating-point sums, so it stays scalar and
    latency-bound, about 4 cycles per element, even in the AVX-512 version.
  - The first segment-shift pass does about 27 lags × 8 segments × 512 values per line.
  - The whole measurement is about 2-3 s of single-core time at 4096²: about 0.2 s on 16 cores,
    about 1.5 s on 2 threads.
  - Every apply (each settled Strength or Direction change) also runs `residual`:
    `normalised`, `usable_lag` and a full `segment_shifts` pass. That is about 0.5 s single-core,
    only for the "x left" note.
- **Fix:**
  - Use 8 independent accumulators in `dot_into`, for example `chunks_exact(8)` with
    `[f32; 8]`, which typically gives 4-8×.
  - Work out the residual only for the note, lazily: in `tool_data`, or cached per (job,
    strength, direction).
- **Severity:** speed. **Confidence:** Read.

### S4. Each new Peak distance sorts a million samples

- **Where:** `columns.rs:141-144`.
- **What happens:**
  - Every `Candidates::find` (each new distance while dragging Peak distance, `pca_layer.rs:154`)
    samples about 1M values of the flattened image and fully sorts them, single-threaded, only to
    take the median. That is about 50-70 ms.
  - The median doesn't depend on the distance, and the same `flat` is reused.
  - This applies to any image of 1 MP or more.
- **Fix:** work out `background` once, when the peak cache's `flat` is made, using
  `select_nth_unstable` (about 5 ms). `flatten`'s subtraction (`:123`) can also be `par_iter`.
- **Severity:** speed. **Confidence:** Traced.

### S5. The 2× FFT padding is averaged away on screen

- **Where:** `fft_view.rs:142-149` (`Grid`), `:457-477` (`reduced`) and `:26` (`MAX_PICTURE`).
- **What happens:**
  - Binning keeps the side of the binned image at 2048 or less, and Double padding then gives
    n = 4096.
  - The picture sent to the GPU is reduced to 2048² by RMS over 2 × 2 blocks. That mixes the
    even (original) and odd (interpolated) bins, which is close to the unpadded magnitude.
  - So for every image of 2048 px or more, the default padding costs about 4× the transform
    (about 1 GFlop against 0.25) and a 64 MB `mag` per cached FFT, and doesn't show on screen.
  - Only spot snapping and fringes use the finer bins.
- **Fix:** this is Nick's call, as the recipe was validated in the Python app. Either show at n
  when n > 2048, or compute without padding for display and pad only where it is needed (spot
  snapping, export).
- **Severity:** speed/memory. **Confidence:** Read.

### S6. Images of 1.3-1.6 MP shown whole are filtered twice

- **Where:** `engine.rs:684-696` and `:874-913`.
- **What happens:**
  - An image above `PREVIEW_ABOVE` (1.3 MP) but within `REGION_MAX` (1.6 MP), fitted to the
    view with all reaches finite, gets `Level::Crop{0,0,w,h}`.
  - That "preview" runs the whole stack at full resolution and is stored under a crop key. After
    `SETTLE`, the full run finds nothing under the full key and computes everything again.
  - Two full computations per settled change, for example for 1280 × 1024 or 1200 × 1200 images.
- **Fix:** if the crop equals the whole image, return `(None, 0)`, or store its result under the
  full keys.
- **Severity:** speed. **Confidence:** Traced.

### S7. Gaussian-shaped Local entropy costs window² per pixel

- **Where:** `dsp.rs:615-651`.
- **What happens:**
  - The Gaussian-weighted histogram is rebuilt from scratch at every pixel:
    - 2,601 steps per pixel at Window 51;
    - about 44 G steps for 4096²;
    - about 3-6 s on 16 cores, 30-60 s on 2 pool threads.
  - None of the entropy paths report progress, so the bar sits at 0.
- **Fix:**
  - At least call `cx.report` per row (pass a report closure into `entropy_shaped`).
  - Cap the Gaussian window, or truncate the weights at 2σ: with σ = side/4, 2σ is the half-width
    anyway, so the corners add about 5 % of the weight.
- **Severity:** speed. **Confidence:** Read.

### S8. A small FFT region still costs a full 4096² transform

- **Where:** `fft_view.rs:567`, `:579`.
- **What happens:**
  - The region's transform uses the whole image's `Grid`, so that bins line up.
  - A 64-px region is padded into 4096²: 2,049 column FFTs of 4096 values, a 67 MB transpose,
    16.7 M square roots and levels.
  - That is about 30-50 ms on 8 FFT threads and about 150-250 ms on the 2 FFT threads of a
    4-core PC. With `want_live` letting each job finish, a live region drag updates at about 4-6
    frames per second there.
- **Fix:** compute the region at its own padded size and resample for display, keeping `df`.
  Or cap n for regions much smaller than the image.
- **Severity:** speed. **Confidence:** Read.

### S9. Wiener and ABSF's Noise tab repeats the input's FFT on every Strength change

- **Where:** `filters.rs:286-300`, `:312-314`, `:349-351`. The window keys tool data by the whole
  settings string (`layer_tools.rs:194`).
- **What happens:** each settled Strength change re-runs `noise_profile` on the input: a
  full-resolution tapered FFT and three ring passes, about 40-80 ms at 4k. Only the "level taken
  off" line depends on the strength.
- **Fix:** cache the profile per input (a weak pointer, as `ScanLines::last` does) and recompute
  only the offset line.
- **Severity:** speed. **Confidence:** Read.

---

## Behaviour on weaker PCs (2-4 cores, 8 GB, no GPU)

### W1. Work started from plain threads runs on rayon's global pool

- **Where:** `app/src/layers_ui/layer_tools.rs:210-214` (the "tool data" thread),
  `app/src/layers_ui/bragg_ui.rs:297-301` (the "bragg fft" thread), and `export.rs:870-878`
  (`bytemuck_bytes`). Nothing calls `build_global`.
- **What happens:**
  - Engine work called from these threads uses `par_iter` on rayon's global pool: all logical
    cores, normal priority (only the calling thread is lowered).
  - That work includes:
    - `fft_spacing`, `flatten` and candidates for Patch-PCA's live peaks;
    - `noise_profile`;
    - `require_finite`;
    - `FftMap::from_image`, a 4096² FFT and power map;
    - scan-line measuring.
  - It is outside the engine's "cores - 2" pool and above everything else in priority, so on a
    4-core PC a 4k image's live peak search competes with the window thread while Peak distance
    is dragged.
- **Fix:** build the global pool once at start-up with `num_threads(cores - 1)` and a
  `start_handler` that lowers priority. Or `install` these calls into the engine's pool.
- **Severity:** weak PC. **Confidence:** Read.

### W2. Previews don't adapt to a slow PC

- **Where:** `engine.rs:25-31`, `:311-319`.
- **What happens:**
  - `PREVIEW_PIXELS` is a fixed 1.05 MP. On 2 pool threads, a reduced preview of NLM, Wiener or
    scan-line correction can take most of a second, so drags stop feeling live.
  - Also, a pan or zoom with the same settings replaces `st.req` but doesn't set `dirty`. During
    a long full-resolution run (seconds on a slow PC), zooming in shows the blurred reduced
    preview until the full result arrives, although a full-resolution region preview would take a
    fraction of that.
- **Fix:** scale the preview size by the last preview's time, for example halve the pixels when
  a preview takes over 150 ms. Allow a region preview of a new view during a full run, run at
  preview level and published before it.
- **Severity:** weak PC. **Confidence:** Read.

### Other notes for weak PCs (new details only)

- **B8 still holds, and is worse in one way:** the engine's results cache is a fixed 4 GB
  (`DEFAULT_BUDGET`, `layers_ui.rs:209`), while the video budget scales as RAM/4. On an 8 GB PC
  that is 4 + 2 + 2 GB (series) plus M1's unbounded growth. A cache of RAM/4 would match video.
- **Mains builds a new rayon pool for each measurement** (`filters.rs:699-703`). It has
  cores - 2 threads, alongside the engine's pool of the same size. During a video run that is one
  pool per frame. The cost per pool is small (well under a millisecond per thread), but the two
  pools together use about twice cores - 2 threads while Patch-PCA also runs.

---

## Tidy

### T1. Small bookkeeping leaks

- `errs` and `notes` (`engine.rs:218-219`, `:648-656`) are never pruned. Mains inserts a note
  for every settings key it sees.
- `Cache::put` (`engine.rs:169-182`) counts bytes per key. A failed layer stores its input `Arc`
  under its output key, and a slow layer stores `latest`, so the same pixels are counted twice and
  the cache evicts early.

### T2. Some filters do full work for nothing

- Wiener and ABSF at strength 0 (`spectral.rs:549-577`) run the whole bordered pipeline, nine
  FFTs, to return about the input. Return `src.to_vec()` when strength is 0.
- Bragg with no objects copies the image (`bragg.rs:148-150`). That is harmless.

### T3. `Colormap::rgb` doesn't check its index

- **Where:** `colormaps/src/lib.rs:119-124`.
- **What happens:**
  - Forwards, an index of `len` or more silently reads the next map's colours.
  - Reversed, it underflows (a panic in debug builds, an out-of-bounds panic in release).
  - `display.rs:246` and `fourd_ui.rs:1867` rely on `t` being in [0, 1]; `main_view.rs:522`
    clamps.
- **Fix:** clamp inside `rgb` (`i.min(len - 1)`).

### T4. Smaller fragile spots

- **Image identity is `frame + version`** (`app/src/layers_ui.rs:745`).
  - The engine's identity is `(key, channel, f + version)`, so frame f+1 of version v equals
    frame f of version v+1.
  - Only single-frame 4D images have versions today, so there is no collision yet.
  - Fix: use a 4-tuple, or hash the version in separately.
- **The lattice FFT only bins by frequency for "nm"** (`lattice.rs:140`).
  - `FftMap::from_image` bins by frequency only when `scale.unit == "nm"`.
  - `Scale::from_calibration` keeps "Å", "pm" or "µm" unchanged when both axes agree, so such
    files get a different grid from the viewer's FFT.
  - The results stay right, as frequencies are physical. Only the doc comment "on the same grid
    as the viewer's FFT" is wrong.
  - Fix: use `nm_per` there.
- **`Video::start` with 0 frames would panic** (`video.rs:135-139`).
  - `keep_range(.., 0)` returns (0, 0), so `next()` and `all_done()` index an empty `frames` in
    the worker, outside its crash guard.
  - That would end the thread and poison the mutex that every `Video` method unwraps.
  - The window only starts runs for `nframes > 1`, so it can't happen now.
  - Fix: return early for `n == 0`.
- **`guarded` doesn't keep the crash text** (`mod.rs:93-95`). It returns "Filter crashed" without
  the panic's message, which export's `guarded` keeps. Keeping it would make the reports actionable.

---

## Checked and found sound

So the next review needn't repeat these:

- **The DCT:**
  - DCT-II and its inverse in `dsp::Dct` (Makhoul ordering, twiddles, the n/2 bin, n = 1);
  - the Gaussian through the DCT (`kernel_response` for any length, including kernels longer
    than the image, since reflect is periodic in 2N);
  - the band-pass frequency map k/(2N);
  - Butterworth (1/√2 at the cut-off) and Gaussian (½ at the cut-off) definitions, and the
    mean kept.
- **Edges:** reflect and `pad_row` match scipy's "reflect" for every n, including 1. Tiny images
  are safe in `gaussian`, `median3`, `median_tile`, `sobel`, `entropy`, `flatten_poly` and
  `box_down` (partial blocks are averaged correctly).
- **The FFT:**
  - centring and mirror handling for odd and even n in `centred`, `fft_picture`, `SpotMap`,
    `Rings::of` and `find_peaks` (the ky sign);
  - `irfft2`'s Nyquist imaginary parts;
  - `rfft2_padded` offsets;
  - `Grid` always gives an even n of at least the binned side;
  - `freq_at` and `pos_of` and the polar half-plane (0° in, 180° out).
- **Periodic-plus-smooth (Moisan):** the boundary image, the divisor and the zero mean are right.
- **The FFT filters' border:**
  - `noise_rings` maps frequencies correctly between the bordered and the image rings;
  - the 0.9254 truncated-exponential correction is exact for a cut at 4× the mean;
  - Hann bin-offset estimator, `hann_response` phase reference and wave amplitude (2z/r) in
    `lattice_waves`;
  - `filled` continues the waves correctly.
- **Bragg:** disc scaling at reduced previews and crops, and mirror stamping along kx = 0.
- **Lattice fitting:**
  - the `centre_of` quadratic fit (orthogonal basis; the vertex formula is right);
  - `invert` (Cholesky);
  - the sandwich covariance for equal position errors;
  - `rotation_between` doesn't depend on a distortion common to both lattices.
- **Measuring:** profile sampling, NaN handling, anisotropic "across" direction, and
  two-pass statistics.
- **The background runner:**
  - the slow-result revision check (an interim result can't be stored as final);
  - lock order (no deadlock found among `m`, `slow`, `cache`, `out`, `report`);
  - `FileChannels` at every preview level;
  - region trimming and grid snapping;
  - stale-generation cancelling;
  - the crash guard.
- **Mains** job sharing and stopping; the `waiting` count is panic-safe. `measure`'s reject loop
  ends within 3 rounds.
- **Video:** `keep_range`, refit and frames finished elsewhere. **Export:** frame streaming,
  failures named by frame, and that the cancel bridge ends.
- **Colour maps:** the tables, reversing, the zero of diverging maps at entry 255, and the GPU
  table.
