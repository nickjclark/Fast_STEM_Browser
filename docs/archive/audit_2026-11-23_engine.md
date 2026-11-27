# Audit: engine, PCA, saving and scripts

Read-only audit of commit `9f544f9`, from the clean snapshot. Scope: `crates/engine`, `crates/pca`,
`crates/save`, `scripts/`. Colour-map tables and `app/` were left out. Nothing in the snapshot was
changed, and `git status` is clean.

**Result: 5 High, 6 Medium, 6 Low. No Critical.** All 114 existing tests pass, so none of these is
caught by the current tests.

**How sure each finding is:**

- **Measured:** I ran the snapshot's own Rust code on a test input and saw it happen.
- **Traced:** I followed the code path, but did not run it.
- **Read:** from reading the code only.

The check program is in the scratchpad folder `check`, and the test files are in `bad`.

## Status after the fixes

Fixed in step 4 (`docs/archive/fixes/step4_audit_engine.md`), on branch `engine-fixes`.

| Finding | Status |
|---|---|
| H1 | **Open, for Nick to decide** |
| H2 | Fixed, with a limit: on images where Shift already fails, the end lines can still be wrong |
| H3, H4, H5 | Fixed |
| M1 | Fixed. The window doesn't show the count of missing tiles yet |
| M2, M3, M4, M5, M6 | Fixed |
| L1 | Half fixed: big-endian files are refused. A (frames, y, x) layout is still misread |
| L2, L3, L4, L5, L6 | Open |

## High

### H1. Wiener and ABSF remove too little noise, and how much depends on the image size

- **Where:** `crates/engine/src/layers/spectral.rs:499-516` (`noise_rings`)
- **What happens:** the noise level is measured on the image, then used on the larger image with its
  64 px border. A filled border carries noise too, so the real noise power per FFT bin is larger by
  (bordered area / image area). The code comment says the border makes no difference, which is wrong.
  The filter takes off only part of the noise it reports, and the "level taken off" line in the
  Noise tab is too high by the same factor.
- **Evidence (Measured):** pure white noise at strength 1. Output noise as a share of input noise
  should not depend on size.

| Image | Noise level used, as a share of the true one | Wiener keeps | ABSF keeps |
|---|---|---|---|
| 128 px | 0.25 | 78% | 56% |
| 256 px | 0.44 | 62% | 42% |
| 512 px | 0.64 | 54% | 38% |
| 1024 px | 0.79 | 50% | 37% |
| 2048 px | 0.88 | 49% | 36% |

  With the strength scaled by the area ratio, Wiener's range narrows from 49-78% to 35-45%, which
  supports the cause. A reduced preview and the full image also get different effective strengths.
- **Fix:** scale the noise by `(b.w * b.h) / (w * h)` in `noise_rings`, then rerun the edge test.
  Results at default strength will become stronger, so this is worth Nick's eye.
- **Severity:** High. **Basis:** Measured.
- **Status:** Open. Left for Nick to decide.

### H2. Scan-line Shift bends the top and bottom lines of a perfect tilted lattice

- **Where:** `crates/engine/src/layers/scanline.rs:291-297`
- **What happens:** each line is compared with the two lines above and below it. At the top and
  bottom those neighbours are mirrored, so the reference is no longer centred on the line. Any
  lattice not parallel to the scan then appears shifted, and 10 passes build this up. Shift is on by
  default.
- **Evidence (Measured):** perfect 512 px lattice, no line errors, so nothing should move. The first
  line moved **2.03 px**, then 1.48, 1.05, 0.69 and 0.42 px. In all, 74 lines moved over 0.1 px, while
  the middle half moved at most 0.011 px. Other tilts moved the first line 0.92 and 1.81 px. A lattice
  with no tilt did not move.
- **Fix:** near the top and bottom, use only neighbours that exist on both sides of the line, or
  leave those lines to the trend.
- **Severity:** High. **Basis:** Measured.
- **Status:** Fixed (6642ef4), with a limit: see the step 4 notes.

### H3. Patch-PCA leaves black pixels at the image edge, in the result and in saved files

- **Where:** `crates/pca/src/patch.rs:561` and `:729-733`
- **What happens:** a pixel that no patch reaches is divided by a tiny floor and comes out as exactly
  0. The Python app replaces those pixels with the original (`gui.py:3336`,
  `np.where(covered, den, img)`). The Rust code does this only for its internal peak image, not for
  the result it returns.
- **Evidence (Measured, real image `HAADF_15MX_0042.dm4`, 1024 px crop):** exact zeros in the result:

| Patch size | 13 | 17 | 21 | 25 | 29 | 33 |
|---|---|---|---|---|---|---|
| Zero pixels | 3 | 7 | 10 | 13 | 0 | 0 |

  They sit on the outer rows and columns.
- **Fix:** put the original pixel back wherever `covered` is false, in `run_marked` and in the path
  that rebuilds at a new component count (`pca_layer.rs:254`).
- **Severity:** High. **Basis:** Measured.
- **Status:** Fixed (258e2c4).

### H4. One NaN or infinite pixel can ruin a whole image with no message

- **Where:** `dsp.rs:103` (large Gaussian), `dsp.rs:1059` (`subtract_keep_mean`), `restore.rs:283`
  (noise estimate for non-local means), `scanline.rs:231-247`
- **What happens:** the earlier fix (A14) added a clear error to the four FFT filters only. These
  filters have the same problem and still run:

| Filter | Effect of one bad pixel in 256 x 256 (Measured) |
|---|---|
| Gaussian blur, sigma above 12 | All 65,536 output pixels are NaN |
| Background flatten, Large Gaussian | All 65,536 are NaN |
| Background flatten, Rolling ball | All 65,536 are NaN |
| Non-local means | The noise estimate becomes NaN, every weight becomes 1, and it turns into a plain box blur. A lattice of amplitude 20 drops to 0.05, with no message |
| Scan-line correction | 85 of 128 lines end up more than 0.5 px from where a clean run puts them, by up to 5.8 px |

- **Fix:** use the same `require_finite` check in these filters, or make them skip bad pixels.
- **Severity:** High. **Basis:** Measured.
- **Status:** Fixed (f9eb5c9).

### H5. A damaged file can close the whole program

- **Where:** `reader.rs:598` and `:682`, reached from `loader.rs:146`. Sizes are unchecked at
  `reader.rs:313-317` and `:379-380`.
- **What happens:** the image size in the file is trusted. If it is impossibly large, the memory
  request fails, which ends the process. The loader's crash guard can't catch this. Read-ahead loads
  neighbouring files, so simply browsing past such a file can trigger it, and unsaved work is lost.
  Sizes that overflow wrap round instead and produce an empty image with huge dimensions.
- **Evidence (Measured):** a small valid EMD declaring 524,288 x 524,288 px: `memory allocation of
  1099511627776 bytes failed`, process ended (exit code 0xC0000409).
- **Fix:** check sizes with overflow-safe sums when opening, compare them with the file length for
  uncompressed data, and use the failable allocation that `raw_frames` already has.
- **Severity:** High. **Basis:** Measured.
- **Status:** Fixed (0075d3a).

## Medium

### M1. A missing tile in a file shows copied pixels instead of a gap

- **Where:** `crates/engine/src/reader.rs:531-542` and `:584-588`
- **What happens:** when an image is stored in tiles narrower than its width and one was never
  written, as after an interrupted acquisition, the row buffer keeps the previous row. The viewer,
  thumbnails and filters then get a block of repeated, plausible-looking pixels.
- **Evidence (Measured):** a 16 x 16 test file with one 4 x 4 tile missing. The true values are 0.
  The viewer reads `53, 54, 55, 56` on all four rows, copied from the row above. **Save Original
  writes 0** for the same pixels, so the viewer and the saved file disagree.
- **Who it affects:** all 8 readable Velox files I inspected use full-width chunks, which take a
  different path that leaves a gap at 0 (Traced). So this applies to files laid out differently.
- **Fix:** clear the row before filling it, and say when a file has missing tiles.
- **Severity:** Medium. **Basis:** Measured.
- **Status:** Fixed (cad4f14). The window does not show the count yet.

### M2. Patch-PCA can run forever, and Stop can't end it

- **Where:** `crates/pca/src/peaks.rs:46-113` (`order_pair`)
- **What happens:** if over about 4.2 million pixels share one value and the 99.9th percentile falls
  exactly at the end of that group, the search range never narrows. The loop never checks for Stop.
- **Evidence (Measured):** 4,995,000 zeros and 5,000 ones: still running after 15 s. With the
  boundary one pixel earlier it returns in 11 ms. The trigger is narrow (very sparse or masked images of 4 MP or more), but
  the result is a core at 100% until the program is closed.
- **Fix:** when the range stops shrinking, collect the two values directly.
- **Severity:** Medium. **Basis:** Measured.
- **Status:** Fixed (5b9438b).

### M3. Channels of Velox DPC files are misnamed, and processed saves are mistitled

- **Where:** `reader.rs:239-251`, `export.rs:353`, `:718`, `:721`
- **Evidence (Measured, `1531 DPC HAADF-DF 12.0 Mx.emd`, compared with HyperSpy):**

| Viewer shows | HyperSpy calls it |
|---|---|
| iDPC | **Filtered** iDPC |
| dDPC | **Filtered** dDPC |
| DF-S 1 | iDPC (unfiltered) |
| DF-S 3 | dDPC (unfiltered) |
| DF-S 2 | B-D |
| DF-S 4 | A-C |

  The viewer's "iDPC" follows Velox's display label, but nothing says the image is filtered, and the
  unfiltered one is hidden behind a detector name. A **processed** save takes its title from the
  detector, so 10 of the 11 channels are titled "DF-S", including iDPC.
- **Fix:** read the names from the file's `Operations` as HyperSpy does, and use the channel's name
  as the title of a processed save.
- **Severity:** Medium. **Basis:** Measured.
- **Status:** Fixed (c56a8d0).

### M4. A zero-size image is accepted, and any filter crash stops that background thread for good

- **Where:** `reader.rs:313-317`, `:379`; `engine.rs:922`, `video.rs:476`, `fft_view.rs:977`
- **What happens:** a file with width 0 opens as a valid image (Measured). All 7 filters tried then
  panic with `chunk_size must not be zero` (Measured). The layer, video and FFT threads have no crash
  guard, so after a panic that thread is gone and its view stays on "working" until restart (Traced).
- **Fix:** refuse empty images when opening, and add the crash guard that saves already have.
- **Severity:** Medium. **Basis:** Measured for the panic, Traced for the lost thread.
- **Status:** Fixed (0075d3a, ab06960).

### M5. Channel mix on a late frame reads all earlier frames into memory

- **Where:** `crates/engine/src/layers/engine.rs:540`
- **What happens:** it calls `frames_up_to(f + 1)` and keeps one frame. At frame 200 of a 4096 px
  series that is about **13 GB for each other channel**, and failure ends the program as in H5.
- **Fix:** `frames_range(f, 1)`.
- **Severity:** Medium. **Basis:** Traced.
- **Status:** Fixed (aca01b8).

### M6. Channel mix can use the wrong frame on screen, while Save refuses

- **Where:** `engine.rs:539`, `video.rs:400`, against `export.rs:460`
- **What happens:** if another channel has fewer frames (but more than one), the viewer silently uses
  that channel's last frame, so the mix combines different moments in time. Save stops with an error for the same case.
- **Fix:** report it in the viewer as Save does.
- **Severity:** Medium. **Basis:** Traced.
- **Status:** Fixed (aca01b8).

## Low

| # | Problem | Where | Basis |
|---|---|---|---|
| L1 | EMD files not written by Velox can be misread with no error. Big-endian pixels read 1 as 256. A (frames, y, x) layout is taken as (y, x, frames) | `reader.rs:313-324`, `:475` | Measured |
| L2 | Only the X pixel size reaches the FFT, so distances and angles are wrong if X and Y differ. None of the Velox files I inspected has unequal pixels | `reader.rs:207`, `layers/mod.rs:48`, `fft_view.rs:146` | Read |
| L3 | A read that fails once is never retried until the file changes, for example if another program had it locked for a moment | `sched.rs:211`, `loader.rs:212` | Read |
| L4 | For uncompressed series stored pixel by pixel, a thumbnail reads every frame, and a long save rereads the whole dataset for each batch. The Velox files I inspected are stored in full-width chunks, one frame each, and are not affected | `reader.rs:526`, `:555`, `:692-712`, `export.rs:436` | Traced |
| L5 | Mac and Linux: background threads are not lowered in priority, so they compete with the window. On a Mac the save memory check ignores what other programs are using | `crates/engine/src/lib.rs:161`, `:148` | Read |
| L6 | If a file is replaced by another of the same size during a session, a processed save can mix frames held in memory with frames from the new file | `export.rs:711-714` | Read |

## Earlier review: what is still open

| Items | Status |
|---|---|
| A1-A9, A11-A13, A15, A16 | Documented as fixed, no contrary evidence found. Not all retested |
| A5 (calibration) | Holds: calibration and the pixels compared match HyperSpy on one DM3, one DM4 and all 11 channels of one Velox file |
| A10 (FFT edges) | Fixed as described, but its border causes **H1** |
| A14 (NaN in FFT filters) | Fixed for those four filters. The same failure remains in others: **H4** |
| A17 (zoomed previews change strength) | **Still open**, preview only. Despike, non-local means and entropy still measure on the visible crop (`engine.rs:669`) |
| B1, B3-B6, C1-C5, C7 | Documented as fixed, no contrary evidence found |
| B2 | Partly fixed, as documented |
| B7, B8 (thread and memory limits) | **Still open** |
| C6 | Still never built or run on Linux |
| D1-D5, section E | **Still open** |

## Checked and found sound

- **Saves nothing by default:** the only file writes outside a save are thumbnails, when a folder is
  set (`thumb.rs:154`, `:225`).
- **Online-only files:** the listing reads attributes without opening files, and thumbnails skip them.
- **Same-pool waits:** I found no remaining case of a pool thread waiting on work from its own pool.
- **Saving:** temporary files, replace and keep-both are sound, and HDF5 close flushes to disk. PNG
  gamma matches the viewer's shader. The 16-bit TIFF rescaling is stated in the dialog.
- **Small images:** all 16 filters ran on 13 tiny or thin sizes, with noisy, flat and zero data,
  without a crash or hang.
- **Truncated files:** the reader refused a truncated Velox file with a clear message.
- **Build scripts:** no problem found by reading. They were not run.

One sample to be aware of: `HS_load\20251009 2339 SI 10 nm.emd` is a truncated copy (325.8 of 438 MB).
The full file is in `HS_load\09102025 Data`.

## Structure

- **Add first:** one size and shape check when a file opens (fixes H5, M4 and part of L1), one crash
  guard for background threads, and one rule for non-finite pixels in `Filter` (H4).
- **Tests that would have caught these:** noise level against image size, a perfect tilted lattice
  through scan-line correction, no zero pixels after Patch-PCA, and reader tests for missing tiles.
- **Duplication:** three small linear solvers (`dsp.rs:926`, `mains.rs:655`, `scanline.rs:154`).

## Not checked

- Nothing was run on a Mac or Linux.
- All 8 readable Velox files I inspected hold single frames, so series paths were checked by reading
  and with the existing tests only.
- Python helper scripts were only scanned for hard-coded paths and deletions (none found).
