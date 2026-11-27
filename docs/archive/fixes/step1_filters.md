# Step 1b: misleading filters

From `docs/archive/review_2026-11-23.md`. Each fix gets its own commit, with before and after numbers.
The FFT edge effects (A10) are step 2.

**Before:** several filters can change or remove real signal without saying so.

| # | Problem | Status | Before | After | Commit |
|---|---|---|---|---|---|
| A8 | Despike destroys low-dose data | Fixed | 0.3 counts/px: 19.9% of counts kept, 25.3% of pixels changed. 0.1 counts/px: 0.75% kept | 0.01 to 50 counts/px: 100.00% kept, at most 0.003% of pixels changed, 40 of 40 hot pixels removed. Same for scaled counts and float images. Real HAADF crop: identical to before | `d3c83be` |
| A9 | Scan-line correction adds stripes to low-count images | Fixed | No line errors, line variation: 0.036 in, 0.496 out at 0.69 counts/px (13.7 x); 5.6 x at 3.7. Known errors at 20 counts/px: 0.614 to 0.274 | No line errors: never above the input (0.44 to 0.69 x). Known errors: 0.554 to 0.099 at 2 counts/px, 0.614 to 0.122 at 20 | `c338f4b` |
| A11 | ABSF over-subtracts and can delete weak reflections | Fixed | Weak spot beside strong ones, share kept: 1.3% (amplitude 0.02), 55.5% (0.05), 77.3% (0.1) | 79.3%, 91.6%, 95.8%. Noise reduction unchanged (error 0.600 to 0.221). Matches the numpy reference to 9e-7 of the image range | `6fd5a6c` |
| A12 | Crossed Gaussian band-pass cut-offs invert contrast | Fixed | Crossed cut-offs: lowest gain -0.779, correlation with the input -0.875 (inverted) | Lowest gain 0, output is the flat average, and the text says so. Normal settings on the real image: identical | `09ae571` |
| A13 | Bragg filter finding no peaks gives a silent ghost image | Fixed | No peaks: a plausible image and no message. Peak count and the 256 limit never reported | No peaks: clear error on the layer. The filter now reports the count and the limit (1263 found, 256 used, 1007 left out), but the layer panel only shows notes for the mains layer. Showing it needs a one-line change at `app/src/layers_ui.rs:1134`, which belongs to the saving work | `97d5b74`, `c038c8e` (count shown in the layer panel) |
| A14 | One NaN pixel turns FFT filter output to NaN | Fixed | One NaN or infinite pixel: 4096 of 4096 output pixels not finite, no message (FFT filter, Wiener, ABSF, Bragg) | All four stop with "The image contains NaN or infinite values", as Patch-PCA does. Normal images unchanged | `eb2f5ed` |
| A15 | Mains layer under-reports wobble on line-synced images | Fixed | True 1 px read as 0.839 px at 100 µs and 0.302 px at 200 µs; 1.288 px really left after correcting at 200 µs | Reads 0.991 and 0.980 px; at most 0.003 px left, also with noise. Wobble too fast to measure (below about 30 px per cycle) is now left alone and says why. No real line-synced image was tested | `7a964d0` |
| A16 | Rolling-ball preview differs from the final result | Fixed | Quarter-size preview against the final result (share of image range): RMS 0.0336, worst 0.0963 | Synthetic image: RMS 0.0038, worst 0.0108. Real image, lightly smoothed: RMS 0.0040 to 0.0014. Real raw image: no better (0.0117 to 0.0120), see below | `60b4550`, `8828a17` (rolling ball now always runs at full resolution, about 34 ms at 4k) |

**After:** what users will now see:

- **Despike** leaves low-dose images alone and still removes hot pixels.
- **Scan-line correction** no longer adds stripes to low-count images.
- **ABSF** keeps weak reflections that sit beside strong ones.
- **Band-pass** with crossed Gaussian cut-offs gives a flat image at the average brightness, and the text says so. It no longer inverts contrast.
- **Bragg filter** no longer gives a ghost image when there are no peaks. It now keeps only spots selected by hand, and with none selected leaves the image unchanged (`docs/archive/tool_windows.md`).
- **FFT filter, Wiener, ABSF and Bragg** show an error if the image has NaN or infinite pixels, instead of a blank result.
- **Mains layer** with line sync reads the true wobble and removes it. A wobble too fast to measure is left alone, and the layer says why.
- **Rolling ball** always runs at full resolution, so what you see while dragging is the final result.
- **Bragg filter** shows how many spots are selected in the layer panel.

Checks: the real image `HAADF_15MX_0042.dm4` gives finite, sensible results through every changed filter, and despike, Wiener, Bragg, band-pass and rolling ball are unchanged at full size. All filters with a reference in `scripts/check_filters.py` still match it. Scan-line correction has no outside reference.

**Left to do:**

- **Mains with line sync** was tested on synthetic images only, as no real line-synced image was run.
- `scripts/check_filters.py` crashes on this PC inside numpy's least-squares routine. It was run with a substitute solver for that one step.
