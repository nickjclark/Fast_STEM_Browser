# Step 4: bugs from the engine audit

From `docs/archive/audit_2026-11-23_engine.md`. Each finding is confirmed first, with a failing test where
practical. A finding that turns out wrong is recorded here and the code is left alone. Each fix gets
its own commit and an automated test.

**Before:** a damaged file can close the program, one bad pixel can ruin a whole image without a
message, Scan-line Shift bends the end lines of a tilted lattice, and Patch-PCA leaves black pixels
at the edge.

**Not in this step:** H1 (Wiener and ABSF noise level) goes to Nick as a finding. The peak mask, FFT
filter, ABSF and Wiener keep their behaviour, because Nick is still deciding what those filters
should be.

## Plan

| # | Problem | Intended fix | How it will be checked |
|---|---|---|---|
| H2 | Scan-line Shift bends the end lines of a tilted lattice | Lines near the ends are compared only with a reference centred on them, so a steady tilt reads as no shift. The end lines are still corrected | Synthetic tilted lattices. Real lattice images, with and without known line errors added, to show real errors are still removed at the ends |
| H3 | Patch-PCA leaves exact-zero pixels at the edge | Put the original pixel back wherever no patch reached, as the Python app does, in every result including a rebuild at a new component count | Test on a lattice. Real image at the patch sizes in the audit |
| H4 | A NaN or infinite pixel ruins a whole image with no message | Gaussian blur when wide, Background flatten, Non-local means and Scan-line correction say so and refuse. The four filters that already refuse keep their behaviour | Test of each filter with one bad pixel |
| H5 | A damaged file can close the program | Check every size a file declares before asking for memory, with sums that can't overflow, and against the file's length. Memory requests that can fail. A bad file shows as unreadable, including during read-ahead | Tests with files declaring impossible sizes. Damaged copies of real files read in a separate process |
| M1 | A missing tile shows copied pixels | Clear the row before filling it, so the viewer and Save agree. Record that the file has missing tiles | Test with a file missing one tile |
| M2 | Patch-PCA can run forever on some sparse images | When the two wanted values lie in different histogram bins, take them directly | Test with the audit's 4,995,000 zeros and 5,000 ones |
| M3 | Velox DPC channels are misnamed, and processed saves are mistitled | Name channels from the file's own record of how each was made, compared with HyperSpy. A processed save is titled with the channel's name | Real DPC file against HyperSpy |
| M4 | A zero-size image is accepted, and a filter crash stops a background thread for good | Refuse empty images at open. Guard the layer, video and FFT threads, so a crash shows as an error and the thread carries on | Test with a forced crash in each |
| M5 | Channel mix on a late frame reads all earlier frames | Read only the frame needed | Test |
| M6 | Channel mix can silently use the wrong frame on screen, while Save refuses | Report it in the viewer as Save does | Test |
| Low | L1 to L6 | Only where the fix is small and they show wrong information or can crash. Decided after the above | Listed in the outcome |

## Progress

- **M2 (Patch-PCA running forever).** Confirmed: 4,995,000 zeros and 5,000 ones never finished. It now finishes at once and gives the same value as numpy. Checked: a test with that image and with three groups of values.
- **H3 (black pixels at the edge of Patch-PCA).** Confirmed with a lattice whose outer rows only the zero edge of a patch touches. Pixels no patch reached now keep their original value, as in the Python app: in the result, in the quick preview and when you change the number of components. Checked: a test of all three.
- **H2 (Scan-line Shift bending the end lines).** Confirmed: on the audit's perfect tilted lattice the first line moved 2.03 px. Lines near the ends now use only neighbours that exist on both sides. The very first and last lines have neighbours on one side only, so their offset from the next line is measured and the usual step between lines at that end is taken off. The same lattice now moves at most 0.03 px, and across 7 tilted patterns the largest move fell from 4.9 px to 0.05 px. Real errors on the end lines are still removed.
  - **Measured on 14 real HAADF images** (1024 px crops), adding known random line errors of 0.7 px. On the 6 images where Shift works in the middle of the image, the error left on the end lines went from 0.35-0.60 px to 0.32-0.55 px, better on 5 of the 6 and slightly worse on one (0.39 to 0.43). Leaving those lines uncorrected would leave about 0.8 px.
  - **Limit found.** On the other 8 images Shift does not remove the known errors even in the middle of the image: on 3 it has no effect, and on 5 (including both 15 Mx images) it leaves more error than was put in. On 3 of those 5 the end lines also got worse with this fix (for example 1.0 to 4.1 px on `HAADF_15MX_0049`). Limiting how far an end line may move, and requiring a stronger match, were both tried and were worse overall, so they were set aside. This needs a decision on when Shift should run at all, which is outside this fix.
- **H4 (one bad pixel ruining an image).** Confirmed for all five cases in the audit. A wide Gaussian blur (radius above 48 px), Background flatten by Large Gaussian or Rolling ball, Non-local means and Scan-line correction now show "The image contains NaN or infinite values, so ... can't run on it", and the image passes through unchanged. A narrow blur, Median, Despike, CLAHE, Sobel, Entropy, Mains and the plane and polynomial backgrounds were checked too: they keep the damage near the bad pixel, so they still run. The peak mask, FFT filter, ABSF and Wiener are unchanged. Checked: a test of every filter above with a NaN, a plus infinity and a minus infinity pixel.
- **H5 (a damaged file closing the program).** Confirmed: read-ahead past a file declaring 524,288 x 524,288 px ended the test program with `memory allocation of 1099511627776 bytes failed`. Every size a file declares is now checked before memory is asked for, with sums that can't overflow and against the file's length, and memory for pixels is asked for in a way that can fail. The file shows as unreadable, with the reason, and the files either side of it load as normal. A real DM series cut off part-way is refused, because the details stored after its pixels are lost. Checked: tests of impossible, empty and cut-off files, and of read-ahead past a damaged file. About 30,000 randomly damaged copies of small EMD files (stored whole, in tiles and compressed) and of a real DM3 file went through the reader with no crash. Real DM3, DM4 and Velox files still open.
- **M1 (a missing tile showing copied pixels).** Confirmed: the viewer showed the row above where Save wrote 0. A tile the file never wrote now reads as 0 on screen, in thumbnails and in saves alike. The reader also counts missing tiles and passes the count with the file's details, but the window does not show it yet. Checked: a test with one tile missing.
- **M5, M6 (Channel mix on a series).** M6 confirmed: on frame 3 with another channel of 2 frames, the viewer and video processing silently used that channel's last frame. They now show "another channel of the file has only 2 frames", as Save does, and the layer passes its input on. A single-image channel still goes with every frame. M5 confirmed by reading the code: a late frame is now read on its own, instead of reading every frame before it. Checked: tests of the viewer and of video processing on a file with channels of 4, 2 and 1 frames.
- **M4 (empty images, and a crash stopping a background thread).** Confirmed: after a filter crash the layer, video and FFT threads were gone and the next request never finished. Empty images are now refused when opening (with H5). A crash in a filter now shows as that layer's error, the layer passes its input on, and the next request works. A crash on a video frame marks that frame as failed, so it is never saved as processed. An FFT that crashes is not tried again. Checked: a test with a forced crash in each of the layer, slow-layer, video and FFT threads, and the tests repeated with 4 and 8 copies of each at once (1,168 runs).
  - **Two older timing tests fail under that load, with or without these fixes.** `jumping_to_an_unfinished_frame_puts_it_first` has a 40 ms limit and fails in about a third of runs at 4 copies and almost all at 8. `slow_layer_publishes_each_iteration_and_stops_keeping_the_latest` failed 25 of 600 runs on the code before this step and 29 of 600 after, at 12 copies. Both pass when run normally. They were left alone.
- **M3 (Velox DPC names and save titles).** Confirmed on `1531 DPC HAADF-DF 12.0 Mx.emd`. Channels are now named from the file's record of how each was made: Filtered iDPC, iDPC, Filtered dDPC, dDPC, A-C and B-D, all matching HyperSpy. HAADF also matches. The four detector segments keep the names Velox shows (DF-A to DF-D), where HyperSpy says DFS(0,4) and so on. A processed save, and a picture of the original, now carry the channel's name instead of "DF-S". Checked: the real file against HyperSpy, a test of the naming and a test of the saved title.
- **L1, part (big-endian EMD pixels).** Confirmed: a pixel of 1 read as 256. Such a file now shows as unreadable, with the reason, as big-endian DM files already do. Checked: a test of the byte-order check, the audit's sample file, and a real Velox file still opens.

## Outcome

| # | Status | How it was checked | Commit |
|---|---|---|---|
| H1 | **Left for Nick** | Not changed, as asked. See below | |
| H2 | Fixed, with a limit | Tilted patterns: largest move 4.9 px to 0.05 px. 14 real images with known errors added | 6642ef4 |
| H3 | Fixed | Test. Real image at the audit's 6 patch sizes: every pixel no patch reached (3, 7, 10, 13, 0, 0) holds its original value | 258e2c4 |
| H4 | Fixed | Test of every filter with a NaN and both infinities | f9eb5c9 |
| H5 | Fixed | Tests, including read-ahead. About 40,000 damaged copies of files with no crash | 0075d3a |
| M1 | Fixed. The window doesn't show the count yet | Test with a missing tile | cad4f14 |
| M2 | Fixed | Test with the audit's image | 5b9438b |
| M3 | Fixed | Real DPC file against HyperSpy, and a saved file read back in HyperSpy | c56a8d0 |
| M4 | Fixed | Forced crash in each thread, repeated with 4 and 8 copies at once | 0075d3a, ab06960 |
| M5 | Fixed | Confirmed by reading the code. Test that a late frame reads correctly | aca01b8 |
| M6 | Fixed | Tests of the viewer and of video processing | aca01b8 |
| L1 | Half fixed | Big-endian files are refused (test and sample file). A (frames, y, x) layout is left: the shape alone can't tell it from Velox's (y, x, frames) | 2df3b34 |
| L2 | Left | Needs the Y pixel size carried through to the FFT. No inspected file has unequal pixels | |
| L3 | Left | Shows no wrong information. When to retry is a design choice | |
| L4 | Left | Speed only | |
| L5 | Left | Mac and Linux priorities: not wrong information or a crash | |
| L6 | Left | Needs a check that the file is unchanged, which touches how saves are requested | |

**After:** all 199 automated tests pass and the Mac check passes.

What you will see:

- **A damaged file** shows as unreadable or truncated, also while browsing past it, and the program carries on.
- **A NaN or infinite pixel** gives a clear message from the filters it would ruin, and the image stays as it was.
- **Scan-line Shift** no longer bends the top and bottom lines of a tilted lattice.
- **Patch-PCA** no longer leaves dark pixels at the edge, and can't run forever on a sparse image.
- **Velox DPC files** show Filtered iDPC, iDPC, Filtered dDPC, dDPC, A-C and B-D, and saves carry those names.
- **A filter that crashes** shows as that layer's error, and the view keeps working.
- **Channel mix** on a series says so when another channel has fewer frames.

Left to do or not checked:

- **H1 needs Nick's decision.** Wiener and ABSF still remove less noise on small images.
- **Scan-line Shift needs a decision on when it should run.** On 8 of 14 real images it does not remove known line errors even in the middle of the image, and on 5 of those it adds error. On 3 of the 5 this fix also makes the end lines worse (for example 1.0 to 4.1 px on `HAADF_15MX_0049`). Shift is on by default.
- The count of missing tiles is available to the window as `missing_tiles` but isn't shown yet.
- Two older timing tests can fail when many copies run at once, with or without these fixes.
- Nothing was run on a Mac beyond the compile check. How the messages look in the window needs Nick's eye.
