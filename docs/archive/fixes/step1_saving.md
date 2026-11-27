# Step 1a: saving

From `docs/archive/review_2026-11-23.md`. Each fix gets its own commit and, where practical, an automated test.

**Before:** Save can write wrong or incomplete data without saying so.

| # | Problem | Status | How it was checked | Commit |
|---|---|---|---|---|
| A1 | Changing image during the save dialog writes the wrong image | Fixed | Test: a save built from what was chosen keeps that image, frame, channel and layers. It was written with the fix, so it was not seen failing first. That the window uses only this copy was checked by reading the code; not tried by hand | ca9a892 |
| A2 | A failed layer is saved as if applied | Fixed | Test: a layer failing on frame 3 of 3 stops the save with a message naming the layer and frame (seen failing first). Test: a frame a layer failed on is shown but never offered for saving | 34a82cf |
| A3 | Patch-PCA can reuse its quick preview as the final result | Fixed | Test reproduces the bug: a second run brought back the quick result as final (seen failing first, now passes). Tests: a quick result is published only as a preview, and is never kept as a saved frame. If stopped early, the image is labelled as a quick preview | d6b3a33 |
| A4 | Long videos are saved short while saying "all frames" | Fixed | Tests on a 5-frame file with 2 frames in memory: the save had 2 frames before the fix, now all 5 with correct values, plain and chunked, HDF5 and TIFF. A failure on a frame not in memory writes nothing. Real run through the app: 140-frame, 2048 px stack (over the 2 GB cap of 128 frames) saved all 140; frames past the cap match SciPy | d28882c |
| A5 | Viewer and saved file can disagree on calibration | Fixed | Test: for a stack whose frames disagree, the viewer showed no scale while the file got the first frame's (seen failing first). Both now use one reader and give no scale. Test: a Velox file gives the same pixel size, offset and unit to both | 3fabcd1 |
| A6 | Saved layer settings are stored by position | Fixed | Test: settings are stored by name with a format version (seen failing first). Tests: moving a setting stores the same thing, every built-in filter has distinct names, the old by-position format and newer formats are refused rather than guessed | 32f7a47 |
| A7 | `--clear-cache` deletes the whole folder it is given | Fixed | Test: a folder with other files, near-miss names and a sub-folder keeps all of them and loses only the viewer's thumbnails (seen failing on the old code: it deleted notes.txt) | 4f79431 |

**After:**

What you will see:

- **Save keeps to what you chose.** The image, frame, channel, layers and options are fixed when you choose Save, and the options window names the image. Selecting something else while a dialog is open changes nothing.
- **A failed layer stops the save.** The message names the layer and the frame, and nothing is written.
- **Patch-PCA's quick preview is only ever a preview.** While it is on screen it is labelled as one, including if you stop the run early. Saving then runs the full calculation.
- **Long videos save completely.** A save with layers covers every frame in the file, and the dialog gives the true count. Frames past the viewer's 2 GB limit are read from the file as they are saved.
- **Viewer and saved file agree on calibration.** If a stack's frames disagree on pixel size, neither claims a scale.
- **Layer settings are stored by name,** with a format version. A file in the old by-position format, or a newer format, is refused rather than guessed at.
- **`--clear-cache` deletes only the viewer's thumbnails.** Other files, sub-folders and the folder itself stay.

Round trips through the app's save path, loaded with HyperSpy:

- `scripts/check_save.py`: 17 of 17 checks pass on a DM4, the 100-frame stack and an 11-channel EMD.
- With layers: Gaussian on the DM4 and EMD matches SciPy. Patch-PCA on the DM4 saves its result and settings.
- A made-up 140-frame, 2048 px stack, over the 128 frames the viewer holds, saved all 140. Frames on both sides of the limit match SciPy.

Left to do or not checked:

- A1 is covered by a test of the saved request and by reading the code. Changing image during a real save dialog has not been tried by hand, and the new line in the options window needs Nick's eye.
- Saves of the original data still read the whole file into memory. So does opening a compressed EMD. A file larger than the RAM can fail, but can't be saved short.
- A save with layers holds up to about 1.5 GB of its own, on top of what the viewer already holds. The whole app peaked at 5.3 GB on the 2.3 GB test stack.
- A 16-bit TIFF of a processed video over 1 GB processes its frames twice, once to find the range.
- A setting's stored name comes from its label, because the filter files were being changed by another fix. Renaming a label changes the name, and older files would then show that setting as unknown. Nothing reads layer stacks back into the viewer yet.
