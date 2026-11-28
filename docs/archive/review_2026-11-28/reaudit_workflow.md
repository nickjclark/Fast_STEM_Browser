# Second audit, 28 Nov 2026: the analysis workflow, from opening data to a result

By one reviewer (with two read-only helpers), from the manual, the design notes and `app/src`; nothing was
run. Today's first review, `window.md`, the 26 Nov audit and `TODO.md` are left out unless there is something
new; Nick's earlier choices (no series align/average, recipes as files or batch output for now; Copy image
removed) are respected and appear only as dead ends. Traced / Read / Possible as in the first review; "(helper)"
where a finding rests on a helper's reading. Line numbers as of mid-afternoon 28 Nov.

## What could lose work

1. **Export can offer to overwrite the file on screen**: with no filters, Save / Export TIFF fills in the
   source's own name in its own folder for a `.hspy` or `.tif` source, and the system's "Replace?" becomes
   Replace (`save_ui.rs:357-363`, `:202-206`; `save/src/safe.rs:74-76`). For a 4D `.hspy` the copy is a 2D
   image. Traced (whether the rename gets through on Windows: Possible).
2. **A momentary network or USB drop empties the window** and stops the watch (`nav.rs:107-111` →
   `main.rs:692-696` → `nav.rs:365-391`); a 4D file's work is dropped too. Traced. (Also in the window-core
   report.)
3. **The folder watcher pulls you off the image you are working on**: on the newest file, a new file arrives
   and the selection jumps, whatever is going on (a filter selected, a measurement half-drawn, Patch-PCA
   running, the Noise2Void view open, 4D analysis); no way to switch it off (`main.rs:697-707`, `:292-298`).
   Traced.
4. **Noise2Void models are easy to lose**: Train after a run starts from scratch with no warning; Quit doesn't
   ask about an unsaved model; Load model replaces one without asking; a model only in a filter can't be saved
   (helper). Traced.
5. **Quit asks about nothing except a running save** (Patch-PCA on all frames, video processing, training,
   4D results go without a question). Traced.

## By task

**Browsing**: every new file opens on its first channel (HAADF → the next file's first detector; filters land
there too; `main.rs:275-280`, `:509`); no way to set or correct a pixel size; measurements and FFT marks belong
to one channel; dropping several files opens only the first.

**One image**: a click on a weak FFT spot does nothing with no message (`marks.rs:139`); no point or count
tool for atoms/columns, and Patch-PCA's peaks can't be copied; Export PNG leaves out measurements and rulers
(the manual says otherwise, `viewer.md:720`); a picture of what is on screen goes only to the clipboard, and
includes the FFT unless the column is folded; the scale bar can't be chosen; on a laptop screen the bottom
panels (190 + 230 px fixed) leave about 200 px of image (`layout.rs:61-83`).

**Filters**: a slow filter that started by itself makes the stack the image's own, so Keep filters stops
following your changes for every image you paused on (`follow.rs:154-160`, `layers_ui.rs:920-922`); an emptied
stack stays bare; no way to put the current filters on an image that has its own; the recipe can't be used
again (only in `.hspy`, never read back; TIFF has none); remembered filters only for the same build and from
the last image shown.

**Series**: no choice of frames when exporting; switching channel goes back to frame 1 (`main.rs:799-811`).

**Comparing files**: no way (open in `TODO.md`).

**Noise2Void**: Use as filter ignores the view's Output and Average flips, goes on top of other filters, and
training again adds a second Noise2Void filter; no warning when Keep filters carries the model to another
channel or magnification; images that got a copy keep the old model after a model change (`follow.rs:53-70`
compares names and settings, not the model); a remembered DecoNoising stack comes back empty
(`saved.rs:67-85`); moving the settings folder leaves the presets and the add-on's location behind; the view's
look doesn't follow Display; Esc, ← →, Fit/1:1 and Ctrl+S act on what is behind the view; Stop shows no
"Stopping…"; closing the view leaves training running with nothing shown; with the trainer missing the view
shows only "Installed" (helper).

**4D** (helper, main claims checked): a press inside the bright-field disc grabs the dark-field ring (a
ring's inside ignores its hole); the manual says CoM follows a dragged detector, the code switches back to the
detector's image; the pattern scale reads in mrad from the default 20 mrad; one pattern can't be held on
screen; nothing works until every pattern is read; the total-counts image can't be brought back after reading;
the bright disc's centre is automatic only; detector sizes can't be typed or read in mrad; the turn control is
only in Detectors; Rebuild from looks like it does nothing while a component is shown; failures appear only in
closed menus; Centre patterns with no disc retries every 100 ms silently; saved results don't record how they
were made, and share one default name; no export of a pattern or component pattern; a MIB with no flyback gaps
and a non-square frame count becomes one row; one bad frame throws away the read.

**Spectrum images**: a dead end after opening (the engine has sums, windows and PCA; the look is open).

**Coming back later**: lost at a restart: every other image's filters, measurements and marks; the FFT's
window, padding and colour map; Display gamma and limits; panel sizes and the window's size and position
(always 1600 x 1000, `main.rs:1239-1241`); the last save folder and options; all 4D settings.

## The same action, done differently

Esc, ← →, right-click, double-click, wheel/pinch, Fit/1:1, Ctrl+S and the Display section each act
differently (or on the hidden view) in the Noise2Void view and the 4D panes; right-click deletes at once on a
4D detector or a Bragg aperture, opens a menu elsewhere.

## Where the manual disagrees with the code

`viewer.md:871` (Add as filter; fixed in `1ad5459`), `:344-346` (CoM follows a drag), `:317-319` (px until the
angle is known), `:720` (measurements in exported pictures), `:363` (card's name with the PCA result),
`:875-876` (Stop frees the card's memory, only partly), `:921` ("Stacks can't yet be applied to other files"),
`:543` (following the newest in name order).

## Proposed changes, most valuable first

1. Never offer to overwrite the file on screen (a suffix; refuse to replace a file the viewer has open). S.
2. A drive that drops for a moment doesn't empty the window; retry with longer gaps. S.
3. The folder watcher doesn't move you while you work; the status line says "New file: name" instead. S.
4. Noise2Void models can't be lost without warning (Train after a run, Load, Quit; the filter row can save its
   model). S-M.
5. Quit asks while long work would be lost. S.
6. The next file opens on the same channel by name; switching channel keeps the frame. S.
7. Keep filters keeps following until you change something yourself; "Use the last image's filters". S-M.
8. "Export view PNG…": the Copy all panels picture to a file; or say Export PNG has no measurements. S.
9. Remembered filters survive an update when every setting still fits. S.
10. The bottom panels open at a share of the window's height. S.
11. A click on the FFT that finds no spot says so, with Shift-click to mark it anyway. S.
12. Copy as text on every list of numbers (measurements, FFT marks, Bragg lattices, Patch-PCA peaks, region
    statistics). S each.
13. Set the pixel size by hand (or from a marked FFT spot of known spacing). M.
14. A series' Save and Export TIFF offer This frame / All / From…to; PNG as numbered files. M.
15. Use as filter matches what the view showed, goes at the bottom of the stack, replaces an earlier one. S.
16. 4D: a press inside the bright-field disc takes the disc. S.
17. 4D: CoM and DPC stay on while a detector is dragged; "Sum" back. S.
18. 4D: a failed job says so where its progress was; Centre patterns stops retrying. S.
19. 4D: saved results say how they were made; names say what they are. S-M.
20. 4D: click the scan image to hold a pattern; the status line shows the pattern's value and position. M.
21. 4D: "Use this disc" sets the centre and radius for SSB, Guess, Centre and mrad; mrad only once the angle is
    read or typed. M.
22. Noise2Void filter rows warn on a pixel size or channel far from the model's. S.
23. Noise2Void housekeeping: presets and add-on location move with the settings folder; "Use an add-on already
    on this computer…"; a plain message when the trainer is missing. S.
24. A Points tool under Measure (numbered points, count, positions, Copy). M.
25. The window's size and position remembered; a first window fits above the taskbar. S.
26. 4D: export the pattern on screen. M.
27. Recipes in the smallest form (read the `.hspy`'s own; TIFF description). M. Nick set recipes aside.
28. Compare two files (pin a tile as the other half of Split image). L.
29. Spectrum images, a first view. L. Nick's open decision.
30. An interface size setting (75-200 %, remembered). S.
