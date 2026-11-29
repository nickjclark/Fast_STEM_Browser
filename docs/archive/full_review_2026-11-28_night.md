# Full review, night of 28 Nov 2026

A read-only review of the whole code (about 56,000 lines) in five parts: files and the browser;
the filter stack; 4D-STEM and spectrum images; saving and Noise2Void; the window. Each finding was
checked against the code; anything already in `review_2026-11-28.md` (all its rounds), its folder,
`audit_2026-11-26.md` or `crop_bin_rotate_window_2026-11-28.md` was left out. Nothing was changed
for it. Line numbers are as of commit `df185fb`.

The bugs are for Nick to choose. The speed and memory items (the last section) are inputs to the
final speed and efficiency pass he asked for.

## Can close the program

1. **Comparing two filters on an image with a hand-set pixel size, or a 4D image**
   (`app/src/compare.rs:394`, frame set at `layers_ui.rs:734`, built at `:785`/`:808`). The
   frame slot of the image's identity holds frame + image version, and the version is a large
   number for an image with a hand-set pixel size (`loader.rs:51`) and 1, 2, ... for 4D detector
   images. `cmp.take` uses it as the frame, so `Side::pixels` (`compare.rs:242`) reads past the
   data and the rulers (`marks.rs:274`) or a profile (`measure_ui.rs:337`) panic on the window's
   thread. Steps: Set scale, two filters, Split image (or Before), an FFT mark or a line profile,
   then select the lower filter and press Up. Fix: pass the real frame, or keep the version out
   of the frame slot. *Introduced by Set scale, 28 Nov.*
2. **A damaged TIFF while browsing** (`crates/engine/src/reader/tif.rs:119-121`, `:234-237`,
   `:407`, `:435`). The `tiff` crate's only guard on a tag's value count is against the decoding
   buffer size, which `decoder()` sets to the largest number there is; a count from the file goes
   into `Vec::with_capacity`. One tag with count 0xFFFFFFF0 asks for 137 GB and the process aborts
   (no `catch_unwind` catches that), at the thumbnail, Info or open. Real files pay too: a 3 MB
   ICC profile becomes about 100 MB at every scan. Fix: a bounded buffer size on the decoder that
   reads tags, and tags whose count x size is over `MOST_TEXT` skipped unread.
3. **A 4D file on a Thunderbolt, iSCSI or virtual disk** (`crates/engine/src/fourd.rs:173`, with
   `:144`). Only USB, FireWire, SD and MMC count as removable, so these are memory-mapped; pulling
   the cable or losing the network raises an in-page error that ends the viewer, which reading
   through handles exists to prevent. Fix: map only on a list of internal buses, or always read
   through handles (2.5 s against 2.5 to 2.7 s for the 17 GB hold, `4dstem_design.md`).

## Bugs

Files and the browser:
4. **Read-ahead can read the same huge file for ever** (`crates/engine/src/loader.rs:145-155`,
   `:230-241`, `:256-269`). The image just read can be the one evicted, so it is read again. A
   folder of 16384² images (1 GB each) with the shown image and three read-aheads exactly at the
   4 GB budget: the fifth is read, dropped, read, without end, each time a 1 GB read, statistics
   on all cores and a GPU offer, and the window redraws without pause. Fix: remember an image
   dropped straight after its read as "no room" until the next `want()`.
5. **A file kept on screen while the name filter hides it can't change channel or be re-read**
   (`app/src/main.rs:587-588`, `:1082-1087`, `:781`): `request_loads` asks for nothing while the
   file is held; another channel shows "Reading..." for good. Fix: read the held file first.
6. **The folder watcher can pass on a file still being written** (`crates/engine/src/listing.rs:205-216`):
   a file still changing is pushed with its new entry whenever another file settles in the same
   poll, so the window reads the half-written file. Fix: keep the old entry while it changes.
7. **On network drives "unchanged for one poll" can be met while a file grows**
   (`listing.rs:203-218`, `app/src/nav.rs:48-50`): NFS and SMB cache file sizes for 3 to 10 s.
   Fix: on network drives, unchanged for longer than those caches (say 12 s). Not tried.
8. **The browser's detector filter can lose a file's facts** (`app/src/main.rs:796`, `:821-822`):
   thumbnail results are taken newest first and the rough one's meta (no voltage or detectors)
   overwrites the full one's; such files then pass every detector filter. Fix: take results in
   order and replace the meta only from a later stage.

The filter stack:
9. **Strain's Maps view and Bragg's Outputs view are blank or wrong for fine lattices**
   (`crates/engine/src/layers/gpa.rs:285-290`, `bragg.rs:243-255`, with `spectral.rs:942`). Both
   shrink the image to 512 px first; GPA then gives nothing for spacings under 2k px (k the
   shrink), and Bragg drops every aperture past the shrunk image's finest frequency. A 4096² image
   with a 12 px lattice: Maps empty, Lattice 1 flat, The rest the whole image. Fix: choose the
   shrink from the spots, or a full-resolution central piece; say so when it can't be shown.
10. **Patch-PCA can't run above a crop, bin or rotate** (`pca_layer.rs:566-569`): Patches from
    defaults to the original, which is then another size. Hidden until crop, bin and rotate are
    offered. Fix: a level below the last size change means the layer's own input.

4D-STEM:
11. **Rebuild from isn't applied while centre of mass, DPC or SSB is on screen**
    (`app/src/fourd_ui.rs:859-875`, `:884-943`, against `:947-975`): their branches return before
    the rebuilt data is swapped in. Fix: move that block above them.
12. **The microscope's side file is read on the window's thread** (`fourd_ui.rs:630`, calling
    `fourd.rs:1155-1176`), with no online-only check or crash guard: a freeze on a slow share, and
    a damaged side file could end the viewer. Fix: read it in the background hold.
13. **A first SSB, Guess, PCA or NMF run is cancelled without a word by Hot pixels or Cross**
    (`fourd_ui.rs:408-416`). Fix: restart it on the new mask, or say it stopped.
14. **Centre patterns counts the masked pixels** (`fourd_ui.rs:737-739`), so a raw Merlin Quad's
    cross through the disc under-corrects the drift. Fix: build the disc with the mask.
15. **The bright disc is found wrongly when it covers over half the pattern** (`fourd.rs:1123`):
    the median is then inside the disc. Fix: the background from the pattern's border, or Otsu.

Saving and Noise2Void:
16. **A loaded model is still taken as loaded after the trainer restarts** (`app/src/n2v_ui.rs:254-266`,
    `:239-247`): Train from model then fails with "no model loaded" on every press. Fix: clear it
    when a new trainer starts.
17. **Save > Original > All channels puts a hand-set pixel size on the channel on screen only**
    (`crates/engine/src/export.rs:792-795`, `:868`). Fix: apply it to every channel.
18. **Each output cancelled or failed part way leaves the files already written** and says only
    "Cancelled" (`app/src/save_ui.rs:313-322`, `:501-502`); the manual says nothing is left. Fix:
    say how many were saved, or remove them.
19. **The Noise2Void filter's model load can wait behind a denoise it gave up on** and fail after
    60 s (`crates/engine/src/n2v/filter.rs:116-119`, `client.rs:156`, `:401`).
20. **A complete .hspy save can be reported as failed** (`crates/save/src/hdf5.rs:111`): an error
    reading the file's size after the rename is taken as a failure. Fix: as TIFF and PNG do.

The window:
21. **The same frame + version number is used as a frame in three more places**
    (`layers_ui.rs:582`, `:574`, `engine.rs:556-567`): Copy all panels says "Still working" for
    good on a filtered video with a hand-set pixel size; Channel mix on a series with one fails.
    The same fix as 1.
22. **Undo is flooded while an Angle or a polygon is being placed** (`measure_ui.rs:721-726`,
    `:740-744`, `history.rs:80-99`): the point following the pointer changes the fingerprint every
    frame, so a few seconds make 180 steps and push earlier changes out. Fix: record nothing
    while one is open.
23. **Redo loses a folder-wide scale** (`history.rs:121-125`, `measure_ui.rs:206-211`): it puts back
    this file's size only. Fix: keep the rule in the snapshot.
24. **FFT measurements go stale when the pixel size changes** (`measure_ui.rs:679-686`, `:916-921`):
    their points are in 1/nm or 1/px, fixed when drawn. Fix: store cycles per pixel, as marks do.
25. **A 4D file's folded column is saved as the user's setting** (`prefs.rs:427`, `fourd_ui.rs:598-599`).
26. **Bragg's tool state outlives its layer and image** (`bragg_ui.rs:105-111`): a half-placed
    polygon or Rectangle's first spot carries to the next image; Esc during a drag finishes it on
    reselecting. Fix: reset on deselect and on a new image.

Smaller:
27. Hidden and system entries are listed (`listing.rs:66-104`): `._` AppleDouble files, recycle
    bins, `__MACOSX`.
28. Subfolders are grouped in byte order, not natural order (`listing.rs:131`).
29. Noise2Void's time estimate learns a figure that includes the live images and set-up, and a
    short run overwrites a long one (`n2v_ui.rs:340-348`, `client.rs:481-483`).
30. The measurement and lattice CSVs hold the on-screen text ("1.234 nm  ·  45.3°"), not numbers,
    and no byte-order mark, so Excel shows "Â·" (`app/src/csv_out.rs:41-44`).
31. Install from a file says "Installing the NVIDIA add-on..." while the picker is still open,
    names the radio choice not the file's kind, and another system's package says "no libraries"
    (`app/src/n2v_addon_ui.rs:299-315`).
32. A saved recipe's Noise2Void layer doesn't say which model (`export.rs:213-234`).
33. `pca` library: Auto peak distance can crash on an absurd pixel size
    (`crates/pca/src/lattice.rs:22-35`); not reached from the viewer.

## Speed and memory

34. **Strain (GPA) at full size holds about 15 times the image** (`gpa.rs:129-150`, `:160-180`,
    `:376-378`): all 8 maps worked out when one is shown, a list of every pixel's index for the
    reference, and uncancellable single-thread medians; about 15 GB at 16k².
35. **Bragg's box and polygon masks are stamped on one thread with no stop** (`spectral.rs:919-935`,
    `:956-971`): a 64-point polygon on a 16k image, about 10 s that can't be stopped.
36. **Background work now shares the FFT pool at the window's priority** (`dsp.rs:915-931`): a
    video run's or a save's FFTs queue with the window's own (since the FFT pool, 28 Nov).
37. **Mains makes a new thread pool for every measurement** (`filters.rs:704-715`): about 30
    threads made and ended per video frame, above the video's priority.
38. **Bragg's Outputs view repeats the same FFT work for each picture** (`bragg.rs:249-255`).
39. **Each output works out the whole stack again for every output** (`export.rs:159-173`):
    Patch-PCA or Noise2Void below Bragg runs once per output.
40. **Noise2Void's Load-model preview and the image after Stop can take minutes with no Cancel**
    on a processor with Average flips (`n2v_ui.rs:928`).
41. **Undo snapshots copy worked-out profiles** (`history.rs:87`, `measure_ui.rs:511-513`): about
    50 MB per image at 200 steps of a 4k profile.
42. **A hand-set pixel size defeats the graphics card's read-ahead** (`loader.rs:47-52`,
    `view.rs:172-174`, `main.rs:339`, `:864-868`): every image copied whole when shown, both
    copies held.
43. **`coarse_sums` reads far too many frames for a one-row scan** (`fourd.rs:345-346`): 16,250
    reads instead of 4,096 for 65,000 frames, at every open and thumbnail.
44. **A 4D HDF5 file is opened three times for one thumbnail** (`reader.rs:247-248`,
    `sched.rs:165-166`, `:245-248`), each walking the whole chunk index.

## Fixed on 29 Nov

Every bug above, 1 to 33, on `review-2026-11-28`, each with a test where the code can be run
without the window. Notes on the fixes that differ from the suggestion:
- 7: 12 s on network drives (Windows: a share or a mapped drive; Linux and Mac: NFS, SMB and the
  like from the mount table); a local disk keeps the two-poll rule.
- 9: Maps and Outputs show the middle of the image at full detail when shrinking would lose the
  lattice, titled "Maps, centre" and "Outputs, centre".
- 13: the runs stopped are started again on the new mask.
- 15: the background is the median of the pattern's edge.
- 18: the files written stay; the message says how many ("Cancelled (3 of 8 saved)").
- 19: a denoise given up on ends its trainer; the next use starts another.
- 30: the measurement table has one row per quantity (value and unit); the lattice table's
  spacings are numbers with the unit in the heading; both start with the UTF-8 mark.
- 32: the record of the filters names a Noise2Void layer's model (`about`).

Checked by building only, as they are in the window's own code: 11 (Rebuild from before the
centre of mass, DPC and SSB) and 20 (the size read after the rename).

## The speed pass that followed

Done, with tests: 34 (Strain makes only the map shown; reference medians from a sample; stop
checked throughout), 35 (Bragg's boxes and polygons stamped on every core, and can be stopped: a
64-point polygon on a 4096 px image, 578 to 240 ms on 32 threads), 36 (background FFTs on their own
pool at the lowest priority), 37 (one Mains pool kept), 41 (undo snapshots without profiles), 43
(a one-row scan reads 4,096 patterns), 44 (one open per 4D thumbnail; small, about 10 ms of 400).
Not done: 38 (Bragg's Outputs view at 512 px, a small gain), 39 (Each output: needs saving
restructured, for a rare save), 40 (previews without Average flips would change what is shown:
Nick's call), 42 (window drawing code that can only be checked on screen).

Also in that pass, before the review: the FFT only worked out while a pane shows it; a held arrow
key previews until let go; a file read whole when opened makes its thumbnail from that one open;
4D's turn with least curl worked out in one pass; 4D products with AVX2; FFTs on at most 8 threads
(`STEM_FFT_THREADS` for timing other limits). The testing kit's run afterwards on the Ryzen 9
9950X (`../STEM_Viewer_testing/results/DESKTOP-SFP86UL-2026-11-28-2353.txt`, every test passing):

| | Before (21:23) | After (23:53) |
|---|---|---|
| 4D PCA, processor only, 515 x 515 patterns | 15.4 s | 6.7 s |
| 4D NMF, processor only, 515 x 515 patterns | 18.9 s | 9.1 s |
| 4D PCA and NMF, processor only, 4 threads, binned 4 x 4 | 4.3 s and 4.9 s | 1.3 s and 1.9 s |
| 4D turn with least curl | 70 ms | under 1 ms |
| Wiener / ABSF at 2048², 32 threads / 2 threads | 99 / 164 ms | 77 / 147 ms |
| FFT 1024² / 2250², 32 threads (forward) | 2.0 / 6.0 ms | 0.8 / 4.2 ms |

## Looked sound

The engine's size changes (`infos`, `sized`, `apply_plane`) and Crop, Bin and Rotate; Bragg's box
and polygon storage and stamping; GPA's maths and reference area; the FFT pool's correctness;
`best_turn` (its derivation checked against `curl`); the AVX2 products (the `unsafe` sound, the
results identical); the held-arrow change; FFTs only for panes drawn; save safety (temporary file
and rename, the guard on the file being viewed); the add-on's zip checks; the trainer protocol;
bfloat16; the spectrum engine; the GPU crate; reader size checks; nothing left locked.
