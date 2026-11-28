# Third pass, 28 Nov 2026: what can freeze the window, and how clear the progress is

Read-only, by one reviewer with two helpers, at `fbf90b7`. Traced / Read / Possible as in the first review;
times are estimates from sizes unless stated (4k = 16 MP, 8k = 64 MP, 16k = 268 MP).

**Sound:** no lock of the Loader, Scheduler, layer Engine, Video, FFT worker or Patch-PCA's stores is held
during slow work; no wait on the window's thread in normal use (only at exit: the save's 5 s and the settings
join); listing, Info reads, saving, dialogs and Noise2Void save/load/denoise are off the window's thread.

## Freezes, worst first

1. **An image not yet on the card is copied whole in one frame** (`view.rs:666-681`, `copy_at_once`
   `:265-267`): 4k 10-25 ms, 8k 50-100 ms, 16k 150-400 ms; on the first image, a distant tile, Home/End,
   flicking faster than read-ahead. Fix: show the 4x4 shrunk copy or thumbnail first, then copy in bands. M.
   Traced.
2. **Gigabytes freed on the window's thread**: a replaced series up to 2 GB (`main.rs:841`, `:848`); a
   stopped video run up to 4 GB, inside the video lock (`video.rs:246-251` via `layers_ui.rs:606-611`); SSB's
   first step (`fourd_ui.rs:415`, `:435`, `:945`); the 16 GB 4D map on leaving (`:1203`); a Centre/Bin
   result replacing the held data (`:686`, `:704`). Fix: one shared `drop_later`. S.
3. **Deleting the Noise2Void add-on freezes the window** 0.5-5 s (`n2v_addon_ui.rs:164-180`: two trainer
   drops of up to 0.5 s each, then `remove_dir_all` of 4.4 GB). Fix: a thread and "Removing…". S. Traced.
4. **Measurements worked out on the window's thread** every frame a region is dragged and every playback
   frame (`measure_ui.rs:233-273` from `:671`): 8k 15-40 ms, 16k 60-150 ms on 16 threads. M. Read.
5. **The 4x4 shrunk copy made on the window's thread** when a full result arrives (`layers_ui.rs:713`,
   `compare.rs:410`, up to 3 sides): 16k 60-120 ms a side. Fix: in the engine worker. S. Read.
6. **4D iCoM/iDPC integrated on the window's thread** (`fourd_ui.rs:912-917` → `com::integrate`, three FFTs
   with new plans each time) on every CoM arrival and turn drag: 6 ms at 254², 0.2-0.4 s at 1024². S-M.
7. **Noise2Void view**: whole-frame pictures on open/frame change/new run/preview (4k 30-60 ms, 8k-16k
   150-300 ms); the reader converts a whole image while holding the state lock (`client.rs:229-231`,
   `:481`), and `denoise` copies it while holding it (`:339-343`): ~0.5 s for a 16k preview. S-M. Read.
8. **Each new frame copied whole to the card during filtered playback** (`layers_ui.rs:443-463`,
   `view.rs:784-790`, `main_view.rs:384`): 4k 5-15 ms, 8k 30-60 ms a frame. M.
9. **Peaks and Component maps draw up to 200,000 dots a frame** (`layer_views.rs:23`, `:128-131`): 20-60 ms
   while panning. Cap or draw once into a texture. S.
10. **4D small sorts and a file read on the window's thread**: `bright_disc` per CoM job and twice on
    arrival, hot-pixel search on a tick (10-30 ms each); `fourd::microscope` reads an HDF5 beside the data
    (`:623`), up to a network timeout. S.
11. **Start-up stalls if the last folder is on an unreachable network drive** (`prefs.rs:390` `is_file()`
    from `main.rs:448`; `prefs.rs:43`; `n2v_addon_ui.rs:23`): an SMB timeout of 20-60 s before the window
    appears. Fix: hand the last file to the lister. S. Read (trigger Possible).
12. **The layer engine frees evicted results while holding its cache lock** (`engine.rs:169-181`), which the
    window takes every frame. S. Possible.
13. **Small per-frame work**: Settings reads the add-on's `lib/` every frame (`n2v_addon_ui.rs:157`);
    `meta_menu` key set; Info search lowercases every tag; 4D detector mask rebuilt every drag frame;
    `stats_for` 1 MB copy; Save canonicalizes paths (`save_ui.rs:216`).
14. **Parallel work started on the window's thread shares rayon's global pool** with the tool extras
    (`layer_tools.rs:210-214`, `bragg_ui.rs:297-301`) and the loader's shrink (`loader.rs:192`). S. Possible.

Still happening, not freezes: the FFT worked out with nothing showing it; redraw every frame during a
full-resolution run; a held arrow key resubmits work ~30 times a second; 4D dropped jobs keep running;
leaving a file doesn't stop the matrix making.

## Progress bars and long jobs, worst first

1. **Patch-PCA and the Noise2Void filter: progress barely shows.** Nothing redraws while a slow layer runs
   (`engine.rs:856-865`, `layers_ui.rs:533`); the 2 px line (`rows.rs:83-88`) moves only on mouse moves; no
   words (stage names thrown away, `pca_layer.rs:481`); no time left (13 s fits); the labelled bar exists
   only in the unused `Show::All`. S-M. Traced.
2. **"Full resolution" sits at 0 % for most slow filters** (only Non-local means and Mains report), restarts
   per layer in a stack (`engine.rs:647`), hidden with the column folded (`layers_ui.rs:1044-1052`). M.
3. **4D Centre and Bin**: with no bright disc the error goes to `f.note` (shown only with no data held) and
   Centre stays ticked, so "Centring patterns 0 %" flickers for ever; Stop doesn't stop the copy (17 GB);
   ticking again starts a second; the bar jumps 0 → 50 %. M. Traced.
4. **Opening an image or series: only "Reading…"** (`main_view.rs:20-28`): no bar, size, time left or Stop;
   a series not read ahead shows only its thumbnail until every frame is read; reads can't be stopped. M.
5. **4D reading**: the bar steps per 1 GB group (`fourd.rs:554`), sits at 100 % while the mean and the card
   start, has no time left, and never says it is binning to fit in memory; after Stop, "Can't read the
   patterns: stopped" can't be undone without leaving the file. S. Read.
6. **4D matrix for PCA and NMF**: its Stop is a fresh flag nothing reads (`fourd_ui.rs:1916-1920`); leaving
   the file doesn't stop it; Rebuild with Hot pixels on cleared the hot mask and restarted it (fixed with the
   re-review). S-M. Traced.
7. **4D SSB, PCA, NMF bars**: SSB reports from a parallel loop but progress is per thread
   (`fourd.rs:998-1003`, `:1050-1061`), so it sits at 0 %; PCA 5/20/45 % then nothing; NMF vanishes at
   ~89 %; Stop checked only between passes, no "Stopping…". S-M. Read.
8. **4D failures show only in menus**; CoM/DPC over the whole pattern (1-2 s) and the new sum after
   Centre/Bin show nothing; all 4D bars hidden with the FFT swapped in. S.
9. **Whole-video processing has no Stop and no time left** for stacks without a slow layer
   (`layers_ui.rs:938-955`, `:1032-1043`). S. Traced.
10. **The Noise2Void filter sits at 5 %, then 20 %** for the whole denoise (`n2v/filter.rs:109-132`). S-M.
11. **Save and export**: "Reading the original data" at 0 % with no Cancel during it (`export.rs:807-817`);
    processed saves give no frame number; processed PNG jumps 0 → 80 %; empty text at start. S.
12. **Moving to another folder keeps showing the old folder's files** until the listing arrives
    (`nav.rs:251-263`, `:622-627`). S. Traced.
13. **Add-on download**: no speed or time left; the bar drops back to 0 at Unpacking; Cancel during
    unpacking has no "Cancelling…"; deleting freezes. S.
14. **The bar disappears before the full result appears**; a stopped preview has no label in the After view
    (`engine.rs:941-946`, `layers_ui.rs:979-992`, `main_view.rs:135-140`). S.
15. **Noise2Void training**: the bar is good; "Passing the frames" has no bar; "Starting…" covers seconds;
    Stop shows no "Stopping…"; closing the view leaves training running with nothing shown. S.
16. **Bragg's FFT**: clicks wait silently; a failure says nothing. S.
17. **Small**: thumbnails' reasons not in the hover text; the Full-resolution bar flashes on fast filters; a
    held arrow key resets Patch-PCA's line.

## First fixes, as the reviewer would order them

1. Redraw every 200 ms while any slow or full-resolution job runs, and overall stack progress.
2. One shared `drop_later` for big buffers; add-on deletion on a thread.
3. 4D Centre/Bin: stop the retry loop, a real stop flag; a real Stop for the matrix.
4. Big single images copied to the card in slices, the shrunk copy first.
5. The first frame of a series first; loader reads that can be stopped.
6. The shrunk copy and the measurements off the window's thread.
