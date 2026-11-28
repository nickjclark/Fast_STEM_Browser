# Second audit, 28 Nov 2026: the engine outside the filters

Readers, loader, listing, metadata, export, 4D, spectrum images, Noise2Void client and add-on. Read-only, by
one reviewer; nothing in the first review is repeated. Paths relative to `crates/engine/src/`. Traced /
Read / Possible as in the first review. Line numbers as of commit 9c3d9ea.

## Bugs

1. **A damaged Velox file can end the viewer while browsing.** `metadata.rs:366-369` (`json_text`) and
   `:397-406` (`emd_frame_json`) read a dataset at its declared size with no limit; for unallocated storage
   hdf5-pure allocates that size (`vec![0u8; len]`), and a failed allocation aborts (`catch_unwind` at
   `metadata.rs:132` can't catch it). Reached from the Final thumbnail (`sched.rs:202` → `thumb.rs:71`) and
   Info. `small_text` elsewhere counts elements, not bytes (`reader.rs:309`, `export.rs:360,372`). Fix: one
   `reader::velox_json(ds)` bounded by shape x type size, used by all four modules. Traced.
2. **Saving from a HyperSpy file named `.hdf5` or `.h5` fails, and Info is empty for them.**
   `export::source_info` (`export.rs:203-213`) sends them to `emd_info`; `metadata::read`/`all_tags`
   (`metadata.rs:113-120`, `:605-611`) refuse `.hdf5`, `.h5`, `.mib`. The extension is matched separately in
   8 places (`reader.rs:222`, `:231`; `metadata.rs:113`, `:605`; `export.rs:188`, `:204-209`; `fourd.rs:932`;
   `spectrum/velox.rs:280`). Fix: one `reader::kind(path)`. Traced.
3. **4D: an empty scan is accepted and header sizes aren't checked.** `open_hdf5` (`fourd.rs:1050-1079`)
   accepts [0, w, ...] (a resizable dataset before its first row: an acquisition stopped early or still
   running); `open_4d` builds an image with h = 0 (`reader.rs:259-261`) and `for_rows`' `clamp(1, h)`
   (`reader.rs:788`) panics; `Held::pattern` indexes empty data (`fourd.rs:625`). Unchecked products:
   `det[0]*det[1]*px.bytes()` and `hsize + ...` (`:961`), `scan[0]*scan[1]` (`:105`, `:1064`), `held_size`
   (`:365`); `hold_as`'s unsafe writes (`:438`) assume `per*n` (`:401`) didn't wrap. Traced to the panic.
4. **A 4D file on a network share or USB disk can end the viewer.** Read through a memory map
   (`fourd.rs:54`, `:770-774`): if the storage goes away mid-read, touching a page raises SIGBUS /
   EXCEPTION_IN_PAGE_ERROR. Fix: map only on local fixed disks, else positional reads per worker
   (`reader::read_at` exists; `examples/read_speed_check.rs` measures it). Possible.
5. **Info shows the wrong image's facts after an odd image in an EMD.** `metadata.rs:422-428`: `read_emd`
   skips non-2-D/3-D datasets (shifting later indices) and one unreadable dataset (`?`) loses all; Info
   indexes `images.get(channel)`. Fix: push a default `ImageMeta`; also `emd_tags` (`:649-652`). Read.
6. **A processed save of a truncated DM file fails** (`export::expand_dm_arrays`, `export.rs:252-299`): one
   tag array past the end fails the save; no total cap (a 16 MB array becomes ~0.5 GB of JSON). Read.
7. **Following linked folders (the first review's fix for its #9) would loop for ever**: `walk`
   (`listing.rs:49-81`) has no depth limit or record of folders seen. Add both with that fix. Read.
8. **One stray line on the trainer's output ends the Noise2Void session** (`n2v_train/src/proto.rs:85`;
   `n2v/client.rs`): a library printing to stdout (MKL, oneDNN, `std::cout`) gives "The trainer said
   something unreadable". Fix: the trainer moves the protocol to a duplicate of fd 1 and points fd 1 at
   stderr; the client logs non-JSON lines. Possible.
9. **The add-on unpacker trusts names inside the zip** (`n2v/addon.rs:187-200`, `:284`): only '/' is
   refused; on Windows `libtorch/lib/..\..\x.dll` passes. Refuse `\`, `..`, `:`. Read.

## The rest, ranked by value

10. **Processed saves of long interleaved Velox series read the whole file once per batch**
    (`FrameFeed::frame`, `export.rs:495-504`, 512 MB at a time; `reader.rs:924-964` reads every byte for any
    range of an interleaved layout). 200 frames of 4096² u16: ~140 GB read instead of 6.7 GB (estimate).
11. **Background work isn't kept behind the window.** `background_priority` (`lib.rs:145-155`) does nothing on
    Mac and Linux; parallel work started from lowered threads runs on rayon's global pool at normal priority
    on every core: 4D thumbnails (`reader.rs:252-253` from `sched.rs:199,202`, each open runs the MIB header
    scan `fourd.rs:967` and the 4096-pattern `coarse_sums` `:222`, twice per file) and the loader's `shrink4`
    (`loader.rs:192`). Fix: a lowered reader pool; real priority on Mac/Linux. Read/Traced.
12. **Velox metadata read in 3-4 copies with 4 size guards** (`reader.rs:318-325` = `metadata.rs:373-380`;
    labels `reader.rs:328-354`, `metadata.rs:382-394`, `velox.rs:390-411`; JSON `reader.rs:307`,
    `metadata.rs:366`, `export.rs:369`, `velox.rs:380`; frame-0 JSON `reader.rs:281-289`, `metadata.rs:397`,
    `export.rs:357`, `velox.rs:348`). ~-70 lines; fixes 1.
13. **Opening an HDF5 image written twice** (`reader.rs:469-498`, `hspy.rs:142-181`); `buffer()` and `floats()`
    (`reader.rs:700-711`, `:726-735`) the same allocation with different margins. ~-35 lines.
14. **`raw_frames` and `frames_range` walk the same four layouts** (`reader.rs:837-894`, `:904-968`); a
    fallback returns one frame where n were asked (`:965`, unreachable today). ~-50 lines, medium risk.
15. **Byte decoding written 5 times, HDF5 type mapping 4 times** (`reader.rs:669-688`, `fourd.rs:755-767`,
    `spectrum/access.rs:15-65`, `n2v/client.rs`, `export.rs:269-281`; `reader.rs:469-475`, `hspy.rs:142-148`,
    `fourd.rs:1041-1046`, `velox.rs:366-378`). ~-45 lines.
16. **Platform helpers three times**: `online_only` (`listing.rs:27-42`, `metadata.rs:92-107`,
    `velox.rs:23-38`); positional read (`reader.rs:144-157`, `export.rs:317-336`, `velox.rs:40-57`);
    GlobalMemoryStatusEx three times in `lib.rs`. ~-75 lines.
17. **Velox numbers parsed 7 times under different rules**; EMD and DM pixel sizes not required finite and
    positive (`reader.rs:292`, `:593`), so NaN or 0 reaches the window while Info shows none.
18. **A processed save decompresses the file one extra time** (`export.rs:782-786` then `:560`); Original
    reads all frames before refusing a size change (`:817-820`). Traced.
19. **SSB and CoM repeat their frequency code**: disc shift 3 times (`ssb.rs:188-194`, `:253-256`,
    `:342-349`), signed frequency 7 times, two 2-D FFT helpers (`com.rs:182-197` transposing on one thread,
    `ssb.rs:521-535`). Drift would make Guess fit one geometry and SSB use another.
20. **Small duplicates in metadata.rs; Info parses each file twice** (`read` then `all_tags`).
21. **No test feeds damaged files to metadata, export, spectrum or 4D opening**; add an entry declared
    [1<<40, 1] with no data and a 4D file with 0 rows; share test helpers.
22. **Dead code and stale comments**: `fourd::is_4d` (`:781`) unused, `listing::subdirs` unused,
    `Cube::sums`/`set_scan`/`reduce::reduce` test-only, `reduce::thin_q` a wrapper, `wt` in `bright_disc`
    does nothing; stale crate and module comments; code_map omits `n2v/addon.rs`.
23. **export.rs**: `Request` repeats 14 of `Capture`'s fields; `bytemuck_bytes` is `cast_slice(..).to_vec()`.
24. **Tiled EMD images read a small piece at a time** (`reader.rs:815-821`, `:764`): 262,000 reads of 128
    bytes for a 4096² image in 64² tiles. Possible relevance.
25. **Sorting a listing allocates on every comparison** (`listing.rs:98`, `:99`, `:108`): use
    `sort_by_cached_key`. Traced.

## Overall

Careful about the obvious dangers; the weakness is repetition: Velox, HDF5, platform and decoding code
written 3 to 7 times, and the copies have drifted. That drift is where the bugs are: one copy lost its size
guard (1), another its list of extensions (2), and 4D never got the 2D reader's checks (3).
