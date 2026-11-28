# Review: file reading, browser background work and saving (read-only)

Commit `4b25e49`. I read the code only. Nothing was built, run or changed. I read the dependency
sources (tiff 0.11.3, hdf5-pure 0.48.0, openreadout-em 0.4.0) where a finding depends on them.

Scope: `crates/engine/src/` reader.rs, reader/hspy.rs, reader/tif.rs, metadata.rs, listing.rs,
thumb.rs, sched.rs, loader.rs, lib.rs, spectrum/, and `crates/save/`.

I left out anything already in `docs/archive/audit_2026-11-26.md`,
`docs/archive/audit_2026-11-23_engine.md`, `docs/archive/review_2026-11-23.md` (B7 and B8, the
thread and memory caps) or `TODO.md`. Two findings go beyond a listed item, and they say so (4 and 5).

How sure each finding is:
- **Traced:** I followed the code path through.
- **Read:** from reading the code.
- **Possible:** plausible, not shown.

Severity is bug, speed, memory or tidy.

---

## 1. The loader never cancels a read the user has moved past (speed, memory; Traced)

`loader.rs:146-159`, `:209-252`; `app/src/main.rs:319` (3 threads), `:521-539`.

The image shown is read whole, `all = true`: up to `MAX_SERIES_BYTES` (2 GB as f32) through
`frames_up_to`. Nothing checks for a stop during the read. When the user moves on, the read
finishes anyway, and the result is then thrown away (`:245`).

- **What happens:** flicking past three long series ties up all three loader threads with stale
  reads. Each one asks `floats()` for up to 2 GB, on top of the 4 GB the loader already keeps.
  The image now shown, and every image read ahead, waits until one of those reads ends.
- **Cost:** 2 GB as f32 is 1 GB of 16-bit data in the file. That takes about 10 s from a
  network share at 1 Gb/s or from a hard disk. On an 8 GB PC the three reads together also push
  the machine into paging.
- **Fix:** give each request a generation or stop flag. Check it between frames or chunks in
  `frames_range`, and check `want` before the read starts.

## 2. The viewer's own 16-bit TIFF exports, and other uncompressed stacks, are decoded whole at every open (memory, speed; Traced)

`tif.rs:612-678` (`direct` needs `values.is_none()`, `little_endian`, `samples == 1` and
back-to-back pages), `:593-601`, `save/src/tiff.rs:250-253`.

A 16-bit export with Auto or Range scaling, which is the default, writes ImageJ's `cf=0 c0 c1`
value calibration. The reader turns that into `values`, and `values` turns off direct reading.
Every page then goes through the tiff crate into a buffer of the whole series as **f32**, twice
the size of the file. This happens at every `reader::open`: the rough thumbnail, the final
thumbnail, read-ahead, the image shown and the channel views.

- **Example:** an export of a 400-frame 2048² video is a 3.4 GB file. Each open needs 6.7 GB
  and several seconds. On an 8 GB PC it is refused ("it needs 6.2 GB of memory…"), so the viewer
  can't show its own export. The same video exported as float32 opens at once.
- **Over 4 GB:** a 16-bit export over 4 GB uses ImageJ's single-directory layout and is held
  whole as f32 the same way.
- **The same happens to:** big-endian stacks (ImageJ and Fiji write big-endian unless
  "Intel byte order" is set: Possible), and stacks whose pages aren't back to back. libtiff
  writes each page's directory after its strips, so most C/C++ writers do this: Read.
- **Fix:**
  - Give `Image` a per-frame offset table instead of one offset.
  - Do the byte swap and the `c0 + c1·v` in `decode_into`.
  - Keep reading straight from the file. Only compressed or packed pages then need decoding into
    memory.

## 3. TIFF strips over 128 MiB fail to open, including the viewer's own 16-bit exports above 8192 × 8192 (bug; Traced)

`tif.rs:103-109`; `tiff-0.11.3/src/decoder/image.rs:894`.

`decoder()` raises `decoding_buffer_size` and `ifd_value_size`, but leaves
`intermediate_buffer_size` at its default of 128 MiB. `expand_chunk` refuses any strip whose
byte count is larger than that, compressed or not, with `LimitsExceeded`.

Writers that store one strip per image hit this. The viewer's own TIFF export does
(`save/tiff.rs:176-177`), and so does ImageJ. Any image that isn't read straight from the file
then fails to open (see finding 2):
- 16-bit exports from the viewer larger than 8192 × 8192 px, for example an 8k × 8k camera
  super-resolution image
- big-endian float32 images larger than about 5800 × 5800 px
- uncompressed single-strip RGB images over 128 MiB

**Fix:** also set `limits.intermediate_buffer_size = usize::MAX`. Memory is already checked
before decoding.

## 4. Compressed HDF5, including the viewer's own .hspy saves, is decompressed whole, on one thread, even for one frame (speed, memory; Traced, the single thread from hdf5-pure's docs)

`reader.rs:487-498`, `hspy.rs:159-181`; `hdf5-pure-0.48.0/src/reader/mod.rs:1069-1073`
("chunk decompression is sequential").

TODO lists "compressed files are decompressed whole each time they are opened". It is worse than
that line says:
- **The viewer's own saves are in this class.** Saving defaults to shuffle + gzip
  (`save/hdf5.rs:37-41`).
- **It runs on one thread.** hdf5-pure decompresses chunks one after another when streaming.
- **Frame 0 could be read alone.** The saver chunks series one frame per chunk
  (`choose_chunks`), so a thumbnail or read-ahead could decompress only frame 0's chunks with
  `read_raw_region`.
- **Large series can't be opened at all.** The whole decompressed series must fit in free
  memory, although the loader shows at most 2 GB of it. A compressed series larger than free
  memory gets no thumbnail and can't be shown. An uncompressed one of the same size shows its
  first 2 GB.

**Fix:** keep the hdf5 dataset in `Image` and read frames or regions on demand. Decompress the
chunks of a large read in parallel, with rayon over `ds.chunks()` and raw chunk reads.

## 5. For files read whole at open, the browser does the whole read twice, for up to 3000 nearby files (speed, memory; Traced)

`sched.rs:196-207`; `app/src/main.rs:865-878` (`rest` holds up to 1500 files on each side).

The rough stage calls `reader::open` and then `thumb::rough`, and the final stage calls
`reader::open` again. For the files `open` reads whole, the "rough" picture already costs the
whole read:
- compressed EMD and HSPY
- TIFF stacks that can't be read directly (finding 2)
- 4D files: `open_4d` reads 4096 patterns, about 0.5 GB for 256² 16-bit patterns, after a header
  scan that touches one page per frame of the file (`fourd.rs:967`)

Every on-screen file then does that work twice, and every file in `rest` once, in the background.
The audit's "each file is read two or three times" assumed cheap reads. Here each read is a whole
decompression. On a second pass the disk cache saves the reading, but the decompression happens
again.

Thumbnail threads also check memory independently (`buffer`, `memory_room(0)`). Two threads can
each pass the check for 60 % of free memory. Then:
- hdf5-pure's own allocation is not failable, so this can end the program (Possible).
- A refusal caused by that brief pressure is cached as final (audit L3), so the file stays
  "can't show".

**Fix:** when the opened `Image` is held in memory (`mem.is_some()`, or a 4D file), make the full
thumbnail at the rough stage and report it as Final. Better still, fix finding 4 so that only
frame 0 is read.

## 6. On Windows the memory checks measure RAM plus page file, not RAM (memory, weak PCs; Traced)

`lib.rs:105-113`.

On Windows `memory_room` returns `ullAvailPageFile`: the commit still available, which includes
the page file. Linux returns `MemAvailable`, which is RAM only. It is used by:
- `floats` (`reader.rs:728`)
- the compressed EMD and HSPY checks (`:490`, `hspy.rs:172`)
- non-direct TIFF and `raw_frames` (`tif.rs:635`, `reader.rs:841`)

**What happens:** on a 4-8 GB laptop with a page file, a multi-GB read or "Save original" is
allowed far beyond RAM, and Windows pages heavily instead of giving the clear "needs X GB"
refusal. The same file is refused on Linux.

**Fix:** use `memory_free` (`ullAvailPhys`), or the smaller of the two, for these checks.

## 7. Mac: every memory check starts a `sysctl` process (speed; Traced)

`lib.rs:89-93`, `:116`.

On a Mac, `memory_room` calls `system_ram`, which runs `/usr/sbin/sysctl -n hw.memsize` each
time. `floats()` calls it, and so does every `frame()` and `frames_range()`, so every image load,
read-ahead and channel view on a Mac starts a process. That is a few ms each, and 5 at a time
while flicking.

**Fix:** keep `system_ram` in a `OnceLock`, or call `sysctlbyname` directly.

## 8. A HyperSpy 4D file is refused as "4-D data", with the real reason dropped (bug, usability; Traced, cause Possible)

`reader.rs:237-240`; `fourd.rs:1052-1055`; `tests/hspy.rs:124`.

`open()` tries `fourd::open` and, on any error, falls back to `hspy::open`, which only says
"4-D data". `fourd` accepts only chunks of exactly one pattern. HyperSpy and pyxem chunk to about
1 MB, which is several patterns per chunk (Possible), so their 4D files are likely refused without
the reason. The test expects exactly "4-D data" for a 4D file HyperSpy wrote.

**Fix:** when the data is 4-D, return fourd's error.

## 9. Linked folders are missing from the browser, and linked files show the link's size and date (bug; Traced)

`listing.rs:56-66`, `:106`.

`DirEntry::metadata` and `file_type` don't follow links on any platform.
- **Folders:** a symbolic link or junction to a folder is not `is_dir()`, so it isn't listed and
  isn't walked. Linking data folders into a home folder is common on the Ubuntu PC.
- **Files:** a linked image is listed with the link's own size and modified time. Its key
  (`:68`) then doesn't change when the file it points to changes, so the old thumbnail is kept.

The opened folder itself is handled (`nav.rs:50-51`).

**Fix:** for entries that are links, call `fs::metadata(&p)`.

## 10. Listing on Mac and Linux network drives looks up every entry, and the watcher can't be interrupted (speed; Traced, cost Possible)

`listing.rs:54-65`, `:157-158`; `app/src/nav.rs:110-121`.

- **Every entry is looked up:** `e.metadata()` runs before `is_image_file`. On Mac and Linux that
  is one `stat` per entry, non-images included. On an NFS or SMB mount that is a network round
  trip each: a folder of 10,000 exported PNGs or logs costs several seconds per listing.
  - The watcher's poll repeats it, at most once every 60 s.
  - `keep_going` is checked only per folder, so one big folder can't be left part way.
- **The watcher blocks other folders:** `Watch::poll` calls `list` with no way to stop. It runs on
  the lister thread, so a slow poll holds up the user's next folder until it finishes.
- **Fix:**
  - Check the extension and `e.file_type()` first, and look up only image files.
  - Pass a stop flag into `poll`.

## 11. A TIFF stack is walked page by page about six times per file, each page's strip list read twice (speed; Read, cost Possible)

`tif.rs:383-459`; tiff's `next_image` reads `StripOffsets` and `StripByteCounts` for every page,
then `run()` (`:149-166`) reads them again.

`scan()` runs at:
- the rough thumbnail
- the final thumbnail, plus `with_facts`
- the loader
- Info's metadata and its tag list

Take a 1000-page libtiff stack with 8 KB strips (1024 per 2k page): each scan is about 16 MB of
scattered small reads through an 8 KB `BufReader`. That is a fraction of a second locally and
seconds over SMB, six times per file.

**Fix:**
- Read the strip list once per page, from the decoder's image.
- Keep a scanned `Tiff` per file key for the session.
- For a thumbnail, stop after page 0 and count pages lazily.

## 12. ImageJ hyperstacks with channels or slices play as one series, channels interleaved (bug; Read)

`tif.rs:418-437`.

The frame count is the page count, or ImageJ's `images=`. `channels=` and `slices=` are never
read. A Fiji stack saved with `channels=2 frames=50` shows as 100 frames alternating HAADF and
BF. Filters, the FFT and saving all treat it as one series.

**Fix:** split the pages by ImageJ's `channels` (czt order) into channels, or refuse such stacks.

## 13. Pixel decoding is single-threaded and goes over each image three times (speed; Read)

`reader.rs:726-735`, `:828-833`, `:945-963`.

- **`floats()`** zero-fills eagerly (`resize`): about 0.2 s of memset for a 2 GB series.
- **`frame()`** decodes into a temporary 8 MB buffer, then copies it into the image.
- **`frames_range` on chunked Velox series** (the usual layout) decodes each chunk on one thread,
  then copies element by element in a triple loop: about 30 ms per 4k frame, roughly 1 s of CPU
  for a 2 GB series.

**Fix:**
- Allocate zeroed memory that can fail (`alloc_zeroed`), or write into spare capacity.
- Decode straight into the output.
- Spread the chunks over rayon. Positional reads are safe from several threads.

Gain: about 10-20 ms per 4k image, and about 4-6× on series when the file is in the disk cache.

## 14. The contrast sample takes only some columns of power-of-two images (bug, low; Possible)

`loader.rs:166-167` (step = len >> 18), `save/render.rs:205` (len >> 20).

A 4096² image gives step 64, which divides the width, so only 64 of the 4096 columns are sampled,
column 0 always among them. PNG export samples 256 columns.

**What happens:** if the first column is unusual (a dead or flyback column), it is about 1.6 % of
the sample instead of 0.02 %. A 0.1 % black point then lands on it, and the image shows washed
out, on screen and in saved PNGs.

**Fix:** use an odd step (`step | 1`), or a step coprime to the width.

## Smaller

- **Online-only state is not refreshed by the watcher** (`listing.rs:163-197`, Read).
  - The watcher compares only size and time.
  - A file Dropbox later makes online-only keeps `online = false`, and opening it downloads it.
  - A file downloaded since stays marked online-only until the folder is listed again.
- **A DM stack cut short shows fewer frames with no note** (`reader.rs:574-583`, Read).
  - `frames = declared.min(held)` drops the missing frames silently.
  - `Image` has `missing_tiles` for EMD but nothing for this.
- **Spectrum images: reads on several threads queue up on Windows** (`spectrum/access.rs:98-112`,
  `:149-163`, `:392-415`; `velox.rs:138`; Possible).
  - Rayon sections read through one shared `File`.
  - Windows serializes I/O on a handle opened without overlapped I/O.
  - The effect is small, as each read is MB-sized.
- **The energy table's first plane is always zero** (`spectrum/access.rs:372`, `:382`; tidy).
  - Stop 0 holds a plane of zeros that is never written: 4 MB at 1024² with u32.
  - That memory could be one more stored channel.

## Checked and found sound

- **Size checks:** overflow-safe size checks everywhere sizes come from a file (`image_bytes`,
  chunk bounds, DM plane counts, TIFF strip ranges, EELS row sizes). I found no index panic on
  damaged data in the reader, TIFF unpacking, LZW or PackBits.
- **Positional reads:** `read_at` and `seek_read`/`read_at` loop until done, and are safe from
  several threads.
- **The thumbnail scheduler:**
  - No lost wake-up: an off-screen job held back always waits on an on-screen job that notifies
    when it ends.
  - Stale queue entries are skipped.
  - Crash guards are in place.
- **Saving:**
  - temporary file then rename, no-replace on Windows (`MoveFileExW` without
    `REPLACE_EXISTING`), and the hard-link fallback for FAT and SMB on Mac and Linux
  - the 16-bit TIFF offsets and the 4 GB switch to ImageJ's layout
  - HDF5 chunking and padding
  - no shared-pool deadlock: the save pool waits on a separate frame-making thread
- **Spectrum images:**
  - The energy table's memory sums: `choose_stops` never exceeds the limit.
  - Window edges and `exact_window` ranges are right.
- **Velox calibration:** EMD and TIFF calibration and the scan timing read the same fields.
  `in_nm` is applied before saving, so the TIFF rationals never see metres.
