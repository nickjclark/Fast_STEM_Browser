# 4D-STEM

A diffraction pattern at every scan position. Nick, 25 Nov: read MIB and HDF5; speed first,
since this is where Rust should give the biggest advantage. Wanted:
- virtual detectors: rings, and any shape
- dimensionality reduction (Nick has run NMF on one of these in about 2 s on a GPU in Python,
  once in memory)
- cross-masking for the Merlin
- maybe a quick single side-band (SSB) ptychography, if fast; full ptychography is left to
  real ptychography codes
- later: reading ptychography results, multislice layers included

## Test data
- MoS2, three scans, on this PC: `../2025 tMoS2 Bulk Recon/Bulk_MoS2_Reconstruction_datashare/`
  (094941, 101525, 103433).
  - `_data.hdf5`, about 3 GB each: pyxem/HyperSpy, 254 x 255 scan, 515 x 515 patterns,
    uint8, each frame its own deflate-compressed chunk.
  - `data/mask`: the Merlin cross (rows and columns 255 to 259, already zero in the data)
    and about 30 single hot pixels.
  - The microscope's `.hdf`: 80 kV, 31.7 mrad, camera length 8 cm, 10 nm field of view,
    600 µs dwell.
- MoS2 raw MIB, two scans of 16 GB in `../2025 tMoS2 Bulk Recon/ptycho_dat/old/origdata/`.
  - 094941 is set to download (it was online-only).
  - 65536 frames (256 x 256), Merlin Quad 2 x 2, 6-bit counter, `U08` frames of
    512 x 512 behind a 768-byte header.
  - pyxem's file drops the first 276 frames (`frames_number_skipped`), leaving 254 x 255.
- WS2 4D (`../../WS2 4D for Nick/`, online-only): 2.5 GB `_4D.hdf5` scans, untilted and tilted
  15°, with a detector mask and drift files. Not read yet.

## Reference code
Downloaded to `C:\STEM Viewer\reference` (not used by the viewer):
- LiberTEM: fast 4D-STEM in Python with numba; its MIB reader (`io/dataset/mib.py`) handles
  raw quad frames and the cross.
- ptychography (Ptychography 4.0): SSB (`reconstruction/ssb`).
- py4DSTEM.

## The engine (`crates/engine/src/fourd.rs`)
- `fourd::open` reads HyperSpy/pyxem 4D files (two scan axes, two pattern axes, one frame per
  chunk, deflate and shuffle) and Merlin `.mib` with assembled frames (`U08`, `U16`, `U32`).
  The file is read through file handles, on Windows one for each core (reads through one handle
  wait for each other). On a local disk on Windows it is also mapped into memory once it is to be
  read on every pass (the full-size results, when the full-size copy didn't fit): quicker from
  the second pass on. Anywhere else (a share, a removable drive, Mac and Linux) it is never
  mapped, so a share that drops or a drive pulled out gives an error instead of ending the
  program.
- A MIB file's scan rows are found from every frame's time, in its header (0.2 s for 65,000
  frames); what was found is kept for the last 8 files, by path, length and time of change, as
  the viewer opens a file for its thumbnail, its first picture and its hold.
- `Cube::pass`: one pass over every frame, giving detector images and the mean pattern,
  without holding anything.
- `Cube::hold`: every frame into memory, binned 1, 2, 4, 8 or 16 to fit (`bin_for`).
  - Held pixel by pixel: all of one pattern pixel's values over the scan sit together.
  - A detector image is a sum of whole runs of memory.
  - Moving a detector only adds and subtracts the pixels it gains and loses
    (`fourd::change`, `Held::add_pixels`).
  - The same layout is the data matrix for PCA, NMF and SSB.
- Checked against h5py: the same pattern, sum for sum, at (100, 120) of 094941.
- Trial program: `crates/engine/examples/fourd_check.rs`.

Times on a Ryzen 9 7950X (32 threads, 127 GB) for 094941, 64770 frames, 17 GB unpacked:

| Step | Time |
|---|---|
| Open | 0.02 s |
| One pass from the file (BF and ADF, and the mean pattern) | 4.6 s |
| Hold at full size, 17 GB | 3.5 s (MIB 3.9 s) |
| Hold binned 2 x 2, 8.6 GB | 2.4 s (MIB 2.1 s) |
| BF and a wide ADF ring from scratch, held | 0.25 s (2 x 2: 0.14 s) |
| A small move of the ADF ring | 7.7 ms (2 x 2: 3.4 ms) |
| One pattern, held | 1.3 ms (2 x 2: 0.7 ms) |

How it got there:
- First try: a pass took 13 s and holding 19 s. One core read a frame in 0.4 ms, but 32 cores
  got only 5 times one core.
- A faster deflate (zlib-rs) changed nothing: decompression wasn't the limit.
- Reusing each core's buffers instead of allocating a megabyte a frame: pass 13 → 4.5 s.
- Holding pixel by pixel, with frames read in blocks of 64 and written out a tile at a time:
  19 → 5.8 s.
- Measured on the 16 GB MIB (`examples/read_speed_check.rs`): touching every page of the mapped
  file 1.9 s (9 GB/s: Windows pages it in one at a time), reading it once mapped 0.4 s, a handle
  per core with 16 MB reads 2.7 s, writing 16 GB of fresh memory 0.6 s. So about 2.5 s is the
  floor.
- Holding in groups of frames, two stages: unpack (8-bit stays 8-bit, binning in integers) then
  turn round in tiles of 256 pixels x 256 frames, the stages overlapping: MIB 6.6 → 3.9 s, HDF5
  5.8 → 3.5 s, binned 2 x 2 about 2.2 s. Tiles of 128, 512 and 1024 were a little slower
  (4.3, 4.4, 4.6 s for the MIB).

Set aside, with the reason:
- One file handle per core instead of mapping the file, on a local disk on Windows: slower (6.3 s
  against 4.5 s a pass). Handles are used everywhere else (shares, removable drives, Mac and
  Linux), where a mapped file that goes away or is cut short would end the program. Holding the
  17 GB scans: 2.5 s mapped, 2.5 to 2.7 s through handles. Taken up on 30 Nov for opening and
  holding: in the viewer each is the first read of the file, and a first read through a map
  pays for the map (0.7-1.1 s) and for each page's first touch (1.7-1.8 s on 32 cores). The
  17 GB MIB binned 4 x 4 with every frame packed: held in 2.3 s through handles, 3.8 s mapped
  (1.5 s mapped a second time); in the window 3.0 s against 6.0-6.2 from opening. The map is
  still made for full-size results that read the file on every pass (1.3 s a pass against 4.4).
- Holding frame by frame: a detector is then a scattered read of every frame. Pixel by pixel
  makes detector moves a few milliseconds.

## Full size beside a binned copy (`fourd/packed.rs`, `fourd/full.rs`)
Nick, 29 Nov: full-size results must be possible on computers that can't hold the scan, with no
scratch file; the view can look binned and fill in at full size if you wait; for every 4D tool.

- When a scan is held binned, the same read packs every frame at full size
  (`Cube::hold_keeping`) and adds up the full-size mean pattern. Packing: each frame's bytes as
  bit planes (wider pixels' bytes grouped first, as HDF5's shuffle does), then zstd level 1.
- `Held::full` is held data like any other (`HeldData::Full`), read a frame at a time:
  - a pattern is one frame unpacked;
  - detector images, rectangle sums, the centre of mass, the mean are one pass each, every core
    taking small stretches of frames as it comes free;
  - SSB's first step reads its disc pixels' runs in one pass, in batches of 512 MB;
  - PCA and NMF (`reduce.rs`, `mod frames`): each product is one pass, 32 frames' kept pixels at
    a time as one matrix product; PCA's total variance comes from its first pass, NMF's totals and
    sum of squares from its compressing pass;
  - centring and binning aren't written out: each frame is moved and binned as it is read
    (8-bit frames as bytes), and only the mean pattern is made again.
- Frames that don't fit in the room left are read from the file again (`Store::File`).
- The binning (`bin_with_full`): the least that leaves room for the packed frames beside the
  binned copy, estimated from 64 frames packed when the file opens; if none does, the least that
  fits, as before.
- The window shows the binned result while anything moves, and makes it again from the full-size
  patterns `SETTLE` (0.25 s) after it stops (`full_result`); PCA, NMF and SSB run binned, then
  again at full size.

How small and how fast, the 64 x 64 cut of the MoS2 scan (0.9 counts a pixel on average, 80 %
zeros, 1.4 bits a pixel of information), one core:

| | Size of the 17 GB scan | Packs | Unpacks |
|---|---|---|---|
| bit planes + zstd 1 (used) | 2.33 GB | 1.15 GB/s | 2.1 to 2.3 GB/s |
| zstd 1 alone | 2.96 GB | 0.66 GB/s | 1.6 GB/s |
| bit planes + lz4 (numcodecs) | 3.2 GB | 1.5 GB/s | 1.7 GB/s |
| lz4 alone (numcodecs) | 5.5 GB | 1.1 GB/s | 2.5 GB/s |
| a 2-byte place and 1-byte count for each non-zero | 10.5 GB | | |

Unpacking every frame of the 254 x 255 scan on the M4 Pro's 14 cores: 0.69 s. Of one core's
unpacking, zstd alone runs at 3.3 GB/s: putting the bit planes back is about a third.

Times on the M4 Pro (24 GB) for a 254 x 255 scan of 515 x 515 patterns (the 64 x 64 cut tiled,
`examples/fourd_full_check.rs`, from the file cache):

| | Time |
|---|---|
| Hold binned 4 x 4 / and pack every frame as well | 1.5 s / 3.0 s |
| One full-size pattern | 0.17 ms |
| Bright field and a ring of 205,000 pixels together | 1.07 s |
| Each pattern's total | 0.70 s |
| Centre of mass | 0.79 s |
| Centred (descan and the new mean pattern) | 1.8 s |
| SSB's first step | 0.9 s |
| PCA / NMF, 8 components, 515 x 515 | 11.9 s / 15.5 s |
| The same binned 2 x 2 as frames are read | 6.5 s / 8.1 s |

In the window (`--bench-4d`), the same scan, the binning chosen from the free memory (4 x 4,
with the 2.3 GB of packed frames beside it), from asking to the result on screen:

| | Binned 4 x 4 | Full size |
|---|---|---|
| Bright-field disc | 25 ms | 1.24 s |
| A rectangle's sum of patterns | 16 ms | 0.39 s |
| Centre of mass | 25 ms | 1.32 s |
| PCA / NMF, 8 components | 0.6 s / 1.0 s | 10.6 s / 13.5 s |
| SSB | 0.2 s | 1.04 s |
| Centred and binned 2 x 2, then the bright field | 1.6 s | 4.0 s |

The real 094941 MIB (64,770 frames of 512 x 512, 17 GB) in the window, the binning chosen from
the free memory: held binned 4 x 4 in 5.7 s with every frame packed beside it in 2.33 GB.

| | Binned 4 x 4 | Full size |
|---|---|---|
| Bright-field disc | 17 ms | 1.20 s |
| A rectangle's sum of patterns | 15 ms | 0.38 s |
| Centre of mass | 17 ms | 1.29 s |
| PCA / NMF, 8 components | 0.4 s / 0.9 s | 10.8 s / 14.0 s |
| SSB | 0.23 s | 1.06 s |
| Centred and binned 2 x 2, then the bright field | 1.3 s | 3.7 s |

How it got there:
- PCA's passes first took 3 times as long as unpacking. Sharing a pass out equally over the
  cores left the M4 Pro's 4 slower cores holding the rest up; small stretches taken as cores come
  free fixed that. Writing each frame straight into its matrix row, adding the cores' sums on
  every core, and folding PCA's variance and NMF's sums into passes already made: PCA 17.5 →
  11.9 s.
- 8-bit frames binned through floats made the 2 x 2 binned PCA slower than the full-size one
  (15.8 s); binned as bytes, 6.5 s.
- A detector's sum over a frame as one chain of adds was most of a pass; in 8 lanes, from the
  frame's bytes: bright field and ring 1.67 → 1.07 s.
- 32 frames a product block: 8 was slower, 128 no faster; Accelerate and faer about the same.
- 8-bit frames kept as bytes in the product blocks, made into numbers 4096 pixels at a time so
  those stay in the core's cache (floats for whole frames went out to memory and back, 69 GB a
  pass); PCA's variance in 8 lanes: PCA 11.9 → 9.2 s (`fourd_full_check`).
- The bit planes put back with NEON (SSE2 on x86): one core unpacks 2.1 → 2.9 GB/s, the whole
  scan 0.69 → 0.53 s.
- A review (29 Nov) found: some full-size passes couldn't be stopped (the centre of mass, the
  whole pattern's sum, PCA's and NMF's passes), so moving a detector again waited for them;
  patterns read from the file on the window's thread when the frames hadn't been packed;
  full-size PCA's sums growing with the detector (now within a quarter of the free memory); the
  centred binned copy waiting for the full-size one; SSB's full-size first step thrown away when
  a setting changed; hot pixels with data rebuilt from full-size components starting PCA, NMF and
  SSB again. All fixed. Running full-size jobs are now stopped as soon as a binned one starts.
- Full-size sums are added in an order that changes from run to run (which core takes which
  frames), so results differ in the last digits between runs; NMF on a small random test scan
  magnifies that, and its test compares the fit, not the shares.

Set aside, with the reason:
- A scratch file: Nick, 29 Nov: no scratch file.
- Reading the file again for every full-size result, with no packed copy: 4 to 5 s a pass from
  this Mac's disk, 30 s or more from a SATA disk, minutes from a share. Kept only for frames that
  don't pack small enough.
- zstd alone, lz4, bit planes with lz4: larger, and no quicker to unpack (table above).
- Holding the full-size patterns as 16-bit floats: shelved earlier (TODO), and twice the
  packed size of counting data.

Next:
- PCA's passes at full size are about 1.3 s each against 0.55 s to unpack: the product itself.
  (30 Nov: done on the graphics card, below.)
- On x86 each core's full-size sum (pixels x (k + 10)) is larger than its cache and is read and
  written every 32 frames; to time on the 9950X.

### Full-size PCA and NMF on the graphics card (30 Nov)
Packing the full-size frames (29 Nov) put full-size PCA and NMF on the processor only: the card
had nothing to hold. On the 9950X with an RTX 5090 that took PCA from 1.2 s (the scan held whole,
on the card, 28 Nov) to 10.3-10.8 s, and NMF from 2.5 s to 13.9-14.0 s. Now:
- The first full-size PCA or NMF puts the frames on the card as plain numbers (8-bit counts as
  bytes, binned 8-bit or 16-bit counts as 16-bit, anything else as floats), read once from the
  packed copy: each core unpacks a block of 128 frames, turns it into columns 64 at a time, and
  writes it into one of two 1 GB sending buffers the card copies from while the next wave is
  written (`gpu_core::Matrix::from_rows`). The card keeps a column's values in blocks of 32 words
  (`BLOCK_WORDS`, 128 bytes), a block of every column of a piece before the next.
- Kept for later runs on the same patterns, pixels left out and binning (`Prepared::made_from`;
  the window's `prep_full`); let go when the file, the 4D filters or the left-out pixels change.
- Each position's total and the sum of squares are added up while sending: PCA's total variance
  is then the sum of squares less n times each pixel's mean squared, NMF's start and misfit as
  before.
- Any card size: the card takes as many pixels as it has room for (the usual rule: filled until
  it refuses, then a quarter given back), main memory keeps as many more as it allows to send
  across, and the processor does the rest from the packed frames alongside. No card, or a card
  that shares main memory (a Mac's, built-in graphics: the copy would take the memory the packed
  frames save, and the processor is as fast there): the processor, as before.
- Test switches: `STEM_CARD_GB` and `STEM_CARD_HOST_GB` set what the card and main memory may
  hold, to try a smaller card; `STEM_NO_GPU` turns the card off.

The 17 GB MIB in the window (`--bench-4d`, binned 4 x 4 with the packed frames beside it), from
asking to the result on screen, 8 components; the first PCA includes putting the frames on the
card:

| | Processor only | 8 GB on the card, the rest in main memory | 8 GB on the card, the processor the rest | All on the card |
|---|---|---|---|---|
| PCA | 10.8 s | 4.7 s | 8.7 s | 3.5 s |
| NMF | 14.0 s | 2.7 s | 10.0 s | 2.6 s |

On its own (`fourd_full_check`): putting the frames on the card 2.3-2.4 s (of which about 0.7 s
the card starting, which the window does while reading the file), PCA 0.96 s, NMF 1.9 s; binned
2 x 2, 1.1 s, 0.26 s and 0.69 s. Sending took 4.3 s through the card queue's own writes (a copy of
every block handed over one at a time, most of the time) and with waves of fewer blocks than
threads.

Left open:
- SSB at full size after PCA has been on the card: 1.3 s against 1.0 s (the same run without the
  card's copy). Free main memory hardly changes (78.4 GB to 76.9 GB), so not its batch size.
- Turning blocks into columns could be done by the card (0.5 s of the 2.3 s).
- Putting the frames on the card in the background after reading, so the first PCA doesn't wait:
  it would hold the card's memory and every core for 2 s whether or not PCA is used.
- Unpacking on the card (scoped, not started): the packed frames' zstd can't sensibly be decoded
  by the card's programs here (its decoding runs in order through each frame; NVIDIA's own
  library does it, but only on NVIDIA cards, outside wgpu). The way to do it would be a second,
  card-friendly packing: each run of 32 pixels stored at the bit width its largest count needs,
  unpacked inside the product programs. A card would then hold several times more of a scan
  (whole 17 GB scans on 12 or 16 GB cards) and less would be sent each pass. First step: measure
  how small that packing makes the real scans.

## The window (`app/src/fourd_ui.rs`)
26 Nov, Nick: the bottom bar was a mess, Fit, 1:1 and Measure were unclear (which pane?), NMF
locked the window up, the right column isn't needed. Redesigned:
- Two panes, pattern and scan image, each with its own Fit and 1:1 (and Log on the pattern);
  the tools bar's Fit and 1:1 hidden for 4D. The right column collapses when a 4D file opens and
  comes back after.
- The 4D menus on the tools bar where the image filters' are: Detectors (with centre of mass),
  Decompose, Phase, 4D filters. No bottom bar.
- Components in a strip under the panes, scrolling left and right.
- Measuring on both panes, as on the FFT: measurement sets are kept per image, FFT and pattern;
  the pane last pressed is measured; on the pattern, mrad from the bright disc and the
  convergence angle.
- Background work on worker threads of its own (`fourd::in_background`), two fewer than the
  cores: the window's own parallel work no longer waits behind a 35 s NMF. Progress and Stop at
  the bottom left of the panes (`fourd::Progress`, `fourd::report`).

27 Nov, Nick: still jank and slowdown, components slow to come the first time; the patterns
need view controls like the FFT's. Timed with `examples/fourd_ui_costs.rs` (no window) on
094941 held at full size (17.2 GB), what the window's own thread did:

| Work | Before | Now (off the window's thread) |
|---|---|---|
| ADF ring image (205514 px) | 0.45 s, 0.6 s while the matrix was made | 0.11 s |
| BF disc image (19964 px) | 40 to 80 ms | 33 to 50 ms |
| Small move of the ring | a few ms | 10 to 14 ms |
| Centre of mass, DPC | 0.1 to 0.2 s | 0.1 to 0.15 s |
| Matrix for PCA and NMF | 7.2 s | 4.0 s |

- Detector images and the centre of mass now run off the window's thread
  (`fourd::for_the_view`, half the cores, apart from the heavy 4D work and from the window's
  own). The image shown stays until the new one comes; changes meanwhile wait for it, then the
  latest goes.
- `Held::image_of` makes a detector's image the cheapest of three ways: from zeros, from the
  image shown (only the pixels that differ), or from each position's total over the pattern
  (`Held::totals`: added up while holding, for the binned copy and the full-size one; for other
  data a pass, in the background) less what the detector leaves out. The full-size image of
  most of the pattern (the whole less hot pixels or the cross) is made the same way. A wide ring reads a quarter of the pattern that way.
- The chosen detector's pixels are worked out only when it, the held data or the mask changes
  (before: every frame, with the mask rebuilt each time).
- Large data (held copies, the card's copy) is freed on a thread of its own.
- The matrix went to the card in 7.2 s: 3.4 s in wgpu's single-threaded copy into its staging
  memory, 1.7 s reading pieces back off the full card, 1.1 s gathering the pieces. Now the
  card's pieces are made empty first (finding how many fit costs nothing, and the quarter left
  free is taken off before anything is written), then every core writes the columns straight
  into the memory the card copies from (`Queue::write_buffer_with`, mapped transfer buffers),
  one piece crossing while the next is written. Products unchanged (0.27 and 0.48 s).
- The patterns' look (`display::PatternLook`, colour slot `Pattern`): Normal or Log, black and
  white as fractions of each pattern's 0 to 99.9th percentile, gamma, colour map; in the
  pattern's right-click menu and the Display section. Coloured on the processor into the
  pattern's texture through a 1024-step table, with a 128-bar histogram.

The first version, kept below for its notes:

Built 25 Nov, checked with tests only (no window was opened); how it looks is Nick's to judge.
`docs/viewer.md` (4D-STEM) says how to use it.
- A 4D file is listed with the others and opens as an image: the summed counts of each pattern
  (`Cube::sums`), then the chosen detector's image. Filters, measuring and the FFT work on it.
- The pattern sits on the left of the main area, beside the image: under the pointer on the
  image, or the mean.
- Reading starts in the background when the file is shown, binned to fit half the free memory.
- Detectors: disc, ring, rectangle, polygon. A first BF disc and ADF ring come from the mean
  pattern. Drags update the image by the change.
- Each new detector image has a new version (`Loaded::version`), so the filters, the FFT and the
  GPU take it as a new image while keeping the file's filters and measurements.
- The file's mask (pyxem) is left out of every detector.

- Fixed 25 Nov: the image was black once the detectors appeared. The display range was kept per
  file and channel, so every detector image was coloured with the summed image's range (about
  24 times too high). It is now kept per version too.
- Opening reads the file once: the first image is the summed counts of about 4000 patterns spread
  over the scan (`Cube::coarse_sums`, a fraction of a second, also the thumbnail); holding
  records each pattern's total as it goes (`Cube::hold_with`) and the image sharpens to the exact
  one a few times a second.

- Cross-masking: **Cross** in the 4D filters menu leaves out the rows and columns within a chosen
  number of pixels of the pattern's middle, as well as the file's mask. On by itself for a Merlin
  Quad MIB (layout `2x2` in its frame header) without a mask.

- 26 Nov, Nick: loading was slow; the MIB image was shifted and wrapped; the image filters
  should be hidden for 4D unless asked for, and 4D needs filters of its own.
  - MIB rows: the frame times are 600 µs apart within a row and about 40 ms apart across the
    flyback; the frame before each gap has about 15 times the counts. Rows start after the long
    gaps (`mib_rows`) and the flyback frame is left out: 094941 reads as 254 x 255 from frame
    277, pyxem's shape, and the pattern at (100, 120) has pyxem's total (235330).
  - Hidden filters: Image filters on the virtual image, in the 4D filters menu.
  - Loading: see the holding times above.

## Centre of mass (`crates/engine/src/fourd/com.rs`)
- Three detector images over the chosen detector's area: counts weighted by x, by y, and not
  weighted; their ratios are the centre of mass, less its mean over the scan. Same speed as any
  detector.
- The turn from the pattern's axes to the scan's, and mirroring: the one with the least curl,
  worked out in one pass for each mirroring (after a turn t the curl's sum of squares is
  P + u cos 2t + v sin 2t, least at 2t = atan2(v, u) + 180 degrees). A turn and the same plus 180
  have the same curl. Set aside: trying whole degrees then tenths (381 turns, 70 ms on 094941); it
  stays in the tests as the reference, which the formula matches within 0.06 degrees.
- iCoM: integrated in Fourier space, the field mirrored both ways first so its edges join.
- On 094941, a 5024-pixel disc: 33 ms for the centre of mass, under 1 ms for the turn (48.6°,
  mirrored), 6 ms to integrate.
- In the window: Centre of mass x, y, Size, Integrated in the Detectors menu; turn, Mirror and
  Auto.
- DPC (`com::dpc`, 27 Nov): a four-quadrant segmented detector made from the patterns, since
  Nick's patterns aren't centred. The detector's area split about a centre (a ring
  detector's own, else the bright disc's in the mean pattern), weighted +1/-1 by side:
  (right - left) / all and (bottom - top) / all, less the scan's mean. Same three sums as the
  centre of mass, so the same speed, turn and integration (iDPC). Tested on patterns whose
  counts lean one way.

## 4D filters (`crates/engine/src/fourd/prep.rs`)
Nick's answer awaited on which 4D filters he wants (Bin, Crop, Centre, Hot pixels, Background,
PCA denoising, Calibration were offered; open, in `TODO.md`). Built meanwhile, as the least open to question:
- Hot pixels: brighter than five times the median of their eight neighbours in the mean
  pattern (and than the median plus five times the pattern's interquartile spread); left out
  with the mask.
- Centre patterns: a plane fitted to the centre of mass over the bright disc across the scan;
  each pattern moved back by it in whole pixels (`Held::shifted`). On 094941 the descan is
  under a third of a pixel (-0.23 to +0.23 px in x), so it changes nothing there.
- Bin 2 x 2 (`Held::binned`).
- In the window: the 4D filters menu on the tools bar. Centring and binning make a new held
  copy from the one as read, in the background (1.6 s and 1.1 s on 094941), keeping both.
- Not yet: sub-pixel centring; crop; background; PCA denoising.

## SSB (`crates/engine/src/fourd/ssb.rs`)
- For each scan frequency Q: the mean of the 2-D scan FFT over the disc's overlap with the disc
  shifted by Q, less the same for -Q (each excluding the other, as ptychography40's
  `generate_mask`), halved; the inverse FFT is the object, its angle the phase. Q is turned into
  the pattern's axes by the centre of mass's turn.
- With the data held pixel by pixel: one scan FFT per disc pixel, then a range of frequencies
  per core. The disc is binned to at most 6000 pixels (`MOST_DISC`).
- Checked on simulated data: a weak phase object scanned with a disc probe (correlation over 0.8
  with the true phase), and the same with the detector turned 90°, the turn found by the
  centre of mass.
- 094941 (80 kV, 31.74 mrad, step 39.06 pm from `20240126_094941.hdf`): disc radius 79.7 px
  (0.398 mrad a pixel), turn 84.5° unmirrored; the phase shows the MoS2 lattice across the scan.
  Full disc (20 000 pixels) 3.3 s; binned 2 x 2, 0.44 s and correlation 0.98 with the full one;
  0.39 s with the disc's own binning on full-size held data.
- `fourd::bright_disc`: the mean pattern's disc, pixels above halfway between the median and the
  99.5th percentile (half the brightest pixel failed: a hot pixel set it, giving a radius of
  1.5 px).
- `fourd::microscope`: ePSIC's metadata file beside the data (beam energy, semi-angle, step,
  defocus).
- Defocus: each trotter pixel turned by the aberration phase difference between the two disc
  points it joins, chi = pi x wavelength x defocus x |k|^2. The sign was fixed on simulated
  data: a probe defocused to 12 rad at the aperture edge gives correlation over 0.95 with the
  correction and clearly less without it or with the opposite sign. On 094941 the images at 0,
  +9.75 and -9.75 nm differ visibly; which matches the microscope's sign is Nick's to judge.
- Step one (disc FFTs) is kept (`ssb::Prepared`); step two alone takes 0.05 to 0.11 s, so the
  phase follows changes to the settings.
- Two-fold astigmatism (A1), three-fold astigmatism (A2) and spherical aberration (C3) as
  well, worked out as polynomials in the angle's components (no trigonometry). Each checked on
  simulated data: a probe with that aberration alone (8 rad at the aperture edge) gives
  correlation over 0.95 corrected and clearly less without. Step two with all of them: 0.24 s
  on 094941.
- Guessing the probe (`ssb::guess`): across one trotter the data's phase is chi(K) - chi(K - S);
  for defocus and two-fold astigmatism chi is a quadratic form, so that is a plane with slope
  2 M S. Each trotter's slope is measured from neighbouring pixels' phase differences (safe
  against wrapping), M follows by weighted least squares over every trotter, and a simplex
  search on the SSB signal's strength refines it. Simulated: defocus 3 and -2 depths of field
  with astigmatism found to under half a depth of field, phase correlation over 0.9. On 094941:
  defocus 6.2 nm (the microscope's file says 9.75 nm), A1 6.7 nm at 84°, in 6.6 s.
- Set aside: searching for the strongest SSB signal directly (sweeps, grids, then from low
  frequencies outwards). The signal does peak at the true aberrations, but the peak is narrow
  (22.5° off in the astigmatism's angle loses 93 %) and the searches settled on other maxima
  on simulated data.
- Guessing all four (27 Nov): the phase difference between neighbouring pixels of a trotter is
  linear in the six aberration terms (C1, A1 x and y, A2 x and y, C3, each in radians at the
  aperture's edge), exactly, as differences of the terms at the four points; every
  neighbouring pair of every trotter is one equation, weighted by its strength, solved by least
  squares. Four rounds, shifts allowed growing from 0.35 to 1.5 radii, each fitting what the
  last left, so the phase never wraps; at most 3000 frequencies a round. A2 and C3 are kept
  from the fit only if the SSB signal is stronger with them than with the given ones (a second
  fit of C1 and A1 alone); then the simplex on C1 and A1. Simulated: A2 of 5 rad at the edge
  with 1 depth of field of defocus found to within 15 % in size and 5° in angle, C3 likewise,
  correlation over 0.95. On 094941: defocus 11.2 nm (the file says 9.75), A1 9.2 nm at -81°,
  A2 139 nm at 12°, Cs -8.1 µm, in 5.1 s. Whether A2 and Cs match the microscope's corrector
  is for Nick to check.
- Not yet: coma (B2) and higher orders.

## PCA and NMF (`crates/engine/src/fourd/reduce.rs`)
- The matrix: scan positions x pattern pixels, binned to at most 128 x 128 pixels, masked pixels
  left out. Binned 8-bit counts are kept as 16-bit integers (halving every pass over memory).
  Made once per file (`prepare`) and kept for further runs: 0.5 s, 2.1 GB for 094941.
- PCA: randomised SVD of the data less its mean pattern, 2 power iterations, k + 10 directions.
  The two products are written for this tall, thin shape and tiled to stay in cache.
- NMF: randomised HALS. Its start is the PCA's components made positive (NNDSVDa); the data is
  compressed onto the PCA's basis plus a constant (one more pass), and every HALS pass works on
  that. A row of W and a column of H each update on their own, so each half of a pass is one
  sweep over every core. Stops when the misfit changes by less than 1e-4 of itself.
- In the window: PCA or NMF in the Decompose menu, components as a strip of patterns; choosing
  one shows its map as the image and its pattern on the pattern side.

26 Nov, Nick: binning shouldn't be hidden in PCA and NMF; it belongs to the Bin filter (now off,
2 x 2 or 4 x 4), and PCA and NMF run on the data as it is. At the held binning the matrix is the
held data itself (no copy). Full 515 x 515 patterns: PCA 27 to 30 s, NMF 35 s (each pass is about
3e11 multiply-adds); 2 x 2: 7.5 to 10 s, 11 to 14 s. Feeding the maths library's own kernels with
tiles turned into floats was no faster at full size and twice as slow binned 4 x 4: set aside.
Rebuilding from n components (`Reduced::rebuilt`, held data of rank n): never written out;
a detector image from it is its sum over the mean and over each component's pattern, times the
component's map.

GPU (`crates/gpu`, 26 Nov): the two large products as wgpu compute shaders (DirectX 12, Vulkan,
Metal), everything else on the processor. The matrix goes on the card in 1 GB pieces of whole
columns until the card reports it is full; one piece then comes off again for room, and the
rest waits in transfer buffers in main memory that the card copies from each product. The
products' working buffers are made first. Card errors are caught (an uncaptured-error handler)
and the products fall back to the processor. So it copes with any card: one that holds the
whole matrix runs at full speed, a small one streams. On the RTX 4080 SUPER (16 GB), 094941:
- binned 4 x 4 (2.1 GB): a product 0.06 to 0.08 s; PCA 0.75 s, NMF 1.3 s (processor 1.5, 2.3);
- binned 2 x 2: products 0.2 to 0.25 s;
- full size (17.2 GB, about 13 GB held on the card): products 0.63 to 0.76 s (2 s when the rest
  was copied in by the processor each time); PCA 5.8 s, NMF 9.2 s (processor 27 to 30, 35 s).
27 Nov:
- The mean pattern comes from the held data (one pass fewer), and the total variance is summed
  on the processor while the card does the products. NMF's start takes the table's average
  from the mean pattern too (it was another pass over 17 GB on the processor).
- The products' shaders rewritten: x or y comes through workgroup memory a tile at a time; each
  shader is compiled for 8, 16, 24 and 32 columns of x and y with its running sums written out
  as vec4 registers (a loop over an array put them in slow memory); A x takes four scan
  positions a thread, sharing each x value; A^T y takes one column a thread and splits the rows
  into stretches summed afterwards, so the card has enough workgroups. On a dense 9.7 GB 8-bit
  matrix: A x 0.41 to 0.057 s, A^T y 0.80 to 0.17 s. Four columns a thread for A^T y was
  slower (0.25 s; the columns are far apart in memory), two as well (0.2 s): set aside.
- Filled to the brim (14 GB of 16, Windows using 1 GB), A^T y slowed fourfold (0.9 s), and as
  much at 13 GB with nothing sent across; at 11.7 GB it was fine. Windows seems to move some of
  the card's memory out to main memory under pressure. So after the first piece that doesn't
  fit, pieces come off again until a quarter of what fitted is free: on the full scan, 10.7 GB
  on the card and 6.4 GB sent across, the two products 0.3 and 0.5 s (from 0.25 and 0.9).
- The x and y buffers are made once, before the matrix (no change in time, but they can't land
  in main memory).
- Main memory: the pieces waiting to be sent across are a second copy of the data, and on a
  card that shares main memory (Apple silicon, built-in graphics) so is everything on the card.
  They are kept only up to what is free less a quarter of the computer's memory (at least
  2 GB); pieces beyond that are made again from the data for each product (written into the
  spare buffer by the processor). Full size, 6.4 GB of it made again: 1.8 s a product in the
  synthetic test against 0.3 to 0.5 s kept, but nothing is pushed out to disk. On the Ryzen 9
  7950X (127 GB) everything is kept.
- 28 Nov, AVX2 on the processor (set aside 29 Nov: faer's product, below, is faster on the
  9950X too): the products' blocks were compiled twice, plain and for AVX2. Processor
  only, Ryzen 9 9950X, 32 threads: PCA at full size 15.3 to 6.7 s, NMF 19.0 to 9.1 s; binned
  2 x 2, 3.1 to 2.1 s and 3.9 to 2.9 s; the same results.
- 29 Nov, every processor: each block
  is turned into floats and handed to faer's matrix product, which has its own code for each
  processor. Mac (M4 Pro, 14 cores), 094941 binned 4 x 4, processor only: PCA 2.6 to 1.0 s, NMF
  4.0 to 2.4 s; on 4 threads PCA 4.1 to 1.3 s (the 9950X with AVX2: 1.3 s). The same weights and
  misfit to 7 figures. The 9950X, processor only, the 094941 scan held whole: faer against the
  AVX2 blocks, 32 threads, binned 4 x 4 PCA 0.57 to 0.41 s, NMF 1.08 to 0.93 s; 2 x 2 2.16 to
  1.61 s, 3.04 to 2.46 s; full size 6.70 to 4.70 s, 9.10 to 6.67 s; 4 threads, full size 19.7 to
  14.1 s, 26.1 to 21.1 s. The same weights. So the AVX2 blocks were removed: one route everywhere.
- 29 Nov, a card sharing main memory that can't keep the whole matrix (pieces made again for
  every product) is not used: the processor does PCA and NMF. On the Mac (24 GB) there was never
  room while the scan was held binned 4 x 4 (free memory about 7 GB, less 6 GB kept back): PCA
  binned 8 x 8 took 1.5 to 2.3 s on its graphics against 0.31 s on the processor, binned 4 x 4
  1.8 to 2.7 s against 0.87 s. With the whole matrix on its graphics, the M4 Pro's products
  take as long as the processor's (`gpu/examples/speed.rs`: A x 73 ms, A^T y 83 ms; processor
  72 and 72 ms).
- 29 Nov, later, on the Mac (094941 binned 4 x 4):
  - A MIB's frames along a scan row are read 16 at a time, and 8-bit frames binned with the bin
    size fixed when compiled: holding 4.0-4.8 to 3.5-3.7 s with part of the file in the cache;
    straight from disk, a read per frame reached 2.2-2.9 GB a second, 16 at a time 3.9-4.5.
  - The products on a Mac through Apple's Accelerate (the processor's matrix unit): PCA 0.57-0.65
    to 0.37-0.38 s, NMF 1.10 to 0.90 s, the same results to 6 figures.
  - SSB: the aberration phase's angles worked out once a run (the Guess 1.64 to 0.85 s, the same
    output byte for byte); step one's FFTs real along the rows (0.12 to 0.08 s).
  - Set aside: column sums as integers (no change in PCA or NMF, which do them alongside the
    passes); the Guess's trotter pixels listed once per frequency (tens of MB for about a third of
    0.85 s).
- Full 094941, 8 components: PCA 4.7 to 3.1 s, NMF 7.6 to 5.4 s; binned 4 x 4: 0.65 to 0.31 s
  and 1.34 to 1.07 s. NMF's own passes (90 to 135, on the compressed table) are 0.5 s binned
  and 1.6 s at full size, on the processor: small matrices, where the card would gain little
  once the copies there and back are counted. Left there.
- The window makes the matrix (and puts it on the card) in the background once the data has
  been read and filtered; PCA or NMF started before it is ready waits for it rather than
  making a second.
The 7 s first measured for PCA binned 4 x 4 on the card was the card starting up (finding it,
compiling its shaders); the window now starts it when a 4D file has been read.

28 Nov, on a Ryzen 9 9950X (32 threads) with an RTX 5090: the small steps waited on every core.
faer runs each call on every thread unless told otherwise, so PCA's QR of 64770 x 18 and NMF's
small products and updates (about 30 million multiply-adds a pass) were each spread over all 32
threads. When any core is busy with another program, every one of those steps waits a whole
scheduler time slice. With a quarter of the PC busy elsewhere, NMF binned 4 x 4 took 15 to 27 s
with 31 or 32 threads against 2.7 s with 30, and PCA's four QRs took 3 s of its 3.8 s on the
card. Now each product gets one core per 8 million multiply-adds and the QR likewise
(`pca_core::par`), the updates go in a few large tasks, and A x has at least four blocks a core.
Same results (PCA identical; NMF's start differs in rounding, so binned 4 x 4 it took 140
passes instead of 135, to a misfit 0.2559 either way). 094941, 8 components:

| | Before | After |
|---|---|---|
| Card, binned 4 x 4: PCA, NMF | 3.8 s, 27.7 s | 0.18 s, 0.51 s |
| Card, full size: PCA, NMF | 9.3 s, 55.8 s | 1.2 s, 2.5 s |
| Processor only, binned 4 x 4: PCA, NMF | 4.3 s, 27.3 s | 0.78 s, 1.2 s |

Times for 8 components of 094941 (64770 positions, 128 x 128 pixels):

| Step | Time |
|---|---|
| Matrix | 0.5 s |
| PCA | 1.7 s |
| NMF (PCA start included) | 2.5 to 2.9 s, 135 passes |

How it got there:
- NMF by plain HALS on the full matrix: 90 s; every pass read 4 GB twice, so memory set the pace.
- Randomised HALS with its own compression (six more passes): 9.5 s.
- Compression from the PCA's basis instead (one pass): 6.5 s.
- Each half-pass one sweep over every core instead of many small ones: 5.7 s.
- The start's row totals as one product instead of reading across the matrix: 2.5 s.
- 16-bit matrix and own products: no change in total. The products across the matrix took 0.3
  to 0.4 s each against 0.12 s down it.
- Those products eight columns at a time against each column of y (each y value used eight
  times): PCA 1.7 → 1.56 s, NMF 2.57 s. A small gain; they are no longer the main cost.

Set aside, with the reason:
- The PCA crate's row-by-row engine (`pca_core::decomp`): it reads rows, and the held data is by
  pixel; gathering 17 GB into rows would cost more than the decomposition.
- NMF's own compression of the data: six passes, where the PCA's basis plus a constant spans
  the data as well.

## Still to do, in order
In `TODO.md`, 4D-STEM: SSB with coma and higher aberrations if wanted; later raw MIB frames
(`R64`), flyback frames, the WS2 4D files, ptychography results.

## Questions for Nick
1. 4D files show in the browser like any other file, with the summed counts as the thumbnail
   (0.5 to 0.8 s for a 3 to 17 GB file). Is that right? Answered 28 Nov 2026 (Nick): yes, at the
   lowest priority, with a 4D sign until made; built.
2. Dimensionality reduction (answered: both, fast): done. PCA and NMF work on the patterns at
   their own size; the Bin filter (2 x 2 or 4 x 4) is the choice of binning, for speed.
