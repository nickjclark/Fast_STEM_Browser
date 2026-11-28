# Review: 4D-STEM, decomposition, GPU products, Patch-PCA (read-only)

Done from the clean `main` at 4b25e49, by reading the code only. No cargo, no build, nothing run or
measured, the viewer was never opened. Times marked "est." are estimates from the code, the
measured figures in `docs/4dstem_design.md` and typical hardware; none were measured here.
Items already listed in `docs/archive/audit_2026-11-26.md`, `audit_2026-11-23_engine.md` or
`TODO.md` are left out unless this review found them worse than written there.

How sure: **Traced** = followed through the code; **Read** = from reading, not every path
followed; **Possible** = plausible from the code, not shown.

Files read in full: `crates/engine/src/fourd.rs`, `fourd/com.rs`, `fourd/prep.rs`,
`fourd/reduce.rs`, `fourd/ssb.rs`, `crates/gpu/src/lib.rs`, `crates/pca/src/decomp.rs`,
`patch.rs`, `filter.rs`, `crates/engine/src/layers/pca_layer.rs`, `app/src/fourd_ui.rs` (lines
1-1110 and 1116-1235, 1519-1770: the engine-driving parts). Also the memory helpers in
`crates/engine/src/lib.rs`, `reader.rs:225-280`, `layers/mod.rs` (registry), the Cargo files and
build scripts.

---

## The GPU crate in one paragraph

`crates/gpu` uses **wgpu 30** (DirectX 12, Vulkan, Metal; no CUDA). `Gpu::new` asks for the
high-performance adapter and refuses a software one (`DeviceType::Cpu`), so WARP/llvmpipe are
never used. Two WGSL compute shaders (A·x and Aᵀ·y, each compiled for 8/16/24/32 columns) do the
two big products; everything else is on the processor. The matrix goes on the card in 1 GB
pieces until allocation fails, then 25 % comes off; the rest is kept in mapped transfer buffers
in main memory up to a budget (free memory less max(¼ RAM, 2 GB)), and beyond that pieces are
rebuilt by the processor for every product. A built-in GPU counts its pieces against that
budget. Card errors go to an uncaptured-error handler and each product falls back to the
processor on error, silently. With no card (or `STEM_NO_GPU`), `reduce::card()` is `None` and
every product runs on the processor with the same maths in f32, so results match; only speed
differs (27–30 s against 3 s for PCA at full size on the RTX 4080 PC, from the design doc).

## The load → decompose pipeline, and where the time goes

For 094941 (MIB 65 536 frames of 512×512 u8 behind 768-byte headers; HDF5 64 770 deflated
frames of 515×515 u8), on the 32-thread PC; measured figures are from `docs/4dstem_design.md`.

1. **Browsing / first image.** `reader::open` calls `fourd::open` (HDF5: metadata and the whole
   chunk index; MIB: map the file and parse every frame's header for its time,
   `fourd.rs:967-971`), drops it, then `open_4d` opens it again (`reader.rs:237-238`, `:252`) and
   decodes ~4096 frames for the summed image (`coarse_sums`). Warm: ~0.02 s per open plus a
   fraction of a second. Cold file: the MIB header scan alone touches 65 536 pages spread over
   16 GB (finding 13).
2. **Hold** (`fourd_ui.rs:1755` → `Cube::hold_with`). Opened a third time. Binning chosen from
   half of Windows' *commit* headroom (finding 2). Groups of ~4000 frames (two 1 GB buffers):
   stage one unpacks on every core (page faults on the map, or inflate with zlib-rs, plus binning);
   stage two turns each group round into pixel-major runs, overlapped with the next group's
   unpacking; then one more pass for the mean pattern. 3.9 s MIB / 3.5 s HDF5 at full size,
   floor ~2.5 s (design doc). Est. split: reading/page-in and unpack ~2–2.5 s, transpose ~1 s,
   mean pass ~0.3–0.5 s (serial f64 sums, finding 11). For 16-bit frames add a serial f32 total
   per frame (finding 11).
3. **Straight after the hold**, all at once: `totals` (another full pass, 0.5 s, view pool), the
   matrix for PCA/NMF (`fourd_premake`: the held data itself, no copy; putting it on the card is
   4.0 s at full size: every core writes columns into mapped staging, PCIe copy), the card's
   start-up (adapter, 16 pipelines; ~7 s the first time with cold driver caches), the first
   detector images.
4. **PCA** (`reduce::pca`): randomised SVD with 2 power iterations, l = k + 10 columns:
   3 × A·x and 3 × Aᵀ·y (each ~3.1·10¹¹ multiply-adds at full size), a CPU pass for the total
   variance alongside, QRs (faer), a small eigen-solve, then single-threaded bookkeeping
   (finding 12). On the card: products 0.3–0.5 s each, PCA 3.1 s. On the processor:
   A·x ≈ 5.6 s and Aᵀ·y ≈ 1.9 s each (scaled from the 128×128 figures in the doc), PCA 27–30 s.
   A·x is ~75 % of CPU PCA time (findings 4, 5).
5. **NMF**: PCA, then one product for the start (NNDSVDa), one for the compression onto the
   PCA basis plus a constant, an extra CPU pass for |A|² (finding 8), then 90–135 HALS passes on
   the small compressed matrices (~1.6 s, CPU, faer). 5.4 s on the card at full size.
6. **SSB**: one 2-D scan FFT per bright-disc pixel (disc binned to ≤ 6000 pixels), kept
   (2.6 GB on 094941, finding 10); step two 0.05–0.25 s per optics change; Guess 5 s.

---

## Findings, most important first

### 1. Stale SSB, Guess and PCA/NMF results are taken in after the data or the mask changed; SSB then keeps reusing the old step one — bug
- **Where:** `app/src/fourd_ui.rs:374-394` (`forget_results` does not stop or disown
  `ssb_job`, `guess_job`, `comp_job`), `:549-555` (hot pixels), `:802-822` (Rebuild from),
  `:1634-1639` (Cross), and where results arrive: `:691-701` (SSB), `:665-676` (Guess),
  `:610-619` (components). Compare `:743`, `:842-846`, `:642`: the centre-of-mass, image and
  totals jobs check `held.ptr_eq` and drop stale results; these three don't.
- **Failure:** click Guess (5 s) or SSB, then while it runs tick Hot pixels, change Cross,
  Centre patterns, Bin or Rebuild from. The job finishes on the old data and sets
  `f.ssb_prep = Some(old prep)`, `ssb_key` = the current settings, `source = Ssb`. The phase shown
  is from the old data/mask, and every later SSB run after an optics change reuses that old step
  one (`fourd_ssb` takes `f.ssb_prep.clone()`, `:909`, `:929-932`) — the hot pixels, the cross or
  the binning are never applied to SSB until something else clears it. Same for PCA/NMF: the old
  components are installed (`:614`), and Rebuild from then replaces the filtered data with a
  rebuild of the unfiltered data (its `det`/`bin` are the old ones, so it is self-consistent and
  looks plausible).
- **Confidence:** Traced. **Fix:** give SsbJob/GuessJob/CompJob the `Weak<Held>` (and mask key)
  they started on and drop results that don't match, as ComJob does; or stop them in
  `forget_results`.

### 2. Windows: the hold is sized from commit headroom (RAM + page file), not free memory; nothing else is budgeted, and allocations can't fail gracefully — memory
- **Where:** `crates/engine/src/lib.rs:105-113` (`memory_room` returns `ullAvailPageFile`; its
  comment says "what is free now"), used at `app/src/fourd_ui.rs:1758`
  (`room = memory_room(0)/2` → `bin_for`). Not counted: the two group buffers
  `fourd.rs:403`, `:448`, `GROUP_BYTES = 1 GB` (`:468`), i.e. +2.1 GB at bin 1–2; later copies
  (`prep.rs:77-133`, kept beside the raw copy), SSB's FFTs (finding 10), the card's transfer
  buffers.
- **Cost:** `ullAvailPageFile` is the commit the process may still take, page file included,
  so on a PC with a page file it is often 1.5–2× the physical free memory. Example, 16 GB PC,
  16 GB MIB: room ≈ 12 GB → binned 2×2 (8.6 GB, u16) + 2.1 GB of group buffers ≈ 10.8 GB on a
  machine with ~10 GB physically free → paging during the hold; then SSB adds 2.6 GB, Centre
  patterns another 8.6 GB. With physical free memory (`memory_free`, `ullAvailPhys`) the same PC
  would hold 4×4 (2.1 GB) and stay in RAM. Worse than the 26 Nov note "keeps both copies": with
  Centre **and** Bin ticked the peak is raw + shifted + binned (`fourd_ui.rs:592-600`; the shifted
  copy is alive while the binned one is made) = 2.5× the raw bytes for u8; since raw may be up
  to half the commit headroom, that can exceed the commit limit, and Rust aborts the process on a
  failed allocation (no `try_reserve` anywhere in these paths).
- **Confidence:** Traced (code); the Win32 meaning of `ullAvailPageFile` is documented.
  Paging/abort on a given PC: Possible.
- **Fix:** size the hold from `memory_free` (physical), subtract the group buffers (or scale
  `GROUP_BYTES` to the room, e.g. min(1 GB, room/16); TILE needs only ≥ 256 frames), and check
  room before making a 4D-filter copy, SSB step one or the card's copy; use `try_reserve` for
  the big buffers so a shortfall is a message, not a crash. Fuse shift + bin so the full-size
  shifted copy is never made when both are on.

### 3. A second matrix upload starts while the first is still running; the second sees a full card for the rest of the session — speed / memory
- **Where:** `app/src/fourd_ui.rs:629-631` (premake whenever `prepared` is empty; no check of
  `premaking`), `:954-968` (`Stop::never()`, thread keeps its own cell and `held`),
  `:549-555` (Hot pixels → `drop_later(prepared.take())`), `:1634-1639` (Cross and its width:
  `prepared = None` on every change of the DragValue), `crates/gpu/src/lib.rs:461-487` (pieces
  placed until allocation fails, decided once).
- **Failure:** the file finishes reading, the upload starts (4 s at full size), the user ticks
  Hot pixels or drags the cross width 1→3: one more upload per change, alongside the first. The
  later one finds the card full, so its matrix goes mostly to transfer buffers or "made again
  per product" — and that layout is kept: PCA/NMF products run at 1–2 s instead of 0.3–0.5 s for
  the rest of the session (the doc measured 1.8 s per product for "made again"). Meanwhile main
  memory holds two staging copies. Ticking Hot pixels first is a natural first step, so this is
  likely in normal use.
- **Confidence:** Traced (path); the slowdown depends on timing: Possible.
- **Fix:** one upload at a time — stop the previous one (thread a Stop into `prepare` and check
  it per piece in `Matrix::new`) and start the next only when it has let go; better, keep the
  card's copy across mask changes and apply the mask as column weights (zero rows of x, ignore
  outputs of Aᵀy), since only columns are dropped.

### 4. CPU A·x is split into only n/2048 tasks: two rounds on a 30-thread pool, a quarter of the cores on a 128×128 scan — speed
- **Where:** `crates/engine/src/fourd/reduce.rs:133` (`ROWS = 2048`), `:158-177`; the pool is
  cores − 2 (`fourd.rs:796`).
- **Cost:** 64 770 or 65 536 positions → 32 tasks for 30 threads: 2 threads do a second round,
  so A·x takes ~2× the balanced time; on a 16-thread laptop (14 in the pool) 3 rounds for 2.3
  of work. A 128×128 scan gives 8 tasks: 8 of 30 threads busy. Also each task keeps l × 2048
  accumulators (147 KB for l = 18) and streams them through L2 for every column, re-converting
  the same 2048 counts to float l times. The doc's own figures (A·x 0.3–0.4 s against Aᵀ·y
  0.12 s at 128×128) fit this. Est.: balanced and re-blocked (ROWS ≈ 256–512 so the accumulators
  stay in L1, ≥ 4 tasks per thread), A·x ≈ Aᵀ·y speed → CPU PCA at full size ~27 s → ~13–15 s.
- **Confidence:** Traced (task count); gain Possible. **Fix:** choose ROWS from n and the pool
  size (n / (4 × threads), clamped 256–2048).

### 5. Release builds are plain x86-64 (SSE2, no AVX/FMA) and the 4D hand kernels have no AVX2 path — speed (CPU-only PCs)
- **Where:** `Cargo.toml:6-7`, `scripts/build_share.ps1:24-32` (no `target-cpu`/features; no
  `.cargo/config.toml`). Kernels: `reduce.rs:155-188` (`mul_as`), `:237-290` (`mul_t_as`),
  `fourd.rs:637-649` (`add_pixels`), `:431-446` (turn). `crates/pca/src/filter.rs:59-87` and
  `layers/dsp.rs:27-36` already show the runtime-dispatch pattern (faer and rustfft dispatch on
  their own).
- **Cost:** compiled 4-wide with separate multiply and add. `mul_t_as` keeps 8×8 running sums
  (`:260`) = all 16 SSE registers, so it spills; with AVX2 they fit in 8 of 16 ymm registers.
  Est. 2× on Aᵀ·y from 8-wide alone, up to ~3–4× with FMA; A·x gains after finding 4's
  re-blocking (today it is L2-bound). `add_pixels` is memory-bound: little gain. Note Rust never
  fuses `a*b+c`, so FMA needs `mul_add` inside the AVX2+FMA copy only (in the SSE2 copy
  `mul_add` would call slow libm).
- **Confidence:** Read (flags); gain Possible. **Fix:** `#[target_feature(enable = "avx2,fma")]`
  copies of `mul_as`/`mul_t_as` chosen at run time, as filter.rs does.

### 6. More than 22 components: every product silently runs on the processor, and the result still names the card — speed
- **Where:** `reduce.rs:399` (`l = k + 10`), `crates/gpu/src/lib.rs:575-577`, `:617-619`
  (l > 32 → error), `reduce.rs:145-152`, `:193-201` (error → CPU, no note), `:474` (NMF's
  compression uses l + 1), `:681` (`on` = the card's name whenever a card copy exists);
  `fourd_ui.rs:1534` allows up to 32 components.
- **Cost:** k = 23..32 → PCA at full size ~3 s → ~27–30 s (plus NMF's own products);
  k = 22 → NMF's compression product alone on the CPU (~2 s at full size). The Decompose menu
  still says it ran on the card.
- **Confidence:** Traced. **Fix:** cap l at 32 (31 for NMF) when on the card, or run wider
  products as two ≤ 32-column passes; set `on` from where the products actually ran. Also:
  l = k + 10 is padded up to the shader width anyway (k = 8 → 18 → 24 computed), so taking
  l = the next width up costs nothing and improves the randomised SVD.

### 7. The centre-of-mass job recomputes the best turn on every update and throws it away; the turn also has a closed form — speed (dragging)
- **Where:** `fourd_ui.rs:766-770` (`best_turn` always), `:745-747` (used only when
  `f.turn` is `None`); `com.rs:112-135` (381 curl evaluations, each allocating two turned fields).
- **Cost:** design doc: 33 ms for the CoM, 0.1 s for the turn → every CoM/DPC update while
  dragging takes ~0.13 s instead of ~0.03 s (4×). The curl of a field turned by θ is exactly
  cos θ · curl + sin θ · div at every pixel (also for the central differences used), so the mean
  square curl is a quadratic in (cos θ, sin θ): two passes (curl and divergence, for flip and
  no flip) and a 2×2 eigenvector give the exact optimum, ~1 ms, no 0.1° grid.
- **Confidence:** Traced. **Fix:** compute the turn in the job only when it is wanted; replace
  the sweep with the closed form.

### 8. NMF makes an extra full CPU pass for |A|² that PCA already has — speed
- **Where:** `reduce.rs:494` (`t.norm2()` → `col_sums`, a full pass on the processor even with
  a card), `:439` (PCA's total variance, same kind of pass, discarded after `share`).
- **Cost:** |A|² = Σ(a − m)² + n·Σm² exactly (the f32 rounding of m adds ~1e-7 relative). One
  17 GB serial-f64 pass at full size, est. 0.5–1 s of NMF's 5.4 s.
- **Confidence:** Traced. **Fix:** return `total` from `pca` and use
  `total + n · Σ mean²`.

### 9. The held type comes from the pixel type's maximum, not the data's: 16-bit data binned 2×2 is held as 32-bit floats — memory
- **Where:** `fourd.rs:352-359` (`held_bytes`: U16 × 4 > 65535 → 4 bytes), `prep.rs:128-131`
  (anything not U8 binned → F32), `reduce.rs:349` (the `U16 && extra == 1` branch is dead, so
  U16 data binned further would be F32 — reachable only from `reduce()`/examples, not the UI).
- **Cost:** the 256×256-pattern 16-bit HDF5 (8.6 GB at u16): binned 2×2 is 4.3 GB as f32,
  where u16 would be 2.1 GB if counts stay under 16 384 (Merlin 12-bit always does: 4095·4,
  and even 4095·16 for 4×4). 6-bit Merlin `U08` frames: 63·4 = 252 fits u8, so 2×2 could be
  4.3 GB instead of 8.6. On 8–16 GB PCs this is often the difference between 2×2 and 4×4.
- **Confidence:** Traced (sizes). **Fix:** take the maximum from the MIB header's counter depth
  (or HDF5 attributes, or the ~4096 frames `coarse_sums` already decodes, with a check while
  holding) and pick the smallest type that holds max × bin².

### 10. SSB keeps a full complex FFT per disc pixel: 2.6 GB on 094941; half would do — memory / speed
- **Where:** `ssb.rs:135-152`, `:514-518` (complex FFT of real data), `Prepared` `:76-82`
  kept in `f.ssb_prep`.
- **Cost:** 4989 disc pixels × 64 770 × 8 bytes = 2.6 GB (at full size or held 2×2 the disc
  binning lands at ~5000 pixels either way). The runs are real, so g(−Q) = conj g(Q): a
  real-to-complex FFT (`realfft` is already a dependency of the engine) stores half and does
  about half the step-one work; step two reads g(−q) as the conjugate.
- **Confidence:** Read. **Fix:** as said; also reuse the per-pixel run and FFT buffers
  (each disc pixel allocates ~0.8 MB, `:143`, `:515`).

### 11. Serial floating-point sums in full-size passes — speed
- **Where:** `fourd.rs:419` (each 16/32-bit frame's total as a serial f32 sum), `:462` (mean
  pattern after the hold: serial f64 per pixel run), `prep.rs:147` (same, after Centre/Bin),
  `reduce.rs:298-299` (`col_sums`: PCA's total variance and NMF's |A|²).
- **Cost:** Rust/LLVM keeps float sums in order, so each is one dependent chain (~4 cycles per
  add), not vectorised. Est. ~0.5 s per 17 G-element pass on 30 threads (e.g. ~13 % of the 3.9 s
  hold for the mean pass); for 16-bit HDF5 frames the per-frame f32 total is ~30 % of per-frame
  CPU work beside inflate (65 k adds against inflating 128 KB). The u8 path already sums in
  integers and is fine.
- **Confidence:** Read; costs Possible. **Fix:** integer sums for integer data (exact, and they
  vectorise), or 8 independent accumulators; better, accumulate each pixel's sum during stage
  two of the hold while the group is in cache, and reuse the per-frame totals the hold already
  writes (`live`) as `Held::totals` at bin 1 instead of the separate 0.5 s pass
  (`fourd_ui.rs:655-656`).

### 12. PCA's small-matrix work is single-threaded and bounds-checked per element — speed (card path)
- **Where:** `reduce.rs:441` (Gram matrix l²·p = 86 M f64 multiply-adds in `Mat::from_fn`),
  `:448-452` (components p·k·l, scores n·k·l), `:147`, `:195-198` (host reshuffles per product),
  `crates/gpu/src/lib.rs:582-587`, `:623-628`, `:611`, `:649` (transposes, one thread).
- **Cost:** est. 0.2–0.4 s for the Gram/components at full size plus ~30–50 ms of copies per
  product (8 products in NMF): roughly 10–15 % of the 3.1 s PCA on the card.
- **Confidence:** Read; cost Possible. **Fix:** faer `matmul` for zᵀz, z·w and q·w; one
  parallel transpose per product.

### 13. Opening a MIB reads every frame's header; a visit opens the file 2–3 times — speed (cold files)
- **Where:** `fourd.rs:967-971`; `reader.rs:237-238` then `:252` (open, drop, open again);
  `fourd_ui.rs:1756` (again for the hold).
- **Cost:** warm 0.02 s (design doc). Cold, 65 536 page faults spread 256 KB apart over 16 GB,
  each a separate small read: est. seconds on an SSD, minutes on a USB disk or network share,
  before the first image appears (and for each thumbnail). The row length and the frames to skip
  are found from the first few rows.
- **Confidence:** Read; cold cost Possible. **Fix:** parse the first ~2000 headers (8 rows),
  spot-check a few near the end; keep the opened `Cube` instead of reopening.

### 14. The hold reads the mapped file through page faults only, and the 16 GB map stays in the viewer's working set — speed / memory
- **Where:** `fourd.rs:54`, `:770-774` (`Mmap::map`, no advice), `:450-458` (groups);
  `reduce.rs:38-41` (card budget from `memory_free` right after the hold).
- **Cost:** on a cold file each core waits on its own small faulting reads; asking the system to
  read the next group ahead (`PrefetchVirtualMemory` on Windows, `madvise(WILLNEED)` elsewhere)
  while the current one unpacks turns that into large reads. After the hold the touched file
  pages count in the process's working set until Windows trims them, so `ullAvailPhys` read for
  the card's budget is low and more of the matrix is "made again per product".
- **Confidence:** Possible. **Fix:** prefetch group g+1 during g; drop the map (or the touched
  ranges) when the hold is done — the Cube's facts don't need it.

### 15. Leaving a 4D file keeps its data alive while its matrix upload finishes — memory
- **Where:** `fourd_ui.rs:963-966` (thread holds `held` and the cell, `Stop::never()`),
  `:1067` (`drop_later` drops only the window's references).
- **Cost:** flick to the next 4D file within the ~4 s upload: the old held copy (up to half
  the room) plus its staging stays until it ends, while the new file's hold allocates its own:
  ~2× peak. The 26 Nov audit noted the Stop does nothing; this is the memory side of it.
- **Confidence:** Traced. **Fix:** the Stop from finding 3, checked per piece.

### 16. On a built-in GPU with little free memory, every product rebuilds the whole matrix through staging; probably slower than the processor — speed
- **Where:** `crates/gpu/src/lib.rs:320`, `:463-466` (shared → no piece placed if the budget
  is 0), `:510`, `:560-566` (made again per piece per product), `reduce.rs:38-41`.
- **Cost:** budget = free − max(¼ RAM, 2 GB) is 0 on most 8–16 GB laptops after a hold, so each
  product copies the matrix twice through shared memory plus the shader's own read: est. ~3–4×
  the memory traffic of a processor product, on a ~20–50 GB/s bus. There is no check that the
  card is faster.
- **Confidence:** Possible. **Fix:** when `shared_memory` and nothing fits, use the processor
  (or time the first product both ways).

### 17. Pieces are 1 GB whatever the adapter's binding limit — bug (low)
- **Where:** `crates/gpu/src/lib.rs:37`, `:270-275` (requests min(adapter, 2 GB)), `:443`
  (piece size from `PIECE_BYTES` only), `:449` (`partial` alone is ~134 MB at n = 65 536).
- **Failure:** on an adapter reporting a smaller `max_storage_buffer_binding_size` (some
  GL/older drivers report 128–512 MB) every bind group fails validation; that is caught, so
  after uploading the whole matrix every product falls back to the processor.
- **Confidence:** Read. **Fix:** piece size and working buffers from the device's limits.

### 18. Patch-PCA: one filter object serves every layer, so its single fit and peak caches are shared by both passes — speed (2D)
- **Where:** `crates/engine/src/layers/pca_layer.rs:117-120`, `:506-517`, `:535`; one instance
  in `layers/mod.rs:449`, `:466-469`; "Add a second pass" reuses it, `app/src/layers_ui.rs:1076-1077`.
- **Cost:** with two passes, pass 2's fit replaces pass 1's. Changing pass 1's component count
  or Left out (meant to be a rebuild in a fraction of a second) refits pass 1 from scratch
  (seconds), and dragging pass 1's peak settings after a run recomputes the FFT spacing and the
  flattened image first, since the peak cache now holds pass 2's input. Results stay correct
  (keys include the input).
- **Confidence:** Traced. **Fix:** key the caches by layer (or keep 2–4 slots keyed by input and
  fit key).

### 19. Work on the window's thread during 4D drags — speed (frame time)
- **Where:** `fourd_ui.rs:782-787` (`turned` and, for Integrated, `com::integrate`: three
  508×510 FFTs with a new planner, ~6 ms per the doc), `:550` (hot-pixel search, a sort of the
  pattern plus a small allocation per pixel), `:408` → `:434-442` → `fourd.rs:120-137`
  (`mask_binned` loops over all 265 k full-size pixels and the detector is rebuilt every frame
  the shape changes).
- **Cost:** est. 2–5 ms per drag frame for the mask/detector, +6 ms per iCoM/iDPC update.
- **Confidence:** Traced. **Fix:** do the integration in the CoM job; cache the binned mask by
  (bin, cross, width, hot).

### 20. A damaged 4D file can still end the program — bug (low)
- **Where:** `fourd.rs:1064-1066` (`at`/`seen` allocated from the shape before any check against
  the chunk count or file size; reached while browsing, via `reader.rs:237`), `:961-962`
  (`len / stride` with stride 0 if a MIB header gives size 0 and 0×0 frames).
- **Confidence:** Read. **Fix:** the size checks added to the 2D reader for H5 (23 Nov audit).

### 21. Centre of mass reads the detector's data three times — speed (small)
- **Where:** `com.rs:51-53` (three `add_pixels` over the same pixels).
- **Cost:** one fused pass (each run read once into three sums) cuts the CoM's memory traffic
  to a third: est. 33 → ~12 ms on 094941's 5024-pixel disc, ~0.1 → 0.035 s for a full-size disc.
- **Confidence:** Traced (traffic), gain Possible.

### 22. Progress bars can show another job's progress or freeze — tidy
- **Where:** `fourd.rs:799-803`, `:851-862`. Progress is a thread-local set on the worker that
  runs a job; parallel parts run on other workers (SSB's per-pixel reports at `ssb.rs:141`
  write to whatever job that worker last ran), and a worker that steals another job's top level
  while waiting resets the thread-local to `None` when that job ends.
- **Confidence:** Possible. **Fix:** pass the `Arc<Progress>` to the work, not a thread-local.

### 23. HDF5 4D files are read only in HyperSpy layout with exactly one frame per chunk — capability
- **Where:** `fourd.rs:1028` (`Experiments/<g>/data` only), `:1052-1055` (chunk must be
  [1, 1, h, w]).
- **Note:** files chunked by scan row ([1, sw, h, w], usual when written row by row), by
  blocks, or in other layouts (py4DSTEM/EMD 1.0, a plain `/data`) are refused, which may include
  the ~3 GB 16-bit files. Row chunks would be a small extension (one chunk per task, inflate
  once per row).

### 24. Smaller points
- GPU `sum`/`sum_t` are dispatched for n·width threads but index vec4s, so ¾ return at once
  (`gpu/lib.rs:605-606`, `:643-644`). Tidy.
- `unshuffle` allocates a new frame per frame (`fourd.rs:168-170`), the per-frame allocation
  the comment above warns about; only for shuffled multi-byte HDF5. Tidy.
- `add_pixels` splits the scan into 4096-position spans (`fourd.rs:562`, `:640`): a 128×128
  scan uses 4 threads for every detector image. Tidy.
- PCA components have no sign convention (`reduce.rs:448-452`); the fixed seed makes it
  repeatable, but a component's map and pattern can come out inverted between data sets.
  Patch-PCA fixes signs HyperSpy's way (`decomp.rs:532-550`). Tidy.
- The least-curl turn has the 180° ambiguity the docs mention; it could be settled by the sign
  of the divergence against the summed counts (atoms pull the beam inward), which the closed form
  of finding 7 gives for free. Possible.
- Changing Cross drops the matrix on the window's thread (`fourd_ui.rs:1636`, plain `= None`),
  where every other path uses `drop_later`. Tidy.

---

## Checked and found sound
- Randomised SVD (`reduce.rs:391-456`): implicit centring in both products is right
  (A_c x = Ax − 1·(mᵀx), A_cᵀy = Aᵀy − m·(1ᵀy)); QR between power steps; B Bᵀ eigen-solve;
  components Zw/s and scores Qws are the right and left singular pairs; shares over the centred
  total. NNDSVDa (`:552-603`) scales correctly given that scores carry the singular values.
- HALS (`reduce.rs:485-548`): H and W updates, compression A ≈ Q(QᵀA) with the constant in Q,
  and the misfit identity are right.
- Centre of mass, DPC, curl, mirrored Fourier integration (`com.rs`): signs, the +0.5 pixel
  centres, binning to full pixels, the mirror signs per quadrant, Φ = (kx Fx + ky Fy)/(2πi|k|²).
- The turn and flip: `turned` is rotate∘swap, SSB's `shift` and `guess` use the inverse
  swap∘rotate(−θ) consistently (`ssb.rs:187-193`, `:341-348`).
- SSB: λ (relativistic), Q → disc-pixel shift λ·r/α, trotter masks as ptychography40, weak-phase
  identity (plus − minus)/2 = iΦ(Q), DC term, unit handling nm/pm/µm in `fourd_ui.rs:933-942`.
- Overflow: every binned integer type has room (u8 bin ≤ 16 → u16; U16 binned → f32; u32
  sums), saturating casts, u8 totals in u32.
- Odd sizes: 515 → 257 drops the last row/column consistently in hold, mask, binning, matrix;
  FFT frequency signs for odd and even scans.
- Unsafe writes in the hold (`fourd.rs:431-446`): tiles own disjoint pixels, groups disjoint
  frames, and unpack/turn use different buffers. GPU `fill_into` splits the mapped view
  disjointly. Queued writes into the spare buffer are ordered after the previous piece.
- MIB: header fields, big-endian handling, rows from timestamps and the flyback frame dropped.
- Patch-PCA: band colouring in `rebuild` keeps parallel pastes apart (checked the bounds with
  and without sub-pixel offsets); Poisson scaling and its undoing; the exact/randomised choice;
  the Gaussian matches scipy (axis order, reflect mode, truncate 4).

## Not checked
- Nothing was run or timed; all gains are estimates.
- The pattern drag code past `fourd_ui.rs:1235` and the measuring hooks were only skimmed.
- `crates/pca/src/peaks.rs`, `lattice.rs`, `spectrum.rs` and `engine/src/columns.rs` were out of
  scope.
- WGSL shaders were checked for indexing, not for speed on non-NVIDIA cards.
