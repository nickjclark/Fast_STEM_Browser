# Review: Noise2Void and the 4D-STEM window code (28 Nov 2026)

Read-only. Nothing was built, run or changed. Done from commit `4b25e49`, by reading the code. Items
already in `TODO.md` or `docs/archive/audit_2026-11-26.md` are left out. These include the 4D threads
having no crash guard, Stop on "Reading patterns" being a dead end, the unstoppable "Making the
matrix", the optics resetting to 200 kV / 20 mrad / 50 pm, the pattern under the pointer being read on
the window's thread, the Mac batch never being split, batch splitting hurting quality, and the
4.4 GB NVIDIA add-on.

How sure each finding is:
- **Traced**: followed through the code.
- **Read**: seen in the code, not every path followed.
- **Possible**: plausible, not shown.

Severity is one of bug, speed, memory or tidy.

---

## Ranked summary

1. **The Noise2Void filter can give an image the previous image's result.** After a cancelled
   denoise, the next request takes the reply that was still on its way. On a video or series it
   stays one frame behind, and the wrong result is kept as that frame's. Bug, Traced.
   `crates/engine/src/n2v/filter.rs:110-137`, `client.rs:238-270`.
2. **4D: SSB, Guess, PCA and NMF results are taken in after the data has changed.** Stale SSB
   first steps are then kept and reused. Bug, Traced. `app/src/fourd_ui.rs:610-619`, `:665-676`,
   `:691-702`, with `:802-822`, `:557-567`, `:548-556`, `:1544`, `:1613`.
3. **4D: switching Hot pixels off doesn't redo the PCA/NMF matrix or SSB's first step.** Both
   still leave the hot pixels out. Bug, Traced. `fourd_ui.rs:548-556`.
4. **4D: Stop on "Centring patterns" or "Binning patterns" does nothing.** The flag never reaches
   the thread, and the result is put in place anyway. Bug, Traced. `fourd_ui.rs:585-606`, `:575`.
5. **Each denoise empties the trainer's GPU memory cache twice and asks the driver for free memory.**
   Every video frame starts with nothing allocated on the card. Speed: Read; the size of the effect
   is Possible, perhaps 10-50 % at 1024². `n2v_train/src/lib.rs:68,74`, `gpu.rs:110-124`.
6. **Denoising runs in float32 with TF32 off, but with channels-last weights and inputs on CUDA.**
   That is the layout `PLANNING.md` (set aside, line 197) found 2-3x slower in float32. Also no
   bfloat16, even for live images. Speed, Possible (needs measuring). `denoise.rs:92-101`,
   `net.rs:99-105`.
7. **The live image has no cost limit.** Up to 2048² the whole image is denoised every second;
   above that, at fit, half the image. That takes about 20-35 % of GPU training time, and on the
   processor as much as training itself. Speed, Read (estimates). `train.rs:496-502`,
   `app/src/n2v_ui.rs:392-409`.
8. **The add-on download has no timeouts.** If the connection stalls it hangs for ever, and Cancel
   can't end it. Bug, Traced. `engine/src/n2v/addon.rs:227-245`; ureq 3.5.2 has every timeout off by
   default.
9. **The Noise2Void view uploads the whole frame as two egui textures.** The card device allows at
   most 8192 px a side, so an image above that is refused. The app's error handler stops a crash;
   what the view then shows needs checking on screen. Bug, Read (the limit is traced) / Possible
   (what is seen). `n2v_ui.rs:306-325`, egui-wgpu `setup.rs:272`, `app/src/main.rs:1238-1245`.
10. **Training on many frames blocks the window.** Train sends every frame through the pipe from
    the window's thread. The trainer then keeps 2-3 copies of all of them. Speed and memory,
    Traced. `n2v_ui.rs:714`, `client.rs:192-225`, `train.rs:263,281`.
11. **Video denoising runs one frame at a time, with nothing overlapped.** The card waits while
    pixels cross the pipe and the processor prepares them. Speed, Read: about 15-30 % at 1024².
    `filter.rs:129`, `video.rs:463-490`.
12. **Average flips does four complete denoises.** Each has its own flipping on the processor,
    padding, upload and download. Speed, Traced. `denoise.rs:135-145`.
13. **About 7 copies of the image are made on the processor per denoise**, in the trainer and the
    viewer. Speed and memory, Traced. `lib.rs:56-73`, `proto.rs:107-111`, `denoise.rs:83-109`,
    `client.rs:386`, `:256`.
14. **For applying a model, BatchNorm isn't folded into the convolutions, and LeakyReLU makes a
    new tensor.** Speed, Possible: about 20-30 % of denoise time. `net.rs:37-41`.
15. **Training waits for the card at every step**, then copies the next batch twice on the main
    thread. Speed, Read: about 5 %. `train.rs:434-438,465`.
16. **4D: switching Hot pixels or Cross starts another unstoppable matrix making beside the one
    already running.** Each is a full copy of the data, on the card too. Memory, Traced.
    `fourd_ui.rs:629-631`, `:963-966`.
17. **4D: leaving a file doesn't stop the matrix making**, and the next file's "fits in half the
    free memory" test still counts the old data. Memory: Traced (the work goes on) / Possible
    (needless binning). `fourd_ui.rs:1043-1069`, `:1758`.
18. **A NaN loss is noticed only after Adam has stepped.** The ruined weights are kept, shown,
    saveable and continued from. Bug (rare), Traced. `train.rs:459-477`.
19. **On a Mac the trainer never gives GPU memory back between runs**, because the cache is emptied
    only for CUDA. Memory, Traced. `gpu.rs:110-114`.
20. **Continue replays exactly the same crops, flips and blind pixels as the first run**, because
    the sampler is seeded the same way each time. Quality, Traced. `train.rs:380`.
21. **A run that fails before it starts still marks the view as trained.** Save model and Add as
    filter then export untrained, random weights. Bug (minor), Traced. `n2v_ui.rs:714-716`,
    `train.rs:299-327`.
22. **The trainer's log goes nowhere.** A crash, a missing DLL or a CUDA failure shows only "The
    trainer stopped unexpectedly". Tidy, Traced. `client.rs:106`.
23. **The window redraws after every trainer message**, about 23 times a second while training,
    even with the view closed. Speed (minor), Traced. `client.rs:159`, `n2v_ui.rs:200`.
24. **With no NVIDIA card, libtorch takes every core at normal priority.** Windows' Intel OpenMP
    keeps spinning for 200 ms after each step, alongside the viewer's own thread pools. Speed,
    Possible. `client.rs:104-125`.
25. **The add-on download has more gaps:**
    - no fixed SHA-256, though the URLs and sizes are fixed
    - no resume of a 3-4 GB download
    - Windows' own proxy setting isn't used
    - a `download.zip.part` is left if the viewer closes mid-download

    Tidy, Read. `addon.rs:204-252`.

---

## A. Noise2Void

### A1. Correctness

**A1.1 The filter can return the previous request's image.** Bug, Traced.

- `Session::denoise` (`client.rs:238-270`) notes `st.images`, sends, and returns the first image
  that comes back with `final: true` and `region == [0, 0, w, h]` once `images > before`. Requests
  carry no id.
- In `Noise2Void::iterate` (`filter.rs:129-137`), a stop makes `denoise` return `Err("Stopped")`.
  The trainer is still working on that request (it reads no messages during a denoise) and sends
  its image later.
- The next `iterate` gets the `APPLY` lock as soon as the cancelled one lets go. It notes the same
  `before` and sends its frame. The old reply then arrives with `images = before + 1` and a
  matching region, and is returned as this frame's result.
- Its own reply arrives next and is taken by the following request. The lag carries on as long as
  requests follow each other.

When it happens:
- A run of a slow layer is replaced whenever the image or frame changes (`engine.rs:787-791` sets
  `old.stop`). So flicking through a series, or through same-sized images with Keep filters on,
  shows each image with an earlier one's denoised result.
- Stopping and restarting Run on all frames puts every frame one behind.
- The wrong result is stored as that frame's slow-layer result, so it stays until something
  changes.
- A late `error` from a cancelled request is likewise blamed on the next one.

Fix: give each `denoise` an id, have the trainer repeat it in its `image` and `error` replies, and
have the client wait for its own id. Short of that, after a cancel, count the replies still owed
and drop that many before taking the next.

**A1.2 A NaN loss is noticed after the damage is done.** Bug (rare), Traced.

- `train.rs:459-465` does `backward`, `opt.step()`, and only then reads the loss. The check at
  `:474` comes after Adam has applied NaN gradients.
- `train()` (`:327`) puts that model back as `current`. The final image is made from NaN weights
  and sent (an all-NaN live image).
- Save model, Add as filter and Continue all then use the NaN model.

Fix: read the loss before `opt.step()` (the code already waits for it each step), skip the step and
stop with the weights unchanged.

**A1.3 A run that fails before `started` leaves random weights as `current`.** Bug (minor), Traced.

- With `from: "none"`, `train()` makes a fresh model (`train.rs:300-302`). `run()` can fail before
  `started`, for example in `part_size` with "one crop doesn't fit" (`:167-178`). The fresh model
  still goes into `st.current` (`:327`).
- The view sets `trained = true` as soon as the message is sent (`n2v_ui.rs:715`). So Continue,
  Save model and Add as filter are enabled and act on untrained weights (steps_done 0).

Fix: set `trained` from `finished` with steps > 0, and keep the earlier `current` if no step was
done.

**A1.4 Continue replays the same batches.** Quality, Traced.

- The batch thread is seeded with `s.seed` on every run (`train.rs:380`). A Continue therefore sees
  exactly the same crops, flips and blind pixels, in the same order, as the first run did.

Fix: seed with `s.seed ^ model.steps_done` (or the offset). Runs from scratch with the same settings
stay repeatable.

**A1.5 The held-out loss rests on very few blind pixels.** Tidy, Traced (numbers).

- Held-out crops are `min(crop, held rows, width)` rounded to 8 (`train.rs:77`). On a 1024² image
  with 10 % held out, that gives 96 px crops.
- `grid_points(96)` gives 2 × 2 blind pixels (`mask.rs:24-28`). 10 crops × 4 masks × 4 = 160 values
  make the whole held-out loss: about ±11 % noise, which hides trends of a few per cent.
- n2v_stem does the same, so it is as specified.

Suggest: more fixed masks (16, cheap, no gradients), or shifted grids, for the held-out sets only.

**A1.6 The viewer lets you choose a 64 px crop, which the trainer refuses.** Tidy, Traced.

- The Crop control runs from 64 px (`n2v_ui.rs:531-533`).
- `Settings::problem` (`engine/src/n2v/mod.rs:86-106`) doesn't check
  `crop >= 2 × (spacing + jitter) + 1` (65 at the defaults). The trainer rejects it
  (`model.rs` check), so the user meets the error only after pressing Train.

Fix: start the range at 96, or check it in `problem`.

**A1.7 Any `error` message turns `training` off in the viewer.** Bug (minor), Traced.

- The client does this for every `error` (`client.rs:404-414`).
- The trainer sends errors in the middle of a run and carries on: a bad `region` (`train.rs:417`)
  and a line it can't read (`:422`). Steps keep arriving, but the view shows Train, not Stop.
- The viewer doesn't send bad regions today, so this is latent.

Fix: only `done`, or an error before `started`, should end `training`.

These checked out:
- Masking: the blind pixel and its struct line are replaced by the mean of the void box, without
  the line, read from the unmasked crop. The loss is taken only at the blind pixels.
- The held-out rows are never cropped for training. BatchNorm statistics come only from training
  crops.
- `part_size`'s trial passes restore BatchNorm's statistics.
- Normalising and its inverse.
- Reflect padding up to the next multiple of 2^depth and the cropping back.
- Tiles start on the 8 px grid, with 64 px of context (more than the receptive radius), so there
  are no seams. `PLANNING.md` measured 1.7e-6 between tiled and whole.
- Live regions start on the grid and add the blur radius to the margin.
- bfloat16 autocast covers only the forward pass; the loss and DecoNoising are in float32; the
  backward pass is outside autocast.
- Saving and loading: channels-first float32 in the file, `copy_` into channels-last parameters,
  shapes and sizes checked.

### A2. Applying a model (inference) and its speed

**How it works now:**

1. The filter's slow-layer thread, or the single video worker, holds the `APPLY` mutex.
2. If the trainer doesn't hold this model yet, it sends `load` with the model's 7.8 MB of bytes.
   This happens once per model, not per frame (`filter.rs:116-120`).
3. It sends `denoise`: one JSON line, then raw little-endian float32 pixels, over the trainer's
   stdin pipe. There is no text encoding and no temporary file.
4. The trainer's reader thread reads the whole message into a `Vec<u8>` (`proto.rs:66`).
5. The trainer's main loop:
   - converts the bytes to f32 (a copy) and checks they are all numbers
   - works out the mean and standard deviation (two f64 passes) and normalises (a copy)
   - `pass_pixels`, which empties the CUDA cache and asks cudaMemGetInfo and NVML for free memory
   - `network_output`:
     - reflect-pads on the processor to a multiple of 8 plus 64 px each side (a copy)
     - uploads once
     - cuts windows: the whole image if it fits in min(4 GB, 75 % of free memory − 2 frames) at
       about 1 kB/px (roughly 4 M px at depth 3); otherwise tiles with 64 px of context, up to
       1 M input pixels per batch
     - runs the forward pass in eval mode under `no_grad`, float32 with TF32 off, channels-last on
       CUDA
     - copies each window's middle into an output tensor on the card, then downloads once from a
       strided view
   - Average flips repeats all of `network_output` four times.
   - The DecoNoising blur runs on the card.
   - It de-normalises (a copy), converts to bytes (a copy), writes the reply and empties the cache
     again (`lib.rs:74`).
6. The viewer's reader thread converts the bytes to f32 (a copy) into an `Arc`. The waiting thread
   copies it again (`client.rs:256`) and passes it on.

**Where the time likely goes.** `docs/n2v_plan.md` gives 0.06-0.1 s at 1024² and about 1 s at 4096².

- The network does about 162 k multiply-adds per pixel: 47 k at full size, 51 k at 1/2, 51 k at
  1/4, 14 k at 1/8. That is about 0.32 MFLOP per pixel.
- At 1024² the padded window is 1152² (+27 %), about 0.43 TFLOP, plus roughly 9-10 GB of
  activation traffic (BatchNorm and LeakyReLU are separate passes over 32-96 channels at full size).
  The forward pass on the card is likely 30-50 ms.
- At 1024², the rest is:
  - processor copies and the pipe: about 10-20 ms
  - the allocator filling up again after each emptied cache: unmeasured, possibly 5-50 ms. cudaMalloc
    and cudaFree are slow under Windows' WDDM, and a cold forward pass makes 20-40 allocations of up
    to 170 MB each.
- At 4096², the forward pass (about 5.8 TFLOP) dominates at about 0.5-0.8 s; the processor copies
  add about 0.1-0.15 s.
- With no NVIDIA card (float32, all cores): a 1024² frame likely takes 0.5-1.5 s and a 4096² frame
  6-20 s.
- On a Mac's GPU (float32, about 6-7 TFLOPS on an M2 Pro): about 0.1-0.2 s at 1024². Unmeasured.

**A2.1 The allocator is emptied twice per denoise.** Speed, Read; size Possible.

- `free_memory` always calls `shim_empty_cache()` (`gpu.rs:113-114`).
- `denoise_cmd` calls it through `pass_pixels` (`denoise.rs:19-37`, `lib.rs:68`) and again at the
  end (`lib.rs:74`).
- Every frame of a video therefore starts with libtorch's cache empty. cudaFree also waits for the
  card. NVML is asked each time as well.

Fix:
- Work out `pass_pixels` once per (h, w) and model, and keep it.
- Empty the cache only before training, or after a few seconds with no commands (the main loop
  could use `recv_timeout`).

Measure first: time 20 frames of 1024² with and without.

**A2.2 Float32 with channels-last, and no bfloat16.** Speed, Possible.

- On CUDA, `cl` is on, so the weights are stored channels-last (`net.rs:99-105`). The input is
  turned to channels-last too (`denoise.rs:100`). The pass runs in float32 with TF32 off (`:92`).
- `PLANNING.md:197` set aside channels-last in float32 as 2-3x slower (in training, where
  BatchNorm's reductions are the slow part). In eval mode BatchNorm is pointwise, so the loss may
  be smaller, but cuDNN's float32 NHWC convolutions are usually slower than NCHW.
- The network was trained with bfloat16 activations, so bfloat16 inference only reproduces what it
  saw in training.

Options, measured against the present output:
- (a) A channels-first float32 copy of the weights for denoising: exact, keeps n2v_stem's numbers.
- (b) bfloat16 autocast with channels-last for live images: about 1.5-2x, and half the activation
  memory, so bigger whole-image passes.
- (c) bfloat16 for the filter too, as an option.

On data-centre cards (A100, H100), TF32 alone is several times faster than float32. On GeForce
cards TF32 gains little, so bfloat16 is where the gain is.

**A2.3 Video frames go one at a time.** Speed, Read.

- The single video worker (`video.rs:463-490`) sends a frame and waits for its reply. The card is
  idle while the next frame crosses the pipe and is prepared on the processor: about 15-30 % at
  1024².
- Request ids (A1.1) would let the worker keep two frames in flight, or send a small batch of
  frames in one `denoise`.

**A2.4 Average flips is four complete denoises.** Speed, Traced.

- `render` runs `network_output` four times (`denoise.rs:136-145`). Each time it flips on the
  processor, pads, uploads, downloads and flips back.
- Flipping on the card (`Tensor::flip`) after one upload, and sending the four flips as one batch
  when memory allows, removes three uploads and downloads and the processor work. That is perhaps
  20-30 % of the flips' time at 1024².

**A2.5 Copies on the processor.** Speed and memory, Traced.

- In the trainer, per denoise: `cmd.data` → `img` (`lib.rs:56`) → `z` (`:66`) → `padded`
  (`denoise.rs:86`) → the downloaded tensor → `out` → `y` (`lib.rs:72`) → `b`
  (`proto.rs:107-111`, per element).
- In the viewer: `floats` (`client.rs:386`), then `to_vec` (`client.rs:256`). The session's `State`
  also keeps the last image in memory until the next one (`client.rs:388`).
- That is about 7-9 full copies. At 16k² (1 GB per copy) the trainer needs about 6-7 GB of RAM for
  one image.

Fix:
- Normalise in place in the received buffer, and pad straight from it.
- Send the f32 slice with `bytemuck::cast_slice`.
- Return `Arc` data instead of `to_vec`, or `take()` the image out of the state.

**A2.6 BatchNorm and LeakyReLU when applying a model.** Speed, Possible.

- In eval mode each BatchNorm is a fixed scale and shift. It can be folded into the convolution
  before it: an exact rewrite, within rounding, done once per model load.
- `leaky_relu_` in place under `no_grad` saves one allocation and one pass per block.
- Together that removes about 4 of the roughly 9 full passes over the activations per block. Since
  the network is limited by memory traffic at 32-96 channels, perhaps 20-30 %.

**A2.7 Live images: no cost limit.** Speed, Read (estimates).

- A live image comes every `update_seconds` (default 1 s) of training (`train.rs:496-502`), whatever
  it costs.
- Up to 2048² it is the whole image (`n2v_ui.rs:26`). Above that it is the part on screen right of
  the split; at fit that is half the image (`n2v_ui.rs:393-409`).
- Estimated share of training time on the 4080S:
  - 1024²: about 7 %
  - 2048²: about 20-25 %
  - 4096² at fit: about 33 %
- On the processor a step takes several seconds, so a live image follows every step. At 1024² that
  is about 20-40 % of the time; at 2048² more than the training.
- The window then maps the dirty region through the colour table on its own thread: 8 M px at
  4096² at fit, perhaps 30-50 ms each second (`n2v_ui.rs:321-322`).

Fix:
- Make the interval at least 10 × the last live image's time.
- Above about 2 M px, at zoom below 1, denoise a centred window of screen size only.
- Use bfloat16 for live images (A2.2).

**A2.8 The filter uses its own trainer process.** Speed, Read.

- `APPLY` (`filter.rs:60`) is a second trainer. The first use of a model after Add as filter starts
  another program: libtorch, CUDA and cuDNN start-up, and a second CUDA context of about 0.3-0.5 GB
  of card memory, while the view's trainer is already running.
- Two N2V layers with different models in one stack make it load the models in turn on every frame
  (about 10-50 ms each, `filter.rs:116-120`).

Suggest: let the trainer hold several models by id, and have the filter use the view's trainer when
that one is idle.

**A2.9 Processor-only and Mac notes.** Speed and memory, Possible.

- `PASS_BYTES / 1024` gives 4 M px per pass on the processor and on a Mac (`denoise.rs:20`). At
  about 1 kB/px that is about 4 GB of activations, on top of the viewer. On a 16 GB laptop, or a Mac
  where memory is shared with the GPU, that may push into swap.
- Suggest: on the processor, size the pass from free RAM (as `browse_core::memory_room` does). On a
  Mac, take a share of the recommended GPU working set.
- Processor-only libtorch runs channels-first float32 (`cl` is off). That is right for oneDNN in
  most cases; worth one timing with channels-last on the processor.
- cuDNN autotuning was set aside (`PLANNING.md:198`, about 25 s to retune per shape). For long
  videos at one fixed size it might still pay; only with a measurement.

### A3. Training speed

**A3.1 One wait for the card per step, and copies on the main thread.** Speed, Read: about 3-8 %.

- `total.unwrap().double_value(&[])` (`train.rs:465`) waits for the card every step. With
  DecoNoising, the widths are read back too (`:466-469`).
- After that wait, the main thread makes the next step's tensors. `Tensor::from_slice` copies 4 MB,
  then `pin_memory` copies them again (`:434-438`). Only then are kernels launched, so the card
  idles meanwhile. The batch thread builds the batches, but only as `Vec`s.

Fix:
- Have the batch thread build pinned tensors directly.
- Read the loss one step late, or every 10 steps, while still checking for NaN before the step
  (A1.2).

**A3.2 `part_size` tries passes again on every Train and Continue.** Speed (minor), Read.

- About 16 trial passes and several cache empties (`train.rs:149-201`), perhaps 1-2 s, even when the
  same network, batch and crop were measured a minute before. Keep the result per
  (network, batch, crop) as `bpp` is kept.

**A3.3 A window redraw after every message.** Speed (minor), Traced.

- The reader calls `wake()` after every message (`client.rs:159`). The view's wake is
  `request_repaint` (`n2v_ui.rs:200`), so the whole window is redrawn about 23 times a second while
  training, even with the view closed.
- Each redraw also clones the whole `State` (`n2v_ui.rs:419`). That includes every loss (up to 200 k
  entries) and the loaded model's JSON, with its loss history.

Fix: wake only on `started`, `image`, `heldout`, `done`, `error` and `note`; the view already asks
for a redraw every 250 ms while training. Read what the panel needs through `with_state`.

**A3.4 Processor-only training competes with the viewer.** Speed, Possible.

- The trainer starts at normal priority with libtorch's default threads, one per physical core
  (`client.rs:104-125`).
- On Windows the CPU package uses Intel OpenMP (`libiomp5md.dll`), which spins for 200 ms after each
  parallel region by default.
- The viewer's own video and filter pools run beside it at background priority.

Suggest: start the child with `KMP_BLOCKTIME=0` (or `OMP_WAIT_POLICY=PASSIVE`), set
`TORCH_NUM_THREADS` to cores − 1, and use a lower priority (`BELOW_NORMAL_PRIORITY_CLASS` on
Windows, `nice` elsewhere).

The rest of the per-step work is fine:
- batch building runs on a second thread, two batches ahead, at a few ms per batch
- masking costs about 49 × 256 adds per crop
- the held-out loss is small at the default sizes

### A4. Messages, processes, libraries and the add-on

**A4.1 The add-on download can hang for ever.** Bug, Traced.

- `ureq::get(...).call()` (`addon.rs:227`) uses ureq 3.5.2's default settings. All timeouts are
  `None` (ureq `config.rs:1097-1110`), and nothing in `addon.rs` sets any.
- If the connection stalls (Wi-Fi drop, sleep, a router dropping the connection), `r.read` blocks
  for ever.
- Cancel is checked only between reads (`:236`), so the view stays on "Installing…" until the
  viewer is restarted.

Fix: an agent with `timeout_recv_body`, or `timeout_per_read` of about 60 s, and a connect timeout.

**A4.2 The add-on download's other gaps.** Tidy, Read.

- **No fixed SHA-256.** Only the size and the zip's own CRCs are checked. HTTPS protects the
  transfer, but a replaced file on the server would be installed. The URLs and sizes are already
  fixed in `packages()`, so a fixed hash per package is one more field.
- **No resume.** A 2.9 GB (Windows NVIDIA) or 3.9 GB (Linux NVIDIA) download that breaks off starts
  again from 0. A `Range:` request from the `.part` file's length would resume it.
- **Proxies.** ureq reads `HTTPS_PROXY` and `ALL_PROXY` from the environment (`config.rs:1073`),
  not Windows' own proxy or PAC setting. Behind a proxy set only in Windows' settings, the
  download fails with a plain connection error.
- **Leftover files.** If the viewer is closed during a download, `download.zip.part` (up to about
  3.9 GB) stays beside the viewer. Remove won't delete the folder either, as `remove_dir` fails
  while that file is there.
- **No free-space check.** The space needed is shown (`n2v_addon_ui.rs:251`) but not checked, so the
  failure comes 3 GB in.

**A4.3 Removing the add-on while the filter's trainer is busy.** Bug (minor), Read.

- `stop_trainers` calls `end_apply`, which uses `try_lock` (`filter.rs:63-69`). If the filter's
  trainer is in a denoise, it isn't stopped.
- `addon::remove` then fails partway through `remove_dir_all(lib)`: on Windows the libraries are in
  use. `addon.json` stays, so the add-on reads as installed with some libraries missing.

Fix: use a stop flag the filter's thread checks, or `lock()` with a short wait. Remove
`addon.json` first.

**A4.4 The trainer's log is thrown away.** Tidy, Traced.

- `stderr(Stdio::null())` (`client.rs:106`). When the trainer can't start (a missing
  `MSVCP140.dll`, a missing CUDA library) or crashes inside the card's libraries, the view shows
  only "The trainer stopped unexpectedly", and only if it was training (`client.rs:149-151`).
- The exit code is never read.

Fix: read the log on a thread into the last 50 lines or so, and add them and the exit status to the
error.

**A4.5 `torch_cuda.dll` and `libtorch_cuda.so` are loaded by name.** Bug (rare), Possible.

- `LoadLibraryW(L"torch_cuda.dll")` (`shim.cpp:83`) and `dlopen("libtorch_cuda.so")` search the
  whole library path.
- With the processor-only add-on installed, and another program's libtorch CUDA folder on the
  system PATH (or a system `libtorch_cuda.so` on Linux), the trainer loads another version's CUDA
  part into its own libtorch 2.9. That gives error 127 at best, a crash at worst.

Fix: pass the add-on's lib folder to the trainer (an argument or variable) and load from that full
path.

**A4.6 Trainers on exit.** Tidy, Read.

- `on_exit` (`main.rs:1116-1119`) doesn't stop the trainers.
- The view's session is dropped with the app: it sends quit, waits 500 ms, then kills.
- The filter's trainer (a static, never dropped) carries on until it sees its input close. If it is
  in a long denoise (seconds at 8k² with flips), it keeps the card busy after the window has gone.

Fix: call `stop_trainers()` in `on_exit`.

**A4.7 libtorch warnings from other threads aren't caught.** Tidy, Possible.

- `c10::WarningUtils::set_warning_handler` sets a per-thread handler (`shim.cpp:173`). Warnings
  raised on the autograd engine's own threads (the backward pass on CUDA) still go to libtorch's
  default handler, so "each warning once" doesn't hold for them. Only the log is affected.

**A4.8 `APPLY` and the state mutex use `lock().unwrap()`.** Tidy, Possible.

- A panic while either is held (`filter.rs:110`, `client.rs:143`) poisons it, and every later
  Noise2Void filter run panics, caught as "crashed", until restart.
- `lock().unwrap_or_else(|e| e.into_inner())` avoids that.

These checked out:
- The pipes can't deadlock: both sides read on their own threads, and the trainer's channel is
  unbounded.
- No console windows: `CREATE_NO_WINDOW` on the trainer and on nvidia-smi.
- Writing binary to stdout is fine on Windows (it is a pipe, not a console).
- No zombie processes: the Drop calls `try_wait`.
- No folder path from the builder: torch-sys's `-Wl,-rpath` goes to a compile-only step, so it
  isn't kept.
- PATH, LD_LIBRARY_PATH and DYLD_LIBRARY_PATH are put first in the child's environment.
- No model reload per frame.

### A5. The Noise2Void view

**A5.1 Images above 8192 px a side.** Bug, Read / Possible.

- `load_texture("n2v original", …)` and `"n2v live"` upload the whole frame (`n2v_ui.rs:306-325`).
- egui-wgpu creates the device with `max_texture_dimension_2d: 8192` (`setup.rs:272`). The app
  raises only `max_texture_array_layers` (`main.rs:1243`).
- For a 16k scan the card refuses the texture. The app's handler (`view.rs:614`) logs it and sets
  "GPU refused".
- egui then draws with an invalid texture every frame. Whether that blanks only the pictures or the
  whole frame needs Nick's eye (a screenshot).

Fix: shrink to `ctx.input(|i| i.max_texture_side)` for display (the original and the live image),
or draw in tiles as `view.rs` does.

**A5.2 Train sends every frame from the window's thread.** Speed and memory, Traced.

- `n2v_train` calls `session.train(...)` (`n2v_ui.rs:714`), which writes every frame's pixels into
  the pipe (`client.rs:223-224`) before returning. All frames of a 200 × 1024² series is 800 MB; a
  50 × 4096² video is 3.2 GB. That freezes the window for about 0.3 s to several seconds.
- In the trainer:
  - `cmd.data` stays alive for the whole run (the command is borrowed by `run`)
  - `all` is a second copy (`train.rs:263`)
  - the normalised frames are a third (`:281`)
  - so the peak is 3 copies, and 2 copies throughout training: 6-10 GB for the 3.2 GB video
- Fix: send from a thread, as Save and Load already do. In the trainer, normalise into one buffer
  and drop `cmd.data` (take it out of the `Cmd`).

**A5.3 Stale or hidden state in the view.** Tidy, Traced.

- `region_sent` from an earlier image can go out with a new image's Train (`n2v_ui.rs:705`). The
  trainer clamps it, and the right one follows within 300 ms; only a wasted first live image.
- The view's `Default` reads the presets file and the add-on pointer when the app starts
  (`n2v_ui.rs:92-93`). Fine, mentioned only because it is file reading at start-up.

---

## B. 4D-STEM window code (`app/src/fourd_ui.rs`)

**B1. Background results are taken in after the data has changed.** Bug, Traced.

`ImageJob`, `ComJob` and the totals job carry a `Weak<Held>` and drop a result for other data. These
three don't:

- `CompJob`: arrives at `:610-619` and sets `comps` and `source = Component(0)`.
- `GuessJob`: `:665-676` sets `ssb_prep`, the turn and the aberrations.
- `SsbJob`: `:691-702` sets `ssb`, `ssb_prep`, `ssb_key` and `source = Ssb`.

Nothing stops them when the held data changes:
- `forget_results` (`:374-394`, after centring or binning arrives at `:566` or `:583`)
- the rebuild switch (`:802-822`)
- the hot-pixel branch (`:548-556`)
- the cross change (`:1634-1639`)

Meanwhile:
- Rebuild from (`:1544`) is always enabled.
- The 4D filters menu checks only `prep_job` (`:1613`).

Effects:
- Tick Rebuild from 4, or Hot pixels, while SSB runs. The SSB of the old data is shown as the
  current one, and its first step is kept in `ssb_prep`. Every later SSB rerun ("settings changed
  since", `:713`) uses the old data's first step until something clears it again.
- Bin 2 × 2 while PCA runs: the old, unbinned components are installed. Rebuild then puts unbinned
  data back in `held` while the Bin filter says 2 × 2 (`applied` unchanged).

Fix: give these three jobs `held: Weak<Held>` plus the mask key, check them on arrival, and set the
stop flags of all running jobs in `forget_results` and the rebuild branch.

**B2. Switching Hot pixels off leaves stale first steps.** Bug, Traced.

- The branch at `:548-556` clears `prepared` (PCA/NMF's matrix) and `ssb_prep` only when Hot pixels
  is on and no hot mask exists yet for this binning.
- Switching it off clears nothing. The next PCA, NMF or SSB uses a matrix or first step made
  without the hot pixels, though the user has asked for them back. Detector images are right: their
  key includes `hot_on`.
- It also goes wrong the other way. If the matrix is rebuilt while hot is off (a Cross change), then
  Hot pixels is switched on again with the old mask kept, nothing is cleared, and the matrix lacks
  the hot mask.

Fix: keep the hot setting as it was last applied, and clear `prepared`, `ssb_prep` and `ssb_key`
whenever `hot` differs from it.

**B3. Stop on centring or binning does nothing.** Bug, Traced.

- The `stop` made at `:585` is stored in `prep_job` and shown with a Stop button (`:1652-1654`). It
  is never moved into the thread (`:589-605`), and `shifted` and `binned` take no stop.
- After Stop the job runs to the end, and its result is put in place (`:559-566`).
- Even if it did stop, `:575` would start it again on the next frame, since `(centre, bin)` still
  differs from `applied`.

Fix: pass a `Stop` into `descan`, `shifted` and `binned`. On Stop, put `centre` and `bin` back to
`applied`.

**B4. Matrix making can run twice or more at once.** Memory, Traced.

- `:629-631` starts `fourd_premake` whenever `prepared.is_none()` and the reads and jobs are done.
  It doesn't check `premaking`.
- `prepared` is cleared by Hot pixels (`:552`), Cross (`:1636`) and `forget_results` (`:382`).
- The old making can't stop (`Stop::never()`, `:964`) and holds its own copy of the cell and of the
  held data. So each switch starts another full `reduce::prepare` beside it.
- Each makes a full matrix (u16 or f32: the size of the data, or more) and puts it on the graphics
  card (`reduce.rs:623`). A few clicks on Cross can stack 2-4 of them, taking memory and card
  memory.

Fix: don't start while `premaking` is set. Better, give the making a stop flag and set it.

**B5. Changing Cross frees the matrix on the window's thread.** Speed, Traced.

- `f.prepared = None` (`:1636`) drops the cell where it is. If the making has finished (no other
  reference), freeing gigabytes and the card's buffers stalls the window. That is the reason
  `drop_later` exists, and it is used everywhere else (`:382`, `:552`).

Fix: `drop_later(f.prepared.take())`.

**B6. Leaving a 4D file doesn't stop its matrix making.** Memory: Traced (the work goes on) /
Possible (needless binning).

- `fourd_forget` (`:1043-1069`) stops reading, PCA, SSB, centring and Guess, but not `premaking`.
  That thread keeps the held data and makes a matrix for a file no longer shown, on the card too.
- The image, CoM and totals threads also keep their `Arc<Held>` until they finish.
- The next 4D file's reading starts on the same frame. `hold_file` asks `memory_room` for half the
  free memory (`:1758`) while the old data is still held, and while `drop_later` is still freeing
  it. So the new file can be binned on reading when it needn't be.

Fix: stop the making on forget. In `hold_file`, wait briefly for the old data's memory to come back,
or take its size into account.

**B7. Removing the last detector leaves its image.** Tidy, Traced.

- After × or a right-click removes the only detector (`:1302-1311`, `:1477-1486`), `region()` returns
  `None` and `fourd_step` returns at `:838` (or `:736` for CoM).
- The scan image stays as the removed detector's image, and `fourd_image_name` says "Sum"
  (`:1094-1096`).

Fix: show the summed counts (`totals`, or the base image) when no detector is left.

**B8. SSB runs twice when the turn was found automatically.** Speed (minor), Traced.

- With `turn = None`, the job's key has NaN bits for the turn (`:416`). Its result sets
  `turn = Some(t)` (`:695`). On the next frame `ssb_settings()` differs from `ssb_key`, so `:713`
  starts SSB step two again with the same settings: about 0.1 s of extra work each time.

Fix: record the key with the turn the job used.

**B9. Dropped jobs keep running.** Speed (minor), Read.

- Setting `image_job` or `com_job` to `None` on a data change (`:380-381`, `:811-812`) drops only the
  receiver. The thread runs to the end over the old held data.
- With CoM shown, toggling Rebuild or Hot pixels quickly runs several full `com::com` passes at once.

Fix: small stop flags in both.

These checked out:
- Detector images are made off the window's thread and checked against the held data and the
  detector.
- Dragging waits for the image being made instead of stacking new ones.
- Component pictures use the components' own pattern size, so stale components don't index out of
  range when drawn.
- `rebuilt(n)` is a low-rank `Held`, not a dense rebuild, so it is cheap on the window's thread.
- The pattern texture's key includes the held data and the look.

---

## Suggested order

1. A1.1 (request ids): the most visible wrong result, and the ids also make A2.3 possible.
2. B1-B3: stale 4D results.
3. A4.1: download timeouts.
4. Measure, then fix: A2.1 (keep the allocator warm) and A2.2 (float32 layout or bfloat16). These
   are likely the two largest inference gains.
5. A2.7 (live image cost) and A5.2 (Train off the window's thread).
6. The rest as convenient.
