# Noise2Void in the viewer: plan

Built 27 Nov: the view, the filter and the trainer (`crates/n2v_train`). Background,
measurements and the choice of libtorch are in `PLANNING.md` ("Experiment 1 results", "Noise2Void and GPU"); the test program it grows from is
`experiments/n2v_tch`. Points marked **Guess** are best guesses for Nick to confirm or change.

## Nick's answers (27 Nov)

- Quick (lr 1e-3, 500 steps) is a preset. Every preset setting can be changed.
- Steps is the most a run takes; Stop ends it early.
- Live image about once a second; above 2048² only the part on screen until the end: yes.
- DecoNoising on whichever channel is shown. Separate presets for structN2V 5, DecoNoising and
  the two combined. Presets can be saved.
- Old n2v_stem `.pt` models aren't needed.
- Series and videos: train on the current frame, or on several frames: both on offer.
- Training gets its own view. Applying a model is a filter layer.

## What the user sees

- **The Noise2Void view** (Filters › Denoise › Noise2Void…) takes over the image area, with:
  - The image, split down the middle between the original and the live denoised result (a drag
    moves the split, as in the comparison views), with the usual zoom and pan.
  - A panel on the right:
    - Preset, with Save preset…
    - Steps, Struct length, DecoNoising (on/off), Output (Denoised or Deconvolved, with
      DecoNoising)
    - More: Learning rate, Batch, Crop, Seed, Hold out, DecoNoising base and target width,
      Learn widths, Widths learning rate, Average flips
    - Frames, for series and videos: This frame, All frames, or a range
    - **Train** / **Stop** / **Continue**, with the progress bar and
      `340/1000 · 28 s left`; before Train, `About …`: how long it should take, from earlier runs
      on this computer (`n2v_times.json`)
    - The loss plot: training loss each step, held-out loss each 100 steps
    - **Save model…**, **Load model…**
    - **Use as filter**, plus a line saying which card it runs on, or why it can't run.
  - **Guess:** in the main window, not a separate window. A separate window is a later
    option if this one is cramped. The settings bar and measurements panel under the image are
    hidden while it is open (Nick, 27 Nov: "doesn't need a bottom bar"). Set aside for now (reason not recorded):
    moving the whole panel into a bar under the image instead, which Nick offered as the other
    choice.
- **The Noise2Void filter** (added by Use as filter, or from the menu with Load model…) applies a
  model to the image in the usual filter stack. It is a slow layer, so it has Run on frame N and
  Run on all frames, and its result can be saved like any other.
- **The add-on** (libtorch's libraries) is offered the first time the view opens: downloaded, or
  **Install from a file…** for a computer without internet. Without it the view says
  `Needs the Noise2Void add-on`; without the trainer program,
  `The Noise2Void trainer (n2v_train.exe) is missing from the viewer's folder`.

## Presets

All start from the n2v_stem settings (`../n2v_options/src/n2v_stem/presets/`): U-Net depth 3,
32 channels, first kernel 5; masking grid 24 + jitter 8, void box 16; batch 16, crop 256, flips,
10 % held out, seed 0; cosine learning rate to 0.

| Preset | Steps | Learning rate | Struct length | DecoNoising |
|---|---|---|---|---|
| Quick | 500 | 1e-3 | 1 | off |
| Noise2Void | 1000 | 1e-4 | 1 | off |
| structN2V 5 | 1000 | 1e-4 | 5 | off |
| DecoNoising | 1000 | 1e-4 | 1 | on |
| structN2V 5 + DecoNoising | 1000 | 1e-4 | 5 | on |

- DecoNoising: base 0.08 nm, target 0.025 nm, widths learned at lr 0.01. It needs a pixel size:
  on an uncalibrated image those presets say `Needs a pixel size`.
- Changing a setting shows the preset as **Custom**. **Save preset…** asks for a name and keeps
  it in the viewer's settings folder (`n2v_presets.json`), as the user asked for it.
- **Guess:** with DecoNoising the view shows Denoised (the network output blurred back, n2v_stem's
  `denoised`); Output gives Deconvolved instead.

## Live view

- A training step takes 43 ms; denoising 1024² takes 0.06-0.1 s, 4096² about 1 s (RTX 4080
  SUPER). On an RTX 5090 (28 Nov): a step 27.5 ms; denoising in bfloat16 1024² 18 ms and 4096²
  277 ms, in float32 (older cards, or `N2V_FLOAT32=1`) 512² 12 ms, 1024² 38 ms, 2048² 125 ms,
  4096² 487 ms, 1024² with Average flips 118 ms. On a Ryzen 9 9950X's processor (32 threads,
  bfloat16): a step 0.55 s, denoising 1024² 0.24 s (`crates/n2v_train/README.md`). The image
  updates about once a second. Up to 2048² the whole image is denoised each time; larger images
  update only the part on screen (plus 64 px of context), and the whole image when training
  ends or stops.
- **Guess:** Continue runs a further Steps from the current weights with a fresh schedule.

## Models

- Nothing is saved unless the user asks.
- **Save model…** writes one `.safetensors` file: the weights, and in its header (`__metadata__`,
  key `n2v`, a JSON string) the settings, the steps done, the loss history, the DecoNoising widths,
  the pixel size, the source file's name and the viewer's version. Python's `safetensors` package
  reads it too.
- **Load model…** reads one. Train then trains on from it, and Use as filter applies it as it is.
  It checks that the network matches and warns if the pixel size differs by more than 10 %.

## How it is built

- **`n2v_train`**, a separate program (`crates/n2v_train`, outside the main workspace) does the
  work: training, denoising, saving and loading models. Only it uses libtorch, so the viewer
  stays small, builds without libtorch, and isn't brought down by a crash on the card. Stop can
  always end the program, which frees the card's memory at once.
- It sits next to the viewer (`C:\STEM Viewer\n2v_train.exe`). The viewer starts it with no
  window and puts the Noise2Void add-on's `lib` folder first on its library path (PATH,
  LD_LIBRARY_PATH or DYLD_LIBRARY_PATH); for development, a `libtorch` folder next to the trainer
  does instead.
- One trainer per platform runs with either libtorch package on its library path (PATH,
  LD_LIBRARY_PATH, DYLD_LIBRARY_PATH): on Windows and Linux the NVIDIA one (CUDA 12.8) or the
  CPU-only one, on a Mac the macOS arm64 one. It links only libtorch's CPU part and loads the
  CUDA library at start-up when it is there. Training and denoising run in bfloat16 on an NVIDIA
  card from the RTX 30 series on, and on a processor with bfloat16 arithmetic (AVX-512 BF16:
  Zen 4 and later, recent Intel Xeons; ARM BF16: Apple M2 and later); in float32 on older cards
  and other processors. On a Mac's GPU, training in bfloat16 and denoising in float16 with
  BatchNorm folded in (`crates/n2v_train/README.md`, "Mac"). `N2V_FLOAT32=1` forces float32. On the processor the network is
  stored channels-last, which is a quarter faster even in float32. Which files of each package it
  needs:
  `crates/n2v_train/README.md`.
- Inside the viewer: `crates/engine/src/n2v/` holds the client (starts the program, sends
  commands, collects its messages), the presets, and the Noise2Void filter. The view is
  `app/src/n2v_ui.rs`.

### Messages

One line of JSON per message over the program's standard input and output. A message that
carries pixels has `"bytes": n`, and n bytes of little-endian float32 follow straight after its
line. Standard error is for the program's own log.

Viewer to trainer, `{"cmd": …}`:

- `train`: `settings` (below), `frames`: `[{"h","w","nm"}]` (nm: pixel size, or null), `show`:
  which frame the live image is of, `region`: `[x0, y0, w, h]` of it to update, or null for the
  whole frame, `from`: `"none"` | `"current"` (the weights it has) | `"model"` (the last loaded
  model). Then the pixels of all frames, one after another.
- `region`: `{"region": [x0, y0, w, h] | null}`: the part of the live image to update from now.
- `stop`: end training now; it still sends the final whole image.
- `denoise`: `{"h","w","nm"}` plus pixels: denoise one image with the current weights, reply
  `image` with `final: true`. Optional `output` and `average_flips` override the settings for
  that call. Works straight after `load`. An `id` (a number) comes back on the reply `image`, or
  on the `error`, so a late reply to a request the viewer gave up on (it moved to the next frame)
  is never taken as the answer to the next one.
- `save`: `{"path"}` → `saved`. With `"path": null` no file is written: the reply
  `{"msg":"saved","path":null,"bytes":n}` carries the file's bytes instead.
- `load`: `{"path"}` → `model`. With `"path": null, "bytes": n` the file's bytes follow the line.
  The viewer hands a trained model to the filter this way, without writing a file.
- `quit`.

Trainer to viewer, `{"msg": …}`:

- `ready`: `device` (e.g. "NVIDIA GeForce RTX 4080 SUPER", "Apple M2 Pro GPU" or "CPU"),
  `gpu` (`"cuda"`, `"mps"` for a Mac's GPU, or `"none"`), `precision` (`"bfloat16"` or
  `"float32"`, as above), `free_gb` (CUDA only, else null).
- `started`: `steps`, `part` (crops per pass), `held_out` (true if there's a held-out loss).
- `step`: `step`, `loss`, `lr`, `ms`.
- `heldout`: `step`, `loss`, `widths` ([fast scan, across] in nm, or null).
- `image`: `step`, `final`, `region` ([x0, y0, w, h] of the frame), plus that region's pixels.
- `done`: `steps` (done), `stopped` (true if Stop ended it).
- `saved`: `path`. `model`: `meta` (the header's JSON).
- `note`: `text` (for example `GPU memory short: training in parts of 8`).
- `error`: `text`. The program carries on where it can.

Settings (all given every time):
`{"depth":3, "first_channels":32, "first_kernel":5, "spacing":24, "jitter":8, "void":16,
"struct_length":1, "steps":1000, "batch":16, "crop":256, "lr":1e-4, "lr_final":0, "flips":true,
"holdout":0.1, "eval_every":100, "seed":0, "deco":false, "base_nm":0.08, "target_nm":0.025,
"learn_widths":true, "widths_lr":0.01, "output":"denoised", "average_flips":false,
"update_seconds":1.0}`

Each frame is normalised by the mean and standard deviation of all training frames together
(as an n2v_stem stack); images given to `denoise` by their own. Output comes back in the input's
units.

How the trainer (`crates/n2v_train`) fills in the details:

- `ready` also has `version`, and `protocol`, the version of these messages (2: denoise replies
  carry their request's `id`). The viewer refuses a trainer whose `protocol` isn't its own, with
  a message, rather than waiting for replies it would never take. `train` may also carry `source` (the file's name) and `version`
  (the viewer's); they go into the model file, and a run without them keeps the earlier ones.
- `load` also makes the model the current weights, so `denoise`, `save` and `from: "current"`
  use it straight away; `from: "model"` always starts from the file as loaded.
- While training, `stop`, `region` and `quit` act at the next step (`quit` ends training as Stop
  does, then the program). Other commands wait until training has ended.
- The held-out loss is also sent at step 0 and at the last step. Live images start
  `update_seconds` after the start; `average_flips` applies to the final image only.
- `image` `step`: the step of this run (training), or the model's steps done (`denoise`).
- A failure after `started` sends `error` and then `done` with `stopped: true`, so a run always
  ends with `done`; before `started`, only `error`.
- Each frame's training rows (its height less the held-out rows, at least 72 at the default
  masking) must be at least the crop, else `error`. A 256-row image needs a smaller crop or
  `holdout` 0.
- The file's `n2v` JSON: `settings`, `steps_done`, `loss` (`[step, loss]` every 10th step),
  `heldout` (`[step, loss]`), `widths`, `nm`, `mean`, `scale`, `source`, `version`,
  `precision`, `device`, `parameters`, `trainer`.

## Checks

All with tiny images and few steps (a minute at most per test):

- Masking: with the same blind pixels, the struct mask gives n2v_stem's `masking.mask` values.
- DecoNoising blur: n2v_stem's blur on a fixed input, to 1e-5.
- The trainer on its own: a 50-step run on a 256² crop; the loss falls, the result is finite;
  Stop, Continue, Save, Load and denoise behave as above.
- The viewer's client against a stand-in trainer (a small test program speaking the same
  messages), so the viewer's tests need neither libtorch nor a card.
- Same image and settings as n2v_stem for 200 steps: losses in the same range.

Results (27 Nov, RTX 4080 SUPER):

- Masking (struct length 1 and 5) against n2v_stem's `masking.mask` with the same blind pixels:
  largest difference 2.8e-9. Blur against n2v_stem's at radius 6 and 30: no difference.
- The trainer driven over its messages (`crates/n2v_train/check/drive.py`, 43 checks, 13 s): a
  50-step run on a noisy 512² lattice took the error against the clean image from 30.0 to 4.2;
  Stop, Continue, save and load (file and bytes, then denoise: no difference), DecoNoising
  (widths learnt from 0.076 to 0.046 nm), Average flips, two frames of different sizes, and the
  CPU when no card is found.
- A step at the defaults (crop 256, batch 16, bfloat16): 42.5 ms, as in the test program.
- The viewer's client (`crates/engine/tests/n2v.rs`): five tests against a stand-in trainer, and
  one with the real trainer (run with `STEM_N2V_TRAINER` set and `--ignored`): 80 steps took
  the error from 11.5 to 3.1 in 3 s, and the model handed to a second trainer as bytes gave the
  same image exactly.
- Not done yet: the 200-step comparison with n2v_stem on the same real image.

## Later

- Mac (MPS): built and run on an M4 Pro, 29 Nov 2026 (`crates/n2v_train/README.md`, "Mac"). The
  Ubuntu PC is done (27 Nov 2026, in `TODO.md`): the trainer checked on the processor, and
  training on the NVIDIA card works.
- BatchNorm folded into the convolutions for denoising on CUDA and the processor too (10 % in
  float32 on the Mac, the output the same to 5e-5): not timed there yet.
- Struct length Auto: measure the noise correlation along the scan line from the power
  spectrum above 0.3 cycles per pixel (`../n2v_options/notes/docs/options.md`, "Noise
  correlation in the data") and take the shortest odd length covering lags with correlation
  above 0.1 (a cut-off to try on real images).
- Why splitting a batch hurts quality.
- Training on several channels together (HAADF with BF), as n2v_stem does.
- Starting from the model of the other channel of the same scan.
