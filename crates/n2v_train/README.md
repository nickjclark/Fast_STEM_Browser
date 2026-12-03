# n2v_train

The viewer's Noise2Void trainer: a separate program that trains, denoises, saves and loads models
with libtorch. The viewer starts it and talks to it over standard input and output; the messages
are below (Messages). Standard error is its log.

It is outside the main workspace, so the viewer builds without libtorch.

One program per platform runs with either of libtorch's packages: the NVIDIA one (CUDA 12.8) or
the CPU-only one. It links only libtorch's CPU part (`c10`, `torch_cpu`). At start-up it loads
libtorch's CUDA library (`torch_cuda.dll`, `libtorch_cuda.so`) if that is on its library path,
and uses the NVIDIA card if there is one; otherwise it runs on the processor. On a Mac it uses the
Mac's GPU when there is one.

## Build (Windows)

Built against the CPU-only libtorch 2.9.0 (`libtorch-win-shared-with-deps-2.9.0+cpu.zip` from
pytorch.org), here unzipped in `C:\STEM Viewer\libtorch\2.9.0-cpu\libtorch`. The CUDA package
(here `C:\STEM Viewer\libtorch\2.9.0-cu128\libtorch`) builds the same program; both have been
tried. Use your own folders, outside any synced folder. For a build to give to other people,
use `scripts/build_share.ps1` instead (`docs/windows_build.md`).

```
cd crates/n2v_train
set "LIBTORCH=C:\STEM Viewer\libtorch\2.9.0-cpu\libtorch"
set "CARGO_TARGET_DIR=C:\STEM Viewer\build"
cargo build --release
copy "C:\STEM Viewer\build\release\n2v_train.exe" "C:\STEM Viewer\n2v_train.exe"
```

`build.rs` compiles `src/shim.cpp` against libtorch's headers: bfloat16 autocast, TF32, GPU
memory, the card's name, one copy of each libtorch warning, and loading the CUDA library.
`dumpbin /dependents n2v_train.exe` should list `c10.dll` and `torch_cpu.dll` and no
`torch_cuda.dll`.

## Run

libtorch's `lib` folder must be on the library path: PATH on Windows, LD_LIBRARY_PATH on Linux,
DYLD_LIBRARY_PATH on a Mac. It prints `ready` and waits for commands. It trains and denoises in
bfloat16, channels-last, on an NVIDIA card from the RTX 30 series on and on a processor with
bfloat16 arithmetic (AVX-512 BF16 or ARM BF16); in float32 on older cards and other processors
(channels-last on the processor too). On a Mac's GPU it trains in bfloat16 with float32 weights and
denoises in float16 with BatchNorm folded into the convolutions (`net.rs`). `N2V_FLOAT32=1`
forces float32. The log says why
the CUDA library wasn't loaded when it wasn't.

On a Ryzen 9 9950X (32 threads; 4 threads in brackets), bfloat16 channels-last against float32
channels-first:
- a training step (batch 16, crop 256): 0.55 s (0.93 s) against 1.24 s (1.89 s);
- denoising 1024 x 1024: 0.24 s (0.34 s) against 0.54 s (0.81 s);
- the output differs by 0.33 at most and 0.015 typically on an image of mean 109.

On an RTX 5090, denoising in bfloat16 is twice as fast as float32: 1024 x 1024 in 18 ms against
38, 4096 x 4096 in 277 ms against 487.

The files it needs from the Windows `lib` folder (tried with only these present):

- CPU-only package: `c10.dll`, `torch_cpu.dll`, `libiomp5md.dll` (250 MB).
- CUDA package: those three and `torch_cuda.dll`, `c10_cuda.dll`, `cudart64_12.dll`,
  `cupti64_2025.1.1.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`, `cufft64_11.dll`,
  `cusolver64_11.dll`, `cusparse64_12.dll`, `nvJitLink_120_0.dll`, `cudnn64_9.dll`,
  `cudnn_graph64_9.dll`, `cudnn_ops64_9.dll`, `cudnn_cnn64_9.dll`,
  `cudnn_engines_precompiled64_9.dll`, `cudnn_engines_runtime_compiled64_9.dll`,
  `cudnn_heuristic64_9.dll`, `nvrtc64_120_0.dll`, `nvrtc-builtins64_128.dll` (3.6 GB of 4.2 GB).
  Without `cudnn_engines_runtime_compiled64_9.dll` and `nvrtc64_120_0.dll` training fails
  (cuDNN can't load its parts). It ran without `nvrtc-builtins64_128.dll` and
  `cudnn_heuristic64_9.dll` was not tried without; both are kept, as other cards may need them.
  `cudnn_adv64_9.dll` (270 MB) isn't needed.
- Both also need Microsoft's C++ runtime (`MSVCP140.dll`, `VCRUNTIME140.dll`,
  `VCRUNTIME140_1.dll`), which isn't in the package.

## Mac

Checked on an M4 Pro (24 GB). With libtorch 2.9.0 for macOS arm64 (`libtorch-macos-arm64-2.9.0.zip`) unzipped
somewhere outside Dropbox:

```
cd crates/n2v_train
export LIBTORCH="$HOME/Library/Caches/stem-viewer/libtorch"
export CARGO_TARGET_DIR="$HOME/Library/Caches/stem-viewer/build-share"
cargo build --release
DYLD_LIBRARY_PATH="$LIBTORCH/lib" "$CARGO_TARGET_DIR/release/n2v_train" < /dev/null
LIBTORCH="$LIBTORCH" python3 check/drive.py "$CARGO_TARGET_DIR/release/n2v_train" /tmp/n2v_check
```

The third line should print a `ready` line with `"gpu": "mps"` and the chip's name. It uses the
GPU (MPS) without channels-last (6 % slower there) and never splits the batch (there is no
free-memory reading). Training runs in bfloat16 with float32 master weights; libtorch 2.9's
BatchNorm on MPS fails on a 16-bit input with float32 statistics, so `net.rs` does training-mode
BatchNorm itself (checked against batch_norm: the same output, the statistics within 1.2e-7).
Denoising runs in float16 with BatchNorm folded in, and a pass that overflows float16 is done
again in float32. The weights are cast in one go: each small cast on MPS waits about 0.3 ms.

On the M4 Pro (`n2v_speed.py`, in a testing folder kept outside the project):

| | float32 | bfloat16 training, float16 denoising |
|---|---|---|
| A training step (batch 16, crop 256) | 262 ms | 212 ms |
| Denoise 1024², 4096² | 101 ms, 1,588 ms | 77 ms, 1,203 ms |
| Denoise 1024², Average flips | 386 ms | 287 ms |

Denoising changes by at most 0.033 on an image averaging 109 (spread 11.8), typically 0.002;
after 300 steps the held-out loss was 0.922 against 0.927 in float32 (the held-out loss itself is
always worked out in float32). Tried and set aside: channels-last (slower), float16 training
(slower than bfloat16, and needs loss scaling), bfloat16 denoising (as fast, 8 times less
accurate), Average flips as one batch (no faster: the GPU is busy with the convolutions). Things to watch for: the shim compiling with clang, libraries not found at start
(DYLD_LIBRARY_PATH is ignored by programs started through a protected one such as `/bin/sh`, or
when the program is signed with the hardened runtime), and training ops libtorch hasn't got on
the Mac's GPU (an `error` naming the op). drive.py needs numpy.

## Linux

Checked on Ubuntu with the CPU-only package, on the processor: everything below, and the
viewer's test of the real trainer (`crates/engine/tests/n2v.rs`, with `STEM_N2V_TRAINER` naming
the program and `--ignored`). With the NVIDIA add-on, training on the card works too.

Build it with `scripts/build_linux.sh` and `LIBTORCH` set (`docs/linux_build.md`), which also
removes this computer's folder paths from the C++ part; a plain `cargo build` leaves libtorch's
folder in the program's error messages. With libtorch 2.9.0 for Linux unzipped outside Dropbox
(the CPU-only `libtorch-shared-with-deps-2.9.0+cpu.zip` to build; either package to run):

```
readelf -d "<folder>/n2v_train" | grep NEEDED
LD_LIBRARY_PATH="$LIBTORCH/lib" "<folder>/n2v_train" < /dev/null
```

`readelf` should list `libc10.so` and `libtorch_cpu.so` and no `libtorch_cuda.so`. With the CUDA
package's `lib` on LD_LIBRARY_PATH and NVIDIA's driver installed, `ready` should say
`"gpu": "cuda"` and the card's name. Where Rust is installed in a folder of its own
(`docs/linux_build.md`), `cargo test` also needs `CARGO_HOME`, `RUSTUP_HOME` and
`CARGO_TARGET_DIR` set. drive.py needs a Python with numpy.

## Messages

One line of JSON per message over the program's standard input and output. A message that
carries pixels has `"bytes": n`, and n bytes of little-endian float32 follow straight after its
line. Standard error is for the program's own log.

Viewer to trainer, `{"cmd": …}`:

- `train`: `settings` (below), `frames`: `[{"h","w","nm"}]` (nm: pixel size, or null), `show`:
  which frame the live image is of, `region`: `[x0, y0, w, h]` of it to update, or null for the
  whole frame, `from`: `"none"` | `"current"` (the weights it has) | `"model"` (the last loaded
  model). Then the pixels of all frames, one after another.
- `region`: `{"region": [x0, y0, w, h] | null, "show": n}`: the part of the live image to update
  from now, and (`show`, optional) the frame of those trained on that it is of. A new frame is
  sent at once.
- `stop`: end training now; it still sends the final whole image.
- `denoise`: `{"h","w","nm"}` plus pixels: denoise one image with the current weights, reply
  `image` with `final: true`. Optional `output` and `average_flips` override the settings for
  that call. Works straight after `load`. An `id` (a number) comes back on the reply `image`, or
  on the `error`, so a late reply to a request the viewer gave up on (it moved to the next frame)
  is never taken as the answer to the next one.
- `cancel`: `{"id"}`: stop the denoise with that `id`, between passes of the network; the reply is
  `{"msg":"stopped","id"}` instead of `image`, and the program stays ready with its model. Read
  while a denoise runs; a `cancel` for a request already answered does nothing.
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
- `image`: `step`, `final`, `show` (the frame it is of, when training), `region` ([x0, y0, w, h]
  of the frame), plus that region's pixels.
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
  carry their request's `id`; 3: `cancel`). The viewer refuses a trainer whose `protocol` isn't its own, with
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

- `cargo test --release` (LIBTORCH set, its `lib` on the library path): the structN2V mask and
  the DecoNoising blur against n2v_stem's values in `check/ref/`. `check/make_reference.py` makes
  those again (needs torch and `../n2v_options`).
- `python check/drive.py [program] [scratch folder]`: drives the program as the viewer does and
  checks training, Stop, Continue, live images and regions, save and load (file and bytes),
  denoise, DecoNoising, several frames and errors. LIBTORCH says which libtorch's `lib` to use.
  About 15 s on the card; without a GPU it uses batch 4 and crop 128, about 40 s.
