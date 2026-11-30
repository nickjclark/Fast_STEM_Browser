# n2v_train

The viewer's Noise2Void trainer: a separate program that trains, denoises, saves and loads models
with libtorch. The viewer starts it and talks to it over standard input and output; the messages
are in `docs/n2v_plan.md` ("Messages"). Standard error is its log.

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

## Checks

- `cargo test --release` (LIBTORCH set, its `lib` on the library path): the structN2V mask and
  the DecoNoising blur against n2v_stem's values in `check/ref/`. `check/make_reference.py` makes
  those again (needs torch and `../n2v_options`).
- `python check/drive.py [program] [scratch folder]`: drives the program as the viewer does and
  checks training, Stop, Continue, live images and regions, save and load (file and bytes),
  denoise, DecoNoising, several frames and errors. LIBTORCH says which libtorch's `lib` to use.
  About 15 s on the card; without a GPU it uses batch 4 and crop 128, about 40 s.
