# Building on Windows

For a Mac, see [mac_build.md](mac_build.md); for Linux (Ubuntu), [linux_build.md](linux_build.md).
How to use the viewer, and its command-line options, are in [viewer.md](viewer.md).

## Set up, once

1. Visual Studio Build Tools (free, from Microsoft), with the "Desktop development with C++"
   workload. Rust uses its linker, and the Noise2Void trainer its C++ compiler.
2. Rust, from https://rustup.rs (the default choices).

## Building

Keep the build folder outside the project when the project is in a synced folder (Dropbox,
OneDrive): set the user environment variable `CARGO_TARGET_DIR`, for example to
`C:\STEM Viewer\build`. In a Command Prompt, from the project folder:

```
set RUSTFLAGS=-C target-feature=+crt-static
cargo build --release
"%CARGO_TARGET_DIR%\release\fast_stem_browser.exe" "D:\some folder of images"
```

The folder at the end is optional: it is where the viewer starts.

`RUSTFLAGS` builds Microsoft's C runtime into the program. The result, `fast_stem_browser.exe`
(about 27 MB), needs only DLLs that come with Windows.

On Windows the release build opens no command window. Started from a terminal, it prints its
messages there (`--help`, `--version`, `--verbose`). PowerShell doesn't wait for a windowed program,
so scripts that use the dev build's test options (`--bench`, `--screenshot`...; see "The dev build"
in `CONTRIBUTING.md`) need `Start-Process -Wait`.

## MP4 export (x264)

MP4s are made by x264, which is built into the program, so people who use it install nothing.
It is in builds with `--features mp4` (the scripts in `scripts/` always use it); without it the
program builds without x264 and offers only GIF and PNG frames.

x264 comes ready-built from [vcpkg](https://vcpkg.io), as a static library. Once, in a Command
Prompt, in a folder whose path has **no spaces** (x264's build stops on them) or through a drive
letter for it (`subst S: "C:\STEM Viewer"`, then `S:` and `subst S: /D` afterwards):

```
git clone https://github.com/microsoft/vcpkg
vcpkg\bootstrap-vcpkg.bat -disableMetrics
vcpkg\vcpkg install x264:x64-windows-static x264:x64-windows-static-md --binarysource=clear
```

The first is for builds with the C runtime built in (`+crt-static`, as above and in
`build_share.ps1`), the second for builds without it (`cargo test`, say). Then set `VCPKG_ROOT` to
the vcpkg folder (or `X264_DIR` to a folder with `include\x264.h` and `lib\libx264.lib`), and:

```
cargo build --release -p fsb_app --features mp4
```

`--binarysource=clear` keeps vcpkg from saving copies of what it builds in the user's AppData.
After installing, vcpkg's `downloads` and `buildtrees` folders (about 3 GB) can be deleted.
`scripts/build_share.ps1` uses `C:\STEM Viewer\vcpkg` when neither variable is set.

## Sharing a build

Rust stores source file paths in the program for its error messages, so a normal build contains
the Windows user name. Anything shared must be built with `scripts/build_share.ps1`. In
PowerShell, from the project folder:

```
.\scripts\build_share.ps1
```

It removes those paths and stops with an error if one of those folders, or the user name as a
folder name, is still there. The programs go in `build-share\release`, beside the folder named by
`CARGO_TARGET_DIR` (`C:\STEM Viewer\build-share\release` when that isn't set), apart from
everyday builds.

It also builds the Noise2Void trainer (`n2v_train.exe`) when `LIBTORCH` names an unzipped
libtorch 2.9.0 (see `crates/n2v_train/README.md`), and puts Microsoft's C++ runtime beside it.
With `LIBTORCH` unset it looks in `C:\STEM Viewer\libtorch\2.9.0-cu128\libtorch`; with no
libtorch there, the trainer is left out with a warning.

CMasher is under the BSD 3-Clause licence, which is compatible with this project's GPL-3, and x264
under the GPL 2 or later. Their notices and matplotlib's are in `THIRD_PARTY_NOTICES.md`. **Put that file next to the program in any copy
that is passed on.** `scripts/build_share.ps1` doesn't copy it.
`python scripts/third_party.py <folder>\THIRD_PARTY_NOTICES.md` writes it with every Rust
library's licence added, as in the release downloads.

Managed university PCs may block the unsigned program.
