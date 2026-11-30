# Building and testing on a Mac (Apple silicon)

## Before starting

- The build folder stays outside the project (which may be in a synced folder). The script
  below uses `~/Library/Caches/stem-viewer`.

## Set up, once

```
xcode-select --install
```

Let that installer finish, then:

```
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

For MP4 export, x264 from [Homebrew](https://brew.sh):

```
brew install x264
```

The build finds it with `brew --prefix x264` (or pkg-config, or `X264_DIR`) and builds its
static library (`libx264.a`) into the program, so the app needs nothing else on other Macs. Without
x264 the script stops with a message saying how to get it; `cargo build --release -p fsb_app`
without `--features mp4` builds the program without MP4.

## Build

From the project folder:

```
bash scripts/build_mac.sh
```

The first build takes a few minutes. It makes `Fast STEM Browser.app` in
`~/Library/Caches/stem-viewer/apps` and shows it in Finder. It removes this Mac's folder paths from
the program (and from the Noise2Void trainer, below), and stops with an error if one of those
folders, or the user name as a folder name, is still in either.

## What to check

Start with a folder that is fully stored on the Mac.

1. **Launch:** does it open within a few seconds on the first run?
2. **Open Folder and Open File:** the Finder dialogs appear, and the folder loads.
3. **Navigation:** Back, Forward, Up, the path, double-clicking subfolders, drag and drop.
4. **Keys:** Cmd+O, Cmd+S, Cmd+L, Option+arrows, Delete to go back, and the arrow keys, both while
   browsing and with a filter selected. Cmd-click and Shift-click on the filter rows.
5. **Images:** DM3, DM4 and EMD files, colour maps, contrast, pan and zoom.
6. **Filters:** add a filter and drag its slider. Try Patch-PCA.
7. **Videos:** Up and Down through a stack with no filter selected, and the frame slider with one.
8. **Saving:** Save as `.hspy`, export a PNG, Copy all panels from the image's right-click menu.
9. **4D-STEM:** open a MIB or HDF5 scan, PCA and NMF, SSB and Guess. The graphics share the
   Mac's memory, so they get a copy of the data only when it fits in what is free; otherwise the
   result names "processor", which is as fast on Apple silicon. On a 24 GB Mac holding a 17 GB
   scan (binned 4 x 4), it is always the processor: PCA about 0.5 to 1 s, NMF 1 to 2.4 s.
10. **Dropbox online-only files:** only after the rest works. They should show a cloud mark and
    must not start downloading. The viewer reads the file system's "dataless" flag, which Dropbox
    (under `~/Library/CloudStorage`) sets on files kept online only and clears once they are
    downloaded.
11. **Nothing saved:** with both options in File > Settings off, the viewer should leave nothing in
    `~/Library/Application Support/Fast STEM Browser` or `~/Library/Caches/Fast STEM Browser`.

## The Noise2Void trainer

Unzip libtorch 2.9.0 for macOS arm64
(`libtorch-macos-arm64-2.9.0.zip` from pytorch.org) into `~/Library/Caches/stem-viewer`, then:

```
cd crates/n2v_train
export LIBTORCH="$HOME/Library/Caches/stem-viewer/libtorch"
export CARGO_TARGET_DIR="$HOME/Library/Caches/stem-viewer/build-share"
cargo build --release
```

The program is `build-share/release/n2v_train`. It runs with libtorch's `lib` folder on
DYLD_LIBRARY_PATH and uses the Mac's GPU. Checks: `crates/n2v_train/README.md` ("Mac").

`scripts/build_mac.sh` builds it too, and puts it in the app beside the viewer, when `LIBTORCH`
is set as above. Use the script for a build to share: a plain `cargo build` leaves libtorch's
folder, and so the user name, in the trainer's error messages. Users then get libtorch's
libraries from the viewer (Noise2Void's add-on, 72 MB), which puts them in a `Noise2Void add-on`
folder beside the app.

## Sharing a Mac build

The app isn't signed by a registered developer. Someone else opening it will get an "unidentified
developer" warning, which they can normally clear under System Settings > Privacy & Security >
Open Anyway.
