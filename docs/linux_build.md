# Linux (Ubuntu): installing, building and testing

## Installing a release

Each release has a package for Ubuntu 22.04 or newer, `fast-stem-browser_<version>_amd64.deb`.
Download it, then:

```
sudo apt install ./fast-stem-browser_*.deb
```

That installs the program for everyone on the computer: it appears in the app menu as Fast STEM
Browser, and `fast_stem_browser` starts it from any terminal. A newer package installs over it the
same way; anyone using the program at the time keeps the old one until they close it. To remove
it: `sudo apt remove fast-stem-browser`.

A computer that had the program from the old install script (before the package): remove that
first, keeping a shared Noise2Void add-on if there is one:

```
sudo mv "/opt/stem-viewer/Noise2Void add-on" /opt/ 2>/dev/null
sudo rm -r /opt/stem-viewer /usr/local/bin/stem_browser /usr/local/share/applications/stem-viewer.desktop
```

After installing the package, `sudo mv "/opt/Noise2Void add-on" /opt/fast-stem-browser/` puts the
add-on back for everyone (see The Noise2Void trainer, below).

The program saves nothing by default. If someone turns on either option in File > Settings, the
files go in their own home folder (`~/.config/fast-stem-browser`, `~/.cache/fast-stem-browser`)
unless they choose another folder there.

The rest of this page is for building it yourself.

Tested on Ubuntu 26.04 with Rust 1.100.

## Before starting

- The build folder stays outside the project (which may be in a synced folder). The script
  below uses `~/STEM Viewer`, which also holds the program, or a folder you give it.
- Where the home folder is on a shared server, give the script a folder on the computer's own
  disk instead, and install Rust there too (below).

## Set up, once

```
sudo apt install build-essential curl pkg-config libx264-dev
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

Where the home folder is on a server, install Rust into a folder of its
own instead, leaving the home folder alone:

```
export RUSTUP_HOME="<folder>/rust/rustup" CARGO_HOME="<folder>/rust/cargo"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
```

The build script finds Rust there by itself.

`libx264-dev` is x264, for MP4 export. The build finds it with pkg-config (or `X264_DIR`) and
builds its static library (`libx264.a`) into the program, so the program and the package need no
x264 package where they are installed. (Ubuntu's shared x264 changes name with each release,
`libx264-163` on 22.04 and `libx264-164` on 24.04, so a program linked to it would only start on
the release it was built on.) `cargo build --release -p fsb_app` without `--features mp4` builds
the program without MP4, and without x264.

Nothing else is needed to build. The window's libraries (X11 or Wayland, keyboard maps) and
the graphics driver are loaded when the program starts, and an Ubuntu desktop has them. On a
minimal install, or if the window doesn't open:

```
sudo apt install libxkbcommon-x11-0 libwayland-client0 libx11-6 libxcursor1 libxrandr2 libxi6 libvulkan1 mesa-vulkan-drivers
```

An NVIDIA card needs NVIDIA's own driver (Ubuntu's "Additional Drivers"), which brings its
Vulkan support with it; the open Nouveau driver can't do the 4D-STEM sums. File dialogs use
the desktop's portal (`xdg-desktop-portal`, part of a normal Ubuntu desktop).

## Build

Make the folder first (the script stops if it isn't there), then, from the project folder:

```
mkdir -p "$HOME/STEM Viewer"
bash scripts/build_linux.sh
bash scripts/build_linux.sh "/local/disk/STEM Viewer"    # or a folder of your choice
```

The first build takes a few minutes. It makes
`~/STEM Viewer/fast_stem_browser`, or `fast_stem_browser` in the folder given, and the Noise2Void trainer
beside it when `LIBTORCH` is set (below). It removes this computer's folder paths from both
programs, and stops with an error if one of those folders, or the user name as a folder name,
is still in either. Start the viewer with
`"$HOME/STEM Viewer/fast_stem_browser"`, or double-click it in Files.

## Trying a build without installing

Start the program the build script made, as above. To make a package of it, as the release
does (needs `dpkg-dev`, part of `build-essential`):

```
bash scripts/make_deb.sh "$HOME/STEM Viewer" "$HOME/STEM Viewer"
```

## What to check

1. **Launch:** does it open within a few seconds?
2. **Open Folder and Open File:** the dialogs appear, and the folder loads.
3. **Navigation:** Back, Forward, Up, the path, double-clicking subfolders, drag and drop.
4. **Keys:** Ctrl+O, Ctrl+S, Ctrl+L, Alt+arrows, Backspace to go back, and the arrow keys.
5. **Images:** DM3, DM4 and EMD files, colour maps, contrast, pan and zoom.
6. **Filters:** add a filter and drag its slider. Try Patch-PCA.
7. **Saving:** Save as `.hspy`, export a PNG, Copy all panels from the image's right-click menu.
8. **4D-STEM:** open a MIB or HDF5 scan, PCA and NMF (the card's name should show with the
   result, not "processor"), SSB and Guess.
9. **Nothing saved:** with both options in File > Settings off, the viewer should leave nothing
   in `~/.config/fast-stem-browser` or `~/.cache/fast-stem-browser`.
10. **Noise2Void:** the add-on download offers the NVIDIA package, and training shows the card's
    name and bfloat16, not "CPU · float32".

Dropbox's online-only files can't be recognised on Linux, so they would download when opened.

## The Noise2Void trainer

Download libtorch 2.9.0 for Linux, the CPU-only package
(`libtorch-shared-with-deps-2.9.0+cpu.zip` from pytorch.org, 180 MB), and unzip it into the
folder above. That is enough to build: the trainer uses an NVIDIA card whenever the NVIDIA
libraries are there when it starts. Then, from the project folder:

```
LIBTORCH="$HOME/STEM Viewer/libtorch" bash scripts/build_linux.sh
```

This makes `n2v_train` beside `fast_stem_browser`; the package puts it beside the program.
Users get libtorch's libraries from the viewer itself, as Noise2Void's add-on: it offers the
NVIDIA package (3.9 GB) when it finds an NVIDIA card, otherwise the processor-only one. The
add-on goes in a `Noise2Void add-on` folder beside the viewer when that folder can be written to,
otherwise in one they choose.

The program runs as each user, so it can never write to `/opt/fast-stem-browser`, even for an
admin. To install the add-on once for everyone: install it in the program, choosing a folder of
your own when it asks, then copy that folder into the program's:

```
sudo cp -r "<your folder>/Noise2Void add-on" /opt/fast-stem-browser/
```

Every user's program then finds it there. Your own copy can then be removed in **Settings ›
Noise2Void add-on**. The package leaves the add-on in place when it is updated or removed (`sudo
rm -r "/opt/fast-stem-browser/Noise2Void add-on"` removes it).

Checks: `crates/n2v_train/README.md` ("Linux").

## Builds for other people

Only GitHub releases go to other people (docs/releasing.md). A build made here needs the same or a
newer Ubuntu than the one it was built on (it links to that system's C library).
