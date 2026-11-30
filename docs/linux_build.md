# Building and testing on Linux (Ubuntu)

Tested on Ubuntu 26.04 with Rust 1.100.

## Before starting

- The build folder stays outside the project (which may be in a synced folder). The script
  below uses `~/STEM Viewer`, which also holds the program, or a folder you give it.
- Where the home folder is on a shared server, give the script a folder on the computer's own
  disk instead, and install Rust there too (below).

## Set up, once

```
sudo apt install build-essential curl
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

## Install for everyone on the computer

```
bash scripts/install_linux.sh [folder] [admin account]
```

This puts the program in `/opt/fast-stem-browser` (with the Noise2Void trainer and add-on, when they
are in the folder: see below), adds "Fast STEM Browser" to the app menu
(`/usr/local/share/applications/fast-stem-browser.desktop`) and a `fast_stem_browser` command for any
terminal (`/usr/local/bin`). All three are on the computer's own disk. Without an admin
account it uses `sudo` as yourself; with one, it asks for that account's password twice (once to
switch to it, once for `sudo`). Run it again after each build to update; anyone using the
viewer at the time keeps the old one until they close it.

The viewer saves nothing by default. If someone turns on either option in File > Settings, the
files go in their own home folder (`~/.config/fast-stem-browser`,
`~/.cache/fast-stem-browser`) unless they choose another folder there.

To remove it:

```
sudo rm -r /opt/fast-stem-browser /usr/local/bin/fast_stem_browser /usr/local/share/applications/fast-stem-browser.desktop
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

This makes `n2v_train` beside `fast_stem_browser`, and the install script puts it beside the viewer.
Users get libtorch's libraries from the viewer itself, as Noise2Void's add-on: it offers the
NVIDIA package (3.9 GB) when it finds an NVIDIA card, otherwise the processor-only one. The
add-on goes in a `Noise2Void add-on` folder beside the viewer when that folder can be written to,
otherwise in one they choose.

The viewer runs as each user, so it can never write to `/opt/fast-stem-browser`, even for an admin.
The install script can install the add-on once for everyone. It copies it from the folder the
script is given, so it works on the computer the viewer was built on:

1. In the viewer, install the add-on and, when it asks for a folder, choose the build folder
   (the one given to the build script). It makes `Noise2Void add-on` inside it.
2. Run the install script again. It copies the add-on to `/opt/fast-stem-browser/Noise2Void add-on`,
   where every user's viewer finds it. Later runs copy only what changed.
3. Optionally, remove your own copy in **Settings › Noise2Void add-on** (5.5 GB). Your viewer then
   uses the one in `/opt/fast-stem-browser`. The install script leaves that one in place when your copy
   is gone.

Checks: `crates/n2v_train/README.md` ("Linux").

## Sharing a Linux build

The program needs the same or a newer Ubuntu than the one it was built on (it links to that
system's C library), and the libraries listed above.
