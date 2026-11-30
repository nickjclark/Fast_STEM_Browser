#!/bin/bash
# Builds the viewer on Linux (Ubuntu, x86-64) as <folder>/fast_stem_browser, and the Noise2Void
# trainer as <folder>/n2v_train when LIBTORCH names an unzipped libtorch 2.9.0.
# Folder paths from this computer are removed from both programs, and the build stops with an
# error if the user name is still in either. The build folder is outside Dropbox.
#
# Needs, once:  sudo apt install build-essential curl pkg-config libx264-dev
#               (x264 is for MP4 export, and is built into the program)
#               curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
# Then:         [LIBTORCH=<libtorch folder>] bash scripts/build_linux.sh [folder]
#
# Everything goes in the folder (default ~/STEM Viewer): the build folder (build-share) and
# the program. If Rust was installed inside it (rust/cargo and rust/rustup), that Rust is used.

set -euo pipefail
[ "$(uname -s)" = Linux ] || { echo "Run this on Linux."; exit 1; }

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
base="${1:-$HOME/STEM Viewer}"
[ -d "$base" ] || { echo "No folder $base"; exit 1; }
base="$(cd "$base" && pwd)"
target="$base/build-share"
if [ -x "$base/rust/cargo/bin/cargo" ]; then
    export CARGO_HOME="$base/rust/cargo" RUSTUP_HOME="$base/rust/rustup"
    export PATH="$CARGO_HOME/bin:$PATH"
fi
cargo_home="${CARGO_HOME:-$HOME/.cargo}"
rustup_home="${RUSTUP_HOME:-$HOME/.rustup}"

# Folder paths to remove, as prefix=replacement. When several prefixes match a path, the last
# one listed wins, in Rust and in C++ alike.
maps=("$HOME=/home" "$target=/target" "$cargo_home=/cargo" "$rustup_home=/rustup" "$project=/src")
# The encoded form allows spaces in paths (the Dropbox folder has them).
sep=$'\x1f'
flags=""
for m in "${maps[@]}"; do flags+="${flags:+$sep}--remap-path-prefix=$m"; done

unset RUSTFLAGS
export CARGO_TARGET_DIR="$target"
export CARGO_ENCODED_RUSTFLAGS="$flags"
(cd "$project" && cargo build --release --locked -p fsb_app --features mp4)

# The Noise2Void trainer, beside the program, when LIBTORCH names an unzipped libtorch 2.9.0
# (users get libtorch's libraries from the viewer itself, as its add-on).
trainer=""
if [ -n "${LIBTORCH:-}" ] && [ -d "$LIBTORCH/include" ]; then
    export LIBTORCH="$(cd "$LIBTORCH" && pwd)"
    maps+=("$LIBTORCH=/libtorch")
    export CARGO_ENCODED_RUSTFLAGS="$flags$sep--remap-path-prefix=$LIBTORCH=/libtorch"
    # Its C++ part too, or libtorch's folder stays in its error messages. Shell quoting allows
    # spaces in the paths.
    export CC_SHELL_ESCAPED_FLAGS=1 CXXFLAGS=""
    for m in "${maps[@]}"; do CXXFLAGS+=" $(printf '%q' "-ffile-prefix-map=$m")"; done
    (cd "$project/crates/n2v_train" && cargo build --release --locked)
    trainer="$target/release/n2v_train"
else
    echo "LIBTORCH not set: the Noise2Void trainer is left out."
fi

bin="$target/release/fast_stem_browser"
# What must not be left: each folder whose path was removed, and the user name as a folder name
# (not the name on its own, which can be part of an ordinary word).
needles=(-e "/${USER:-$(id -un)}/")
for m in "${maps[@]}"; do needles+=(-e "${m%%=*}"); done
for f in "$bin" ${trainer:+"$trainer"}; do
    found="$(LC_ALL=C grep -aoF "${needles[@]}" "$f" | sort -u | head -3 || true)"
    if [ -n "$found" ]; then
        echo "$(basename "$f") still contains: $found. Don't share it."
        exit 1
    fi
done

cp "$bin" "$base/fast_stem_browser"
echo "Built: $base/fast_stem_browser"
if [ -n "$trainer" ]; then
    cp "$trainer" "$base/n2v_train"
    echo "Built: $base/n2v_train"
else
    # A trainer from an earlier build would be installed with this viewer, which refuses it.
    rm -f "$base/n2v_train"
fi
