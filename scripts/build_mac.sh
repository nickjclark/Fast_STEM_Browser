#!/bin/bash
# Builds the viewer on an Apple silicon Mac as "Fast STEM Browser.app", with the Noise2Void trainer
# inside it when LIBTORCH names an unzipped libtorch 2.9.0.
# Folder paths from this Mac are removed from both programs, and the build stops with an error
# if the user name is still in either. The build folder is outside Dropbox.
#
# Needs, once:  xcode-select --install
#               curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
#               brew install x264          (for MP4 export; built into the program)
# Then:         [LIBTORCH=<libtorch folder>] bash scripts/build_mac.sh
#
# The result is in ~/Library/Caches/stem-viewer/apps. The version comes from app/Cargo.toml.

set -euo pipefail
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || { echo "Run this on an Apple silicon Mac."; exit 1; }

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
base="$HOME/Library/Caches/stem-viewer"
target="$base/build-share"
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

version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$project/app/Cargo.toml" | head -1)"
app="$base/apps/Fast STEM Browser.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$project/assets/icon/icon.icns" "$app/Contents/Resources/icon.icns"
cp "$bin" "$app/Contents/MacOS/fast_stem_browser"
[ -n "$trainer" ] && cp "$trainer" "$app/Contents/MacOS/n2v_train"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Fast STEM Browser</string>
    <key>CFBundleDisplayName</key><string>Fast STEM Browser</string>
    <key>CFBundleIdentifier</key><string>io.github.nickjclark.faststembrowser</string>
    <key>CFBundleExecutable</key><string>fast_stem_browser</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleIconFile</key><string>icon</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>LSMinimumSystemVersion</key><string>13.0</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
codesign --force --deep --sign - "$app"
echo "Built: $app"
# Shown in Finder, except on GitHub's build machines.
[ -n "${CI:-}" ] || open -R "$app"
