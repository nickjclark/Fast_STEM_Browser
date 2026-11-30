#!/bin/bash
# Makes the Linux package (.deb) from a folder holding fast_stem_browser (and n2v_train, if it was
# built), as scripts/build_linux.sh leaves them. Used by the release workflow; works on any Ubuntu
# or Debian with dpkg-dev installed.
#
#   bash scripts/make_deb.sh <folder with the programs> <folder for the .deb>
#
# Installs:
#   /opt/fast-stem-browser/                       the program, the trainer, licences
#   /usr/bin/fast_stem_browser                    starts it from any terminal (a link)
#   /usr/share/applications/fast-stem-browser.desktop and the icon: the app menu
# The Noise2Void add-on isn't in the package: each user downloads it from the program, or an
# admin copies one into /opt/fast-stem-browser/ for everyone (docs/linux_build.md).

set -euo pipefail
[ "$(uname -s)" = Linux ] || { echo "Run this on Linux."; exit 1; }
src="$(cd "$1" && pwd)"
out="$(mkdir -p "$2" && cd "$2" && pwd)"
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$src/fast_stem_browser" ] || { echo "No program at $src/fast_stem_browser"; exit 1; }

version="$(cd "$project" && cargo pkgid -p fsb_app | sed 's/.*[@#]//')"
arch="$(dpkg --print-architecture)"
pkg="$(mktemp -d)"
trap 'rm -rf "$pkg"' EXIT
opt="$pkg/opt/fast-stem-browser"

install -d "$opt" "$pkg/usr/bin" "$pkg/usr/share/applications" "$pkg/DEBIAN"
install -m 755 "$src/fast_stem_browser" "$opt/"
[ -f "$src/n2v_train" ] && install -m 755 "$src/n2v_train" "$opt/"
install -m 644 "$project/LICENSE" "$opt/"
if [ -f "$src/THIRD_PARTY_NOTICES.md" ]; then
    install -m 644 "$src/THIRD_PARTY_NOTICES.md" "$opt/"
else
    python3 "$project/scripts/third_party.py" "$opt/THIRD_PARTY_NOTICES.md"
fi
ln -s /opt/fast-stem-browser/fast_stem_browser "$pkg/usr/bin/fast_stem_browser"

for s in 16 24 32 48 64 128 256 512; do
    install -D -m 644 "$project/assets/icon/icon_$s.png" "$pkg/usr/share/icons/hicolor/${s}x$s/apps/fast-stem-browser.png"
done
cat > "$pkg/usr/share/applications/fast-stem-browser.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Fast STEM Browser
Comment=View and process electron microscope images
Exec=/opt/fast-stem-browser/fast_stem_browser %f
Icon=fast-stem-browser
Terminal=false
Categories=Graphics;Viewer;Science;
StartupWMClass=fast-stem-browser
EOF

# The libraries the programs link to, worked out by Debian's own tool. Vulkan, the keyboard and the
# display libraries are opened while running, so they are listed by hand.
work="$(mktemp -d)"
mkdir -p "$work/debian" && touch "$work/debian/control"
# Only the viewer: n2v_train links libtorch, which comes with the add-on, not from a package, so
# the tool would stop on it. The trainer's own needs are C++'s libraries, added below.
deps="$(cd "$work" && dpkg-shlibdeps -O --ignore-missing-info "$opt/fast_stem_browser" 2>/dev/null | sed -n 's/^shlibs:Depends=//p')" || deps=""
rm -rf "$work"
[ -f "$opt/n2v_train" ] && deps="${deps:+$deps, }libstdc++6, libgcc-s1"
size="$(du -sk "$pkg" | cut -f1)"

cat > "$pkg/DEBIAN/control" <<EOF
Package: fast-stem-browser
Version: $version
Architecture: $arch
Section: science
Priority: optional
Maintainer: Nick Clark
Installed-Size: $size
Depends: ${deps:-libc6}
Recommends: libvulkan1, libxkbcommon0, libxkbcommon-x11-0, libwayland-client0
Homepage: https://github.com/nickjclark/Fast_STEM_Browser
Description: Fast image viewer and workbench for scanning transmission electron microscopy
 Opens folders of microscope files (Velox EMD, DM3/DM4, HyperSpy, TIFF, MIB, HDF5) with
 thumbnails, an FFT with spacings, filters such as Patch-PCA denoising, and 4D-STEM tools.
EOF

deb="$out/fast-stem-browser_${version}_$arch.deb"
dpkg-deb --build --root-owner-group -Zxz "$pkg" "$deb" >/dev/null
echo "Built: $deb"
