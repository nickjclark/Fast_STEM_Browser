#!/bin/bash
# Installs the viewer built by build_linux.sh for everyone on this computer:
#   /opt/fast-stem-browser/fast_stem_browser                      the program
#   /opt/fast-stem-browser/n2v_train                         the Noise2Void trainer, if it was built
#   /opt/fast-stem-browser/Noise2Void add-on                 the trainer's libraries, if the viewer
#                                                      installed them in <folder>/Noise2Void add-on
#   /usr/local/bin/fast_stem_browser                        starts it from any terminal
#   /usr/local/share/applications/fast-stem-browser.desktop  "Fast STEM Browser" in the app menu
# Running it again replaces the program with the newer build; anyone using the viewer at the
# time keeps the old one until they close it.
#
# Usage:  bash scripts/install_linux.sh [folder] [admin account]
#   folder         where build_linux.sh put the program (default ~/STEM Viewer)
#   admin account  an account that can use sudo, if yours can't. Its password is asked for
#                  twice: once to switch to it, once by sudo.
#
# To remove it:
#   sudo rm -r /opt/fast-stem-browser /usr/local/bin/fast_stem_browser /usr/local/share/applications/fast-stem-browser.desktop

set -euo pipefail

if [ "${1:-}" = --as-root ]; then
    prog="$2"
    install -d -m 755 /opt/fast-stem-browser /usr/local/bin /usr/local/share/applications
    # A new file renamed over the old one, so a viewer that is open keeps working.
    install -m 755 "$prog" /opt/fast-stem-browser/fast_stem_browser.new
    mv -f /opt/fast-stem-browser/fast_stem_browser.new /opt/fast-stem-browser/fast_stem_browser
    trainer="$(dirname "$prog")/n2v_train"
    if [ -f "$trainer" ]; then
        install -m 755 "$trainer" /opt/fast-stem-browser/n2v_train.new
        mv -f /opt/fast-stem-browser/n2v_train.new /opt/fast-stem-browser/n2v_train
    else
        # An earlier trainer left beside this viewer would be refused by it.
        rm -f /opt/fast-stem-browser/n2v_train
    fi
    # The viewer runs as each user, so it can't put the add-on here itself. Only changed files
    # are copied, each renamed into place, so a trainer that is running keeps working.
    addon="$(dirname "$prog")/Noise2Void add-on"
    if [ -f "$addon/addon.json" ] && [ -d "$addon/lib" ]; then
        rsync -rlpt --delete --chmod=u+rwX,go=rX "$addon/" "/opt/fast-stem-browser/Noise2Void add-on/"
        echo "Installed: /opt/fast-stem-browser/Noise2Void add-on"
    fi
    ln -sfn /opt/fast-stem-browser/fast_stem_browser /usr/local/bin/fast_stem_browser
    desktop=/usr/local/share/applications/fast-stem-browser.desktop
    cat > "$desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Fast STEM Browser
Comment=View and process electron microscope images
Exec=/opt/fast-stem-browser/fast_stem_browser %f
Icon=image-x-generic
Terminal=false
Categories=Graphics;Viewer;
StartupWMClass=fast-stem-browser
EOF
    chmod 644 "$desktop"
    echo "Installed: /opt/fast-stem-browser/fast_stem_browser"
    exit 0
fi

[ "$(uname -s)" = Linux ] || { echo "Run this on Linux."; exit 1; }
base="${1:-$HOME/STEM Viewer}"
admin="${2:-}"
[ -d "$base" ] || { echo "No folder $base"; exit 1; }
prog="$(cd "$base" && pwd)/fast_stem_browser"
[ -f "$prog" ] || { echo "No program at $prog. Run build_linux.sh first."; exit 1; }
self="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

cd /   # the admin account can't open this user's folders
if [ -n "$admin" ]; then
    # --pty: without its own terminal, sudo can't ask for the password.
    su --pty "$admin" -c "$(printf 'sudo bash %q --as-root %q' "$self" "$prog")"
else
    sudo bash "$self" --as-root "$prog"
fi
