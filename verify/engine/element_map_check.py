"""Compare what the `element_map_check` program (crates/devtools) wrote with HyperSpy's integration of
the same X-ray line windows.

    python -I element_map_check.py <file.emd> <output folder of element_map_check> <xray_lines.json of exspy>

The window is worked out as exspy does (`estimate_integration_windows`: twice the line's width at
half maximum, 130 eV at Mn Ka, widening with energy) and cut from the energy axis with HyperSpy's own
`isig[a:b]`. The counts in it are summed per pixel from the file's detector streams read with h5py
(HyperSpy cannot read a Velox EDS stream without the `sparse` library). Nothing is written to the
data folder.
"""
import json
import math
import os
import sys

sys.dont_write_bytecode = True
import h5py  # noqa: E402
import hyperspy.api as hs  # noqa: E402
import numpy as np  # noqa: E402

hs.set_log_level("ERROR")
FILE, OUT, LINES = sys.argv[1:4]
man = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
nx, ny, ne = man["nx"], man["ny"], man["ne"]
lines = json.load(open(LINES, encoding="utf-8"))["elements"]
to_keV = {"keV": 1.0, "eV": 1e-3}[man["unit"]]

def fwhm_kev(e):  # exspy.utils.eds.get_FWHM_at_Energy(130, e)
    e_ref = lines["Mn"]["Ka"]["energy (keV)"]
    return math.sqrt(2.5 * (e - e_ref) * 1000.0 + 130.0 * 130.0) / 1000.0


# An axis that holds each channel's own number, cut by HyperSpy.
s = hs.signals.Signal1D(np.arange(ne, dtype=float))
ax = s.axes_manager.signal_axes[0]
ax.offset, ax.scale, ax.units = man["offset"], man["dispersion"], man["unit"]
bad = 0
for m in man["maps"]:
    el, line = m["element"], m["line"]
    e = lines[el][line]["energy (keV)"]
    det = 2.0 * fwhm_kev(e) / 2.0
    lo, hi = (e - det) / to_keV, (e + det) / to_keV
    cut = s.isig[lo:hi].data.astype(int)
    mine = np.fromfile(os.path.join(OUT, el + ".f32"), np.float32)
    # The counts in the channels HyperSpy took, each event in its scan position (65535 ends a position, and the scan repeats).
    same = (int(cut[0]), int(cut[-1]) + 1) == tuple(m["channels"])
    hs_counts = 0
    with h5py.File(FILE, "r") as h:
        for det_id in h["Data/SpectrumStream"]:
            v = h[f"Data/SpectrumStream/{det_id}/Data"][()].reshape(-1)
            pos = (np.cumsum(v == 65535) - (v == 65535)) % (nx * ny)
            sel = (v != 65535) & (v >= cut[0]) & (v <= cut[-1])
            hs_counts = hs_counts + np.bincount(pos[sel], minlength=nx * ny)
    worst = float(np.max(np.abs(mine.astype(np.float64) - hs_counts)))
    print(f"{el} {line} {e:.4f} keV: HyperSpy channels {cut[0]}..{cut[-1] + 1}, box {m['channels'][0]}..{m['channels'][1]}, "
          f"total {int(hs_counts.sum())} vs {float(mine.sum(dtype=np.float64)):.0f}, largest pixel difference {worst:g}"
          f"{'' if same else ' (CHANNELS DIFFER)'}")
    bad += (not same) or worst > 0
print("equal" if not bad else f"{bad} DIFFER")
sys.exit(1 if bad else 0)
