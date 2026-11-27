"""Export test images and cubes as raw files to OUT. Skips online-only files."""
import json

import h5py
import hyperspy.api as hs
import numpy as np

from common import OUT, PROJECTS, require_local

IMAGES = {
    "bf4k": PROJECTS / "TMDfinder/inputs/BF_4MX_0337.dm4",
    "haadf4k": PROJECTS / "TMDfinder/inputs/HAADF_4MX_0337.dm4",
    "w_haadf4k": PROJECTS / "TMDfinder/inputs/wendong_choose/HAADF_0263.dm4",
    "w_15mx": PROJECTS / "TMDfinder/inputs/wendong_choose/HAADF_15MX_0042.dm4",
}
MULTI = PROJECTS / "Patch_PCA_denoise/test_data/1531 DPC HAADF-DF 12.0 Mx.emd"
CUBE = PROJECTS / "HS_load/20251009 2323 SI 17 nm.emd"
SMALL_CUBE = PROJECTS / "HS_load/1408 SI DF 4.20 Mx.emd"

meta = {}
for name, path in IMAGES.items():
    s = hs.load(str(require_local(path)))
    if isinstance(s, list):
        s = s[0]
    a = np.asarray(s.data, np.float32)
    ax = s.axes_manager.signal_axes[0]
    scale, unit = float(ax.scale), str(ax.units)
    nm = scale * {"nm": 1.0, "µm": 1e3, "um": 1e3, "pm": 1e-3, "Å": 0.1}.get(unit, 0.0)
    a.tofile(OUT / f"{name}.f32")
    meta[name] = {"w": a.shape[1], "h": a.shape[0], "scale_nm": nm, "unit": unit, "min": float(a.min())}
    print(name, a.shape, nm, unit, flush=True)

# Multichannel: the images of the DPC/HAADF/DF file that share one scan.
sigs = hs.load(str(require_local(MULTI)))
sigs = sigs if isinstance(sigs, list) else [sigs]
chan = []
for s in sigs:
    if s.axes_manager.signal_dimension == 2 and s.axes_manager.navigation_dimension == 0:
        chan.append(s)
shapes = [c.data.shape for c in chan]
common = max(set(shapes), key=shapes.count)
chan = [c for c in chan if c.data.shape == common]
names = []
for i, c in enumerate(chan):
    t = c.metadata.General.title.replace(" ", "_").replace("/", "-")
    a = np.asarray(c.data, np.float32)
    a.tofile(OUT / f"multi{i}.f32")
    names.append(t)
    print("channel", i, t, a.shape, float(a.min()), float(a.max()), flush=True)
ax = chan[0].axes_manager.signal_axes[0]
nm = float(ax.scale) * {"nm": 1.0, "µm": 1e3, "um": 1e3, "pm": 1e-3}.get(str(ax.units), 0.0)
meta["multi"] = {"w": common[1], "h": common[0], "scale_nm": nm, "channels": names}

# EELS cubes: Velox stores (X_fast, Energy, Y_slow); written as (y, x, E), one spectrum after another.
for tag, path in (("cube17", CUBE), ("cube4", SMALL_CUBE)):
    with h5py.File(require_local(path), "r") as f:
        g = f["Data/EelsSpectrumImage"]
        for j, cid in enumerate(g):
            d = np.asarray(g[cid]["Data"]).transpose(2, 0, 1)
            d.astype(np.uint16).tofile(OUT / f"{tag}_{j}.u16")
            meta[f"{tag}_{j}"] = {"ny": d.shape[0], "nx": d.shape[1], "ne": d.shape[2], "sum": float(d.sum(dtype=np.float64))}
            print(tag, j, d.shape, flush=True)

(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
