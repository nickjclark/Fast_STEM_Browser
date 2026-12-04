"""Round-trip check of the viewer's File > Save.

Saves a real DM4, a DM stack and a multichannel EMD, loads the results with plain hs.load, and
compares data, type, axes and units with the source. Give it the viewer itself, which opens each
file off-screen, saves it through its normal save code and quits, or `fsb_devtools` (its `export_check` tool).
The viewer must be the dev build, as it uses the test options (`--save-to`, `--offscreen`...):
`cargo build --release -p fsb_app --features dev`.

    python verify/save/check_save.py <fast_stem_browser.exe or fsb_devtools.exe> <empty output folder>

Run from an activated conda environment with HyperSpy. Only locally stored files are opened.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import hyperspy.api as hs
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import tifffile

tool, out = sys.argv[1], Path(sys.argv[2])
projects = Path(__file__).resolve().parents[3]
DM4 = projects / "TMDfinder/inputs/wendong_choose/HAADF_15MX_0042.dm4"
STACK = projects / "2025 Au on G LC OrgSolv/Au on G Tracking/data/ace_h/BF STACK(100)-12.dm3"
EMD = projects / "Patch_PCA_denoise/test_data/1531 DPC HAADF-DF 12.0 Mx.emd"
results = []


def local(p):
    if os.stat(p).st_file_attributes & (0x400000 | 0x40000 | 0x1000):
        sys.exit(f"{p} is online-only: not opening it")
    return str(p)


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'  ' + str(detail) if detail and not ok else ''}")


def save(src, name, *mode):
    p = out / name
    if "fast_stem_browser" in tool:
        src = Path(local(src))
        cmd = [tool, str(src.parent), "--select-name", src.name, "--cache", str(out / "thumbs"), "--offscreen", "--size", "1000x700", "--cmap", "inferno", "--save-to", str(p)]
        cmd += ["--layers", "gaussian"] if "processed" in mode else ["--save-original"]
        cmd += ["--save-all"] if "all" in mode else []
    else:
        cmd = [tool, "export_check", local(src), str(p), *mode]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=55)
    if r.returncode:
        sys.exit(r.stderr[-800:])
    return p


def axes(s):
    return [(a.scale, a.offset, str(a.units) if a.units not in (None, "<undefined>") else "") for a in s.axes_manager._axes]


def same_axes(a, b):
    return len(a) == len(b) and all(abs(x[0] - y[0]) <= 1e-6 * abs(y[0]) and abs(x[1] - y[1]) <= 1e-6 * max(abs(y[1]), abs(y[0])) and x[2] == y[2] for x, y in zip(a, b))


# ---- a real DM4
src = hs.load(local(DM4))
got = hs.load(str(save(DM4, "dm4.hspy", "original")))
check("DM4: data identical", np.array_equal(got.data, src.data))
check("DM4: type kept", got.data.dtype == src.data.dtype, got.data.dtype)
check("DM4: axes and units", same_axes(axes(got), axes(src)), (axes(got), axes(src)))
sm, gm = src.original_metadata.as_dictionary(), got.original_metadata.as_dictionary()
check("DM4: source metadata kept", sm["ImageList"]["TagGroup0"]["ImageTags"]["DigiScan"]["Sample Time"] == gm["ImageList"]["TagGroup0"]["ImageTags"]["DigiScan"]["Sample Time"])

t = tifffile.imread(save(DM4, "dm4.tif", "original", "tiff"))
check("DM4 TIFF: values", np.array_equal(t, src.data.astype(np.float32)))
im = np.asarray(Image.open(save(DM4, "dm4.png", "original", "png")))
check("DM4 PNG: size and colour", im.shape[:2] == src.data.shape and im.shape[2] >= 3 and not np.array_equal(im[..., 0], im[..., 2]))

# ---- a stack: calibration comes from `plane info`, which HyperSpy doesn't read
src = hs.load(local(STACK))
got = hs.load(str(save(STACK, "stack.hspy", "original")))
check("Stack: all 100 frames, data identical", got.data.shape[0] == 100 and np.array_equal(got.data, src.data), got.data.shape)
check("Stack: type kept", got.data.dtype == src.data.dtype)
a = axes(got)
check("Stack: frames are the navigation axis", got.axes_manager.navigation_dimension == 1 and got.axes_manager.signal_dimension == 2)
check("Stack: calibrated from plane info", abs(a[1][0] - 0.05036) < 1e-4 and a[1][2] == "nm" and abs(a[2][0] - 0.05036) < 1e-4 and a[2][2] == "nm", a)
check("Stack: HyperSpy alone sees no calibration (the difference is deliberate)", axes(src)[1][2] == "")

p = save(STACK, "stack_processed.hspy", "processed")
got = hs.load(str(p))
want = np.stack([gaussian_filter(f.astype(np.float32), 2.0, mode="reflect", truncate=4.0) for f in src.data])
err = np.abs(got.data - want).max() / np.ptp(src.data)
check("Stack, processed: every frame matches scipy", got.data.shape == src.data.shape and err < 1e-5, err)
check("Stack, processed: calibration kept", abs(axes(got)[2][0] - 0.05036) < 1e-4)
with h5py.File(p, "r") as f:
    recipe = json.loads(bytes(f["viewer/recipes_json"][()]).decode())
layer = recipe["signals"][0]["recipe"]["layers"][0]
check("Stack, processed: layer stack stored as the recipe", layer["filter"] == "gaussian" and layer["on"], layer)

# ---- a multichannel EMD
src = hs.load(local(EMD))
src = src if isinstance(src, list) else [src]
got = hs.load(str(save(EMD, "emd.hspy", "original", "all")))
got = got if isinstance(got, list) else [got]
check("EMD: all channels saved", len(got) == len(src), (len(got), len(src)))
unmatched = list(src)
matched = 0
for g in got:
    for s in unmatched:
        # HyperSpy's EMD reader turns everything into float64; the file's own type is checked below.
        if g.data.shape == s.data.shape and np.array_equal(g.data.astype(np.float64), s.data.astype(np.float64)):
            if same_axes(axes(g), axes(s)):
                matched += 1
            else:
                print("  axes differ:", axes(g), axes(s))
            unmatched.remove(s)
            break
check(f"EMD: {matched} of {len(src)} channels match in data, axes and units", matched == len(src))
with h5py.File(local(EMD), "r") as f:
    on_disk = sorted(str(f["Data/Image"][k]["Data"].dtype) for k in f["Data/Image"])
check("EMD: each channel keeps the file's pixel type", sorted(str(g.data.dtype) for g in got) == on_disk, on_disk)

print(f"{sum(results)} of {len(results)} checks passed")
