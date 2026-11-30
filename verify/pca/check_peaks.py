"""Peak search: compare positions and time with the Python route (scipy + scikit-image)."""
import json
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max

from common import OUT, python_core, tool

core = python_core()
meta = json.loads((OUT / "meta.json").read_text())


def python_peaks(img, sigma, dist, rel):
    t0 = time.perf_counter()
    sm = gaussian_filter(img, sigma)
    t1 = time.perf_counter()
    thr = float(rel) * float(np.percentile(sm, 99.9))
    t2 = time.perf_counter()
    pk = peak_local_max(sm, min_distance=int(max(1, dist)), threshold_abs=thr, exclude_border=False)
    t3 = time.perf_counter()
    return sm, pk, thr, (t1 - t0, t2 - t1, t3 - t2)


def compare(name, img, w, h, sigma, dist, rel, big=False):
    path = OUT / f"{name}.f32"
    if not path.exists():
        img.tofile(path)
    sm, pk, thr, times = python_peaks(img, sigma, dist, rel)
    out = {"image": name, "size": f"{w}x{h}", "sigma": round(sigma, 3), "min_distance": dist,
           "python_s": round(sum(times), 3), "python_parts_s": [round(t, 3) for t in times],
           "python_peaks": len(pk)}
    for threads in (1, 4, 16):
        prefix = OUT / f"pk_{name}_{threads}"
        r = tool("peaks", path, w, h, sigma, dist, rel, prefix, f"threads={threads}")[0]
        out[f"rust_{threads}t_s"] = r["total_s"]
        out[f"rust_{threads}t_parts_s"] = [r["smooth_s"], r["percentile_s"], r["find_s"]]
    rp = np.fromfile(f"{prefix}_peaks.u32", np.uint32).reshape(-1, 2).astype(np.int64)
    out["rust_peaks"] = len(rp)
    out["same_list_in_order"] = bool(len(rp) == len(pk) and np.array_equal(rp, pk))
    a = {(int(y), int(x)) for y, x in pk}
    b = {(int(y), int(x)) for y, x in rp}
    out["only_python"] = len(a - b)
    out["only_rust"] = len(b - a)
    out["threshold_python"] = thr
    out["threshold_rust"] = r["threshold"]
    sp = OUT / f"{prefix.name}_smooth.f32"
    if sp.exists() and not big:
        rs = np.fromfile(sp, np.float32)
        d = np.abs(rs - sm.ravel())
        out["smooth_max_abs_diff"] = float(d.max())
        out["smooth_max_rel_diff"] = float((d / np.maximum(np.abs(sm.ravel()), 1e-9)).max())
        out["smooth_identical_pixels_pct"] = round(100.0 * float((d == 0).mean()), 3)
    if prefix.with_name(prefix.name + "_smooth.f32").exists():
        prefix.with_name(prefix.name + "_smooth.f32").unlink()
    print(json.dumps(out), flush=True)
    return out


def synthetic(n, period=11.0, seed=1):
    rng = np.random.default_rng(seed)
    x = np.arange(n, dtype=np.float32)
    c = np.cos(2 * np.pi * x / period).astype(np.float32)
    s = np.cos(2 * np.pi * x / (period * 0.87)).astype(np.float32)
    img = np.empty((n, n), np.float32)
    for y in range(0, n, 256):
        yy = np.arange(y, min(y + 256, n), dtype=np.float32)
        cy = np.cos(2 * np.pi * yy / period).astype(np.float32)
        sy = np.cos(2 * np.pi * yy / (period * 0.87)).astype(np.float32)
        base = 60.0 + 25.0 * (c[None, :] + cy[:, None]) + 12.0 * s[None, :] * sy[:, None]
        img[y:y + 256] = rng.poisson(np.maximum(base, 1.0)).astype(np.float32)
    return img


results = []
for name in ("bf4k", "haadf4k", "w_haadf4k", "w_15mx"):
    m = meta[name]
    img = np.fromfile(OUT / f"{name}.f32", np.float32).reshape(m["h"], m["w"])
    lat = core.estimate_lattice_spacings(img, m["scale_nm"])
    p = core.auto_params_from_lattice(lat, m["scale_nm"], 1.0)
    results.append(compare(name, img, m["w"], m["h"], float(p.smooth_sigma), int(p.min_distance), 0.25))

# Awkward cases: flat tops, ties, a saturated block, small distance, constant image.
rng = np.random.default_rng(5)
tie = np.round(gaussian_filter(rng.poisson(8.0, (512, 512)).astype(np.float32), 1.0) * 2) / 2
tie[100:160, 200:300] = tie.max()
for dist in (1, 2, 5, 9):
    results.append(compare(f"ties_d{dist}", tie, 512, 512, 0.0001, dist, 0.25))
results.append(compare("constant", np.full((64, 64), 3.0, np.float32), 64, 64, 1.0, 3, 0.25))

if "--python-8k" in sys.argv:
    results.append(compare("synth8192", synthetic(8192), 8192, 8192, 1.65, 7, 0.25, big=True))
    (OUT / "synth8192.f32").unlink()

# 16k has no Python reference: the Python route took 509 s on one 8k image.
if "--rust-16k" in sys.argv:
    n = 16384
    path = OUT / f"synth{n}.f32"
    synthetic(n).tofile(path)
    for threads in (1, 4, 16):
        print(json.dumps({"image": f"synth{n}", "python": "not run", **tool("peaks", path, n, n, 1.65, 7, 0.25, OUT / f"pk16_{threads}", f"threads={threads}")[0]}), flush=True)
        (OUT / f"pk16_{threads}_peaks.u32").unlink()
    path.unlink()

(OUT / "peaks_results.json").write_text(json.dumps(results, indent=1))
