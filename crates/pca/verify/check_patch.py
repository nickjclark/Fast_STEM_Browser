"""Patch-PCA: compare with the Python app, single channel and multichannel.

Two references, because the Python decomposition starts from random numbers:
- `python`: core.py as it is (randomized SVD);
- `exact`: core.py's pipeline with the SVD replaced by numpy's full SVD, which is what the Rust
  exact method should reproduce.
Errors are RMS of the difference over RMS of the image's variation (its standard deviation).
"""
import json
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter

from common import OUT, python_core, tool

core = python_core()
meta = json.loads((OUT / "meta.json").read_text())
CROP = 1024  # keeps each case under a minute


def nrmse(a, b, ref):
    return float(np.sqrt(np.mean((a.astype(np.float64) - b) ** 2)) / ref.std())


def exact_basis(stack, poisson):
    """core.patch_basis with a full SVD on the covariance side."""
    n = stack.shape[0]
    C = 1 if stack.ndim == 3 else stack.shape[1]
    p = stack.shape[-1]
    X = stack.reshape(n, -1).astype(np.float64)
    wr = wc = None
    if poisson:
        Xnn = np.maximum(X, 0.0)
        wr = np.sqrt(np.maximum(Xnn.sum(1), 1e-6))
        wc = np.sqrt(np.maximum(Xnn.sum(0), 1e-6))
        X = X / wr[:, None] / wc[None, :]
    mean = X.mean(0)
    Xc = X - mean
    evals, evecs = np.linalg.eigh(Xc.T @ Xc)
    order = np.argsort(evals)[::-1][:core.K_PROBE]
    S = np.sqrt(np.maximum(evals[order], 0))
    Vt = evecs[:, order].T
    U = (Xc @ Vt.T) / np.maximum(S, 1e-30)
    structure = core.component_structure(Vt.astype(np.float32), p, C)
    return {"U": U, "S": S, "Vt": Vt, "mean": mean, "p": p, "C": C, "wr": wr, "wc": wc,
            "structure": structure, "k_auto": core.suggest_k(structure)}


def locate(img, scale, tnm):
    lat = core.estimate_lattice_spacings(img, scale)
    p = core.auto_params_from_lattice(lat, scale, tnm)
    half = core.half_from_nm(tnm, scale)
    sm = gaussian_filter(img, p.smooth_sigma)
    pk = core.peaks_on(sm, p.min_distance, p.threshold_rel)
    return lat, p, half, sm, pk, core.coverage_grid(pk, img.shape, half)


def single(name, tnm, subpix=False, k_fixed=None, passes=1):
    m = meta[name]
    img = np.fromfile(OUT / f"{name}.f32", np.float32).reshape(m["h"], m["w"])
    y0, x0 = (m["h"] - CROP) // 2, (m["w"] - CROP) // 2
    img = img[y0:y0 + CROP, x0:x0 + CROP].copy()
    crop_path = OUT / f"crop_{name}.f32"
    img.tofile(crop_path)
    m = {**m, "w": CROP, "h": CROP}
    scale = m["scale_nm"]
    t0 = time.perf_counter()
    py_img, py_k = core.denoise_auto(img, scale, k=("auto" if k_fixed is None else k_fixed), passes=passes,
                                     template_nm=tnm, poisson=True, subpix=subpix)
    py_s = time.perf_counter() - t0

    lat, p, half, sm, pk, centres = locate(img, scale, tnm)
    offsets = None
    if subpix:
        offs = core.subpixel_offsets(sm, pk, max(2, int(p.min_distance) // 3))
        offsets = np.zeros((len(centres), 2), np.float32)
        offsets[:len(offs)] = offs
    stack, centres = core.extract_patches(img, centres, half, offsets)
    poisson = float(img.min()) >= 0
    out = {"image": name, "template_nm": tnm, "subpixel": subpix, "passes": passes, "python_s": round(py_s, 2),
           "python_k": int(py_k), "half": half, "min_distance": int(p.min_distance), "n_patches": len(centres)}
    use_exact = stack.shape[1] * stack.shape[2] <= 2704 and passes == 1
    k_list = []
    ex_basis = None
    if use_exact:
        ex_basis = exact_basis(stack, poisson)
        out["exact_k_auto"] = int(ex_basis["k_auto"])
    window = core.make_window(2 * half + 1)
    args = [f"template_nm={tnm}", f"subpixel={'true' if subpix else 'false'}", f"passes={passes}"]
    if k_fixed is not None:
        args.append(f"k={k_fixed}")
    prefix = OUT / f"pt_{name}_{int(tnm * 100)}_{int(subpix)}_{passes}"
    r = tool("patch", crop_path, m["w"], m["h"], scale, prefix, *args)[0]
    rs = np.fromfile(f"{prefix}_ch0.f32", np.float32).reshape(img.shape)
    out.update({"rust_s_4t": r["seconds"], "rust_k": r["k_used"], "rust_k_auto": r["k_auto"], "rust_exact_solver": r["exact"],
                "rust_half": r["half"], "rust_min_distance": r["min_distance"], "rust_patches": r["n_patches"],
                "rust_peak_mb": r["peak_mb"]})
    out["vs_python_nrmse"] = nrmse(rs, py_img, img)
    if use_exact:
        k = r["k_used"]
        rec = core.reconstruct_at_k({**ex_basis, "U": ex_basis["U"], "S": ex_basis["S"], "Vt": ex_basis["Vt"],
                                     "mean": ex_basis["mean"]}, k)
        den, _ = core.reassemble(img.shape, centres, np.ascontiguousarray(rec), window, offsets=offsets)
        out["vs_exact_nrmse"] = nrmse(rs, den, img)
        py2 = core.reconstruct_at_k(core.patch_basis(stack, backend="cpu", poisson=poisson), k)
        den2, _ = core.reassemble(img.shape, centres, np.ascontiguousarray(py2), window, offsets=offsets)
        out["python_rerun_vs_exact_nrmse"] = nrmse(den2, den, img)
        ex_args = [a for a in args if not a.startswith("k=")] + [f"k={k}", "exact=true"]
        r2 = tool("patch", crop_path, m["w"], m["h"], scale, f"{prefix}_ex", *ex_args)[0]
        rs2 = np.fromfile(f"{prefix}_ex_ch0.f32", np.float32).reshape(img.shape)
        out["rust_exact_solver_vs_numpy_nrmse"] = nrmse(rs2, den, img)
        out["rust_exact_s_4t"] = r2["seconds"]
    print(json.dumps(out), flush=True)
    return out


def multi(indices, tnm, ref=0, k_fixed=None):
    m = meta["multi"]
    h, w = m["h"], m["w"]
    imgs = [np.fromfile(OUT / f"multi{i}.f32", np.float32).reshape(h, w) for i in indices]
    scale = m["scale_nm"]
    t0 = time.perf_counter()
    lat, p, half, sm, pk, centres = locate(imgs[ref], scale, tnm)
    noise = [core.estimate_channel_noise(im) for im in imgs]
    stack = np.stack([core.extract_patches(im / s, centres, half, None)[0] for im, s in zip(imgs, noise)], axis=1)
    basis = core.patch_basis(stack, backend="cpu", poisson=False)
    k = k_fixed or int(basis["k_auto"] or min(len(basis["S"]), 36))
    rec = core.reconstruct_at_k(basis, k)
    window = core.make_window(2 * half + 1)
    py = [core.reassemble(imgs[0].shape, centres, np.ascontiguousarray(rec[:, c]), window)[0] * noise[c]
          for c in range(len(imgs))]
    py_s = time.perf_counter() - t0
    ex = exact_basis(stack, False) if stack.shape[1] * stack.shape[2] * stack.shape[3] <= 12000 else None
    paths = ",".join(str(OUT / f"multi{i}.f32") for i in indices)
    prefix = OUT / ("pm_" + "_".join(map(str, indices)))
    r = tool("patch", paths, w, h, scale, prefix, f"template_nm={tnm}", f"k={k}", f"peak_channel={ref}")[0]
    out = {"channels": [m["channels"][i] for i in indices], "half": half, "n_patches": len(centres), "python_s": round(py_s, 2),
           "python_k": k, "rust_s_4t": r["seconds"], "rust_k_auto": r["k_auto"], "rust_patches": r["n_patches"],
           "noise_python": [round(float(v), 4) for v in noise], "noise_rust": [round(float(v), 4) for v in r["noise"]]}
    vs_py, vs_ex = [], []
    ex_rec = core.reconstruct_at_k(ex, k) if ex is not None else None
    for c in range(len(imgs)):
        rs = np.fromfile(f"{prefix}_ch{c}.f32", np.float32).reshape(h, w)
        vs_py.append(round(nrmse(rs, py[c], imgs[c]), 6))
        if ex_rec is not None:
            d, _ = core.reassemble(imgs[0].shape, centres, np.ascontiguousarray(ex_rec[:, c]), window)
            vs_ex.append(round(nrmse(rs, d * noise[c], imgs[c]), 6))
    out["vs_python_nrmse"] = vs_py
    out["vs_exact_nrmse"] = vs_ex
    print(json.dumps(out), flush=True)
    return out


CASES = {
    "haadf": lambda: single("haadf4k", 1.0),
    "bf": lambda: single("bf4k", 1.0),
    "small": lambda: single("haadf4k", 0.5),
    "subpix": lambda: single("haadf4k", 1.0, subpix=True),
    "passes": lambda: single("haadf4k", 1.0, passes=2),
    "fine": lambda: single("w_15mx", 0.5),
    "haadf_k12": lambda: single("haadf4k", 1.0, k_fixed=12),
    "bf_k12": lambda: single("bf4k", 1.0, k_fixed=12),
    "small_k12": lambda: single("haadf4k", 0.5, k_fixed=12),
    "subpix_k12": lambda: single("haadf4k", 0.5, subpix=True, k_fixed=12),
    "passes_k12": lambda: single("haadf4k", 1.0, k_fixed=12, passes=2),
    "fine_k12": lambda: single("w_15mx", 0.5, k_fixed=12),
    "multi3_k10": lambda: multi([4, 1, 6], 0.6, k_fixed=10),
    "multi2": lambda: multi([4, 2], 0.6),      # HAADF + filtered iDPC
    "multi3": lambda: multi([4, 1, 6], 0.6),   # HAADF + two DF segments
}
for case in sys.argv[1:]:
    r = CASES[case]()
    with open(OUT / "patch_results.jsonl", "a") as f:
        f.write(json.dumps({"case": case, **r}) + chr(10))
