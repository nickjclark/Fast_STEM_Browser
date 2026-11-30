"""Compare what the `spectrum_check` program (crates/devtools) wrote with velox_emd.py and HyperSpy.

    python -I spectrum_check.py <HS_load folder> <output folder of spectrum_check>

Files marked online-only are skipped. Nothing is written to the HS_load folder.
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])

import h5py  # noqa: E402
import hyperspy.api as hs  # noqa: E402
import numpy as np  # noqa: E402
import velox_emd  # noqa: E402

hs.set_log_level("ERROR")
OUT = sys.argv[2]
ONLINE_ONLY = 0x400000 | 0x40000 | 0x1000


def f64(name):
    return np.fromfile(os.path.join(OUT, name), np.float64)


def f32(name):
    return np.fromfile(os.path.join(OUT, name), np.float32)


def worst(a, b):
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def match(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return abs(a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30), bool(a @ b > 0)


def check_signal(s, ref, cube):
    t = s["tag"]
    axes = {a["name"]: a for a in ref["axes"]}
    e = axes["Energy loss"]
    r = {"title": s["title"], "shape": [s["ny"], s["nx"], s["ne"]]}
    bad = []
    if list(cube.shape) != r["shape"]:
        bad.append("shape")
    if s["offset"] != e["offset"] or s["dispersion"] != e["scale"] or s["ne"] != e["size"]:
        bad.append("energy axis")
    if s["title"].split(" EELS ")[-1] != ref["metadata"]["General"]["title"].split(" EELS ")[-1]:
        bad.append("title")
    tem = ref["metadata"]["Acquisition_instrument"]["TEM"]
    if s["beam_kv"] != tem.get("beam_energy"):
        bad.append("beam")
    if s["exposure_s"] != tem["Detector"]["EELS"].get("exposure"):
        bad.append("exposure")
    cm = tem["Detector"]["EELS"].get("collection_angle")
    if (s["collection_mrad"] is None) != (cm is None) or (cm is not None and abs(s["collection_mrad"] - cm) > 1e-9):
        bad.append("collection angle")
    fo = s["field_over_size"]
    if fo is not None and (abs(fo[0] - axes["x"]["scale"]) > 1e-9 or abs(fo[1] - axes["y"]["scale"]) > 1e-9):
        bad.append("field-over-size")
    r["pixel_nm"] = [s["dx"], s["dy"]]
    r["velox_emd_pixel_nm"] = [axes["x"]["scale"], axes["y"]["scale"]]
    r["spatial_source"] = s["spatial_source"]

    ne = s["ne"]
    sp = f64(f"{t}_spectra.f64").reshape(3, ne)
    r["spectra_max_diff"] = max(worst(sp[i], cube[y, x]) for i, (x, y) in enumerate(s["points"]))
    x, y, w, h = s["rect"]
    r["rect_sum_max_diff"] = worst(f64(f"{t}_rect.f64"), cube[y:y + h, x:x + w].sum((0, 1), dtype=np.float64))
    r["total_max_diff"] = worst(f64(f"{t}_total.f64"), cube.sum((0, 1), dtype=np.float64))
    wd = 0.0
    for i, (a, b) in enumerate(s["windows"]):
        wd = max(wd, worst(f64(f"{t}_win{i}.f64").reshape(s["ny"], s["nx"]), cube[..., a:b].sum(-1, dtype=np.float64)))
    r["window_max_diff"] = wd
    a, b = s["odd_window"]
    r["sparse_exact_window_max_diff"] = worst(f64(f"{t}_oddwin.f64").reshape(s["ny"], s["nx"]), cube[..., a:b].sum(-1, dtype=np.float64))

    # PCA on the crop, against HyperSpy's full SVD.
    cx, cy, cw, ch = s["crop"]
    crop = cube[cy:cy + ch, cx:cx + cw].astype(np.float64)
    sig = hs.signals.Signal1D(crop.copy())
    t0 = time.perf_counter()
    sig.decomposition(normalize_poissonian_noise=True, algorithm="SVD", svd_solver="full", output_dimension=None, print_info=False)
    r["hyperspy_s"] = round(time.perf_counter() - t0, 2)
    lr = sig.learning_results
    sv = np.sqrt(lr.explained_variance * ch * cw)
    rv = f64(f"{t}_sv.f64")
    n = min(32, len(sv), len(rv))
    r["crop"] = [ch, cw]
    r["sv_max_rel_err_top32"] = float((np.abs(rv[:n] - sv[:n]) / sv[:n]).max())
    kept = min(10, s["kept"])
    fac = f32(f"{t}_factors.f32").reshape(kept, ne)
    loa = f32(f"{t}_loadings.f32").reshape(kept, ch * cw)
    fm = [match(fac[k], lr.factors[:, k]) for k in range(kept)]
    lm = [match(loa[k], lr.loadings[:, k]) for k in range(kept)]
    r["factor_1_minus_match_top10"] = float(1 - min(m for m, _ in fm))
    r["loading_1_minus_match_top10"] = float(1 - min(m for m, _ in lm))
    r["same_sign_top10"] = sum(1 for _, ok in fm if ok)
    model = (lr.loadings[:, :5] @ lr.factors[:, :5].T).reshape(ch, cw, ne)
    rb = f32(f"{t}_rebuilt5.f32").reshape(ch, cw, ne).astype(np.float64)
    r["rebuild5_nrmse"] = float(np.sqrt(np.mean((rb - model) ** 2)) / crop.std())
    a, b = ne // 4, ne // 2
    mw = model[..., a:b].sum(-1)
    rw = f64(f"{t}_rebuiltwin.f64").reshape(ch, cw)
    r["rebuild_window_max_rel_err"] = float(np.abs(rw - mw).max() / np.abs(mw).max())
    r["auto"] = {k: s["advice"][k] for k in ("count", "source", "noise_edge", "elbow")}
    r["hyperspy_elbow"] = int(lr.number_significant_components)
    r["ms"] = {k: round(v, 3) for k, v in s["ms"].items()}
    r["index_mb"] = round(s["index_mb"], 1)
    r["sparse"] = {"step": s["sparse_step"], "asked": s["odd_window"], "moved_to": s["sparse_moved_to"]}
    r["mismatches"] = bad
    return r


def main():
    results = []
    for rec in json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8")):
        p = rec["path"]
        if os.stat(p).st_file_attributes & ONLINE_ONLY:
            print("SKIP online-only", p)
            continue
        if "error" in rec:
            print(f"\n{os.path.basename(p)}\n  refused: {rec['error']}")
            continue
        refs = velox_emd.file_reader(p, lazy=True)
        print(f"\n{os.path.basename(p)}  ({len(refs)} cubes in velox_emd, {len(rec['signals'])} here; open {rec['open_ms']:.1f} ms)")
        if len(refs) != len(rec["signals"]):
            print("  !! different number of cubes")
        refs.sort(key=lambda d: d["axes"][2]["offset"])
        scan_images = [m for m in rec["images"] if m["simultaneous"]]
        stored = {}
        with h5py.File(p, "r") as h:
            for m in scan_images:
                stored[m["id"]] = h[f"Data/Image/{m['id']}/Data"][..., 0].astype(np.float64)
                got = f32(f"f{rec['file_index']}img{m['index']}.f32").reshape(m["h"], m["w"])
                size = None if m["pixel_size_m"] is None else (np.array(m["pixel_size_m"]) * 1e9).tolist()
                print(f"  scan image {m['name']} {m['w']}x{m['h']}: max difference {worst(got, stored[m['id']])}, pixel {size} nm, dwell {m['dwell_s']}")
        for s, ref in zip(rec["signals"], refs):
            cube = np.asarray(ref["data"].compute())
            r = check_signal(s, ref, cube)
            total = cube.sum(-1, dtype=np.float64)
            for m in scan_images:
                if (m["h"], m["w"]) == total.shape:
                    r["corr_with_scan_image"] = round(float(np.corrcoef(total.ravel(), stored[m["id"]].ravel())[0, 1]), 3)
                    if m["pixel_size_m"] is not None:
                        size = np.array(m["pixel_size_m"]) * 1e9
                        r["pixel_vs_scan_image"] = [float(s["dx"] / size[0] - 1), float(s["dy"] / size[1] - 1)]
            del cube
            results.append(r)
            print("  " + json.dumps(r))
    json.dump(results, open(os.path.join(OUT, "compared.json"), "w"), indent=1)


main()
