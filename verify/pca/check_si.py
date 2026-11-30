"""Spectrum-image PCA: compare with HyperSpy decomposition(normalize_poissonian_noise=True)."""
import json
import sys
import time

import hyperspy.api as hs
import numpy as np

from common import OUT, tool

hs.set_log_level("ERROR")
meta = json.loads((OUT / "meta.json").read_text())
KEEP = 32


def nrmse(a, b, ref):
    return float(np.sqrt(np.mean((a.astype(np.float64) - b) ** 2)) / ref.std())


def compare(tag, path, data, solvers=("exact", "randomized")):
    ny, nx, ne = data.shape
    s = hs.signals.Signal1D(data.astype(np.float64))
    t0 = time.perf_counter()
    s.decomposition(normalize_poissonian_noise=True, algorithm="SVD", svd_solver="full", output_dimension=None, print_info=False)
    hs_s = time.perf_counter() - t0
    lr = s.learning_results
    sv = np.sqrt(lr.explained_variance * ny * nx)
    factors = lr.factors                                     # (ne, K)
    loadings = lr.loadings                                   # (ny*nx, K)
    out = {"cube": tag, "shape": [ny, nx, ne], "hyperspy_s": round(hs_s, 2), "hyperspy_elbow": int(lr.number_significant_components)}
    models = {}
    for k in (3, 10, 25):
        models[k] = (loadings[:, :k] @ factors[:, :k].T).reshape(ny, nx, ne)
    for solver in solvers:
        prefix = OUT / f"si_{tag}_{solver}"
        r = tool("si", path, "u16", nx, ny, ne, prefix, f"keep={KEEP}", f"exact={'true' if solver == 'exact' else 'false'}",
                 "rebuild=3,10,25", "memory_mb=2048")[0]
        rv = np.fromfile(f"{prefix}_sv.f64", np.float64)
        n = min(len(rv), len(sv))
        rel = np.abs(rv[:n] - sv[:n]) / sv[0]
        top = min(KEEP, n)
        maps = np.fromfile(f"{prefix}_maps.f32", np.float32).reshape(KEEP, ny * nx)
        spectra = np.fromfile(f"{prefix}_spectra.f32", np.float32).reshape(KEEP, ne)
        cs, cm, sign_ok = [], [], []
        for c in range(KEEP):
            a, b = spectra[c].astype(np.float64), factors[:, c]
            cs.append(abs(a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
            a2, b2 = maps[c].astype(np.float64), loadings[:, c]
            cm.append(abs(a2 @ b2) / max(np.linalg.norm(a2) * np.linalg.norm(b2), 1e-30))
            sign_ok.append(bool((a @ b) > 0))
        res = {"seconds": r["seconds"], "peak_mb": r["peak_mb"], "components_computed": r["components_computed"],
               "suggested_k": r["suggested_k"], "from_noise_edge": r["from_noise_edge"], "above_noise_edge": r["above_noise_edge"], "elbow": r["elbow"],
               "sv_max_rel_err_top32": float((np.abs(rv[:top] - sv[:top]) / sv[:top]).max()),
               "sv_max_err_all_rel_to_first": float(rel.max()),
               "worst_spectrum_match_top10": float(1 - min(cs[:10])), "worst_map_match_top10": float(1 - min(cm[:10])),
               "worst_spectrum_match_top32": float(1 - min(cs)), "worst_map_match_top32": float(1 - min(cm)),
               "same_sign_top10": int(sum(sign_ok[:10]))}
        for k, model in models.items():
            rb = np.fromfile(f"{prefix}_rebuild{k}.f32", np.float32).reshape(ny, nx, ne)
            res[f"rebuild_nrmse_k{k}"] = nrmse(rb, model, data)
            del rb
            (OUT / f"{prefix.name}_rebuild{k}.f32").unlink()
        out[solver] = res
    print(json.dumps(out), flush=True)
    return out


def save(r):
    with open(OUT / "si_results.jsonl", "a") as f:
        f.write(json.dumps(r) + chr(10))


case = sys.argv[1]
if case != "synth":
    m = meta[case]
    path = OUT / f"{case}.u16"
    d = np.fromfile(path, np.uint16).reshape(m["ny"], m["nx"], m["ne"])
    save(compare(case, path, d))
    raise SystemExit

# A cube whose true number of components is known.
rng = np.random.default_rng(3)
ny, nx, ne, rank = 64, 64, 512, 4
yy, xx = np.mgrid[:ny, :nx] / 64.0
maps = [0.55 + 0.45 * np.sin(2 * np.pi * (k + 1) * (0.7 * xx + 0.4 * yy) + k) for k in range(rank)]
peaks = [2 + 40 * np.exp(-0.5 * ((np.arange(ne) - (k + 0.7) / (rank + 0.4) * ne) / (ne / (18 + 3 * k))) ** 2) for k in range(rank)]
mean = sum(m_[..., None] * p_[None, None, :] for m_, p_ in zip(maps, peaks))
d = rng.poisson(mean).astype(np.uint16)
path = OUT / "synth_rank4.u16"
d.tofile(path)
save(compare("synth_rank4", path, d))
path.unlink()
