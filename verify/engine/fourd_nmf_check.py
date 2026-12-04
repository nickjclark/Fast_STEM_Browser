"""Compare the 4D NMF that `fourd_reduce_check` wrote (DUMP=<folder>) with HyperSpy's NMF of the
same Poisson-scaled matrix.

    python -I fourd_nmf_check.py <4D file saved by HyperSpy (.hdf5/.hspy)> <folder>

The file's scan is binned as the dump says (its patterns cropped to a whole number of bins) and
its mask (`data/mask`, if there is one) leaves out every binned pixel it touches, as the program
does. For each `nmf_<k>_bin<b>` in the folder: both misfits (in counts and Poisson-scaled), and
the correlations of the components matched one to one. HyperSpy's results are kept in the folder
(`hyperspy_nmf_<k>_bin<b>.npz`) for the next run.
"""
import glob
import os
import re
import sys

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

path, out = sys.argv[1], sys.argv[2]
f = h5py.File(path, "r")
raw = f["Experiments/__unnamed__/data"]
mask = f["data/mask"][()] if "data/mask" in f else None


def corr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-30
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-30
    return a @ b.T


for info in sorted(glob.glob(os.path.join(out, "nmf_*_bin*.txt"))):
    name = os.path.basename(info)[:-4]
    k, b = map(int, re.match(r"nmf_(\d+)_bin(\d+)", name).groups())
    text = open(info).read()
    det = [int(v) for v in re.search(r"det \[(\d+), (\d+)\]", text).groups()]
    sy, sx = raw.shape[:2]
    data = raw[:, :, : det[0] * b, : det[1] * b].astype(np.float64)
    data = data.reshape(sy, sx, det[0], b, det[1], b).sum((3, 5))
    n, p = sy * sx, det[0] * det[1]
    left_out = np.zeros(p, bool) if mask is None else mask[: det[0] * b, : det[1] * b].reshape(det[0], b, det[1], b).any((1, 3)).ravel()
    keep = ~left_out
    a = data.reshape(n, p)[:, keep]
    rows, cols = a.sum(1), a.sum(0)
    scale = np.sqrt(np.outer(np.where(rows > 0, rows, 1), np.where(cols > 0, cols, 1)))

    def misfits(model):
        m = model[:, keep]
        return np.linalg.norm(a - m) / np.linalg.norm(a), np.linalg.norm((a - m) / scale) / np.linalg.norm(a / scale)

    maps = np.fromfile(os.path.join(out, name + "_maps.f32"), "<f4").reshape(k, n).astype(np.float64)
    patterns = np.fromfile(os.path.join(out, name + "_patterns.f32"), "<f4").reshape(k, p).astype(np.float64)
    kept = os.path.join(out, "hyperspy_" + name + ".npz")
    if not os.path.exists(kept):
        import hyperspy.api as hs

        hs.set_log_level("ERROR")
        s = hs.signals.Signal2D(data)
        s.decomposition(algorithm="NMF", output_dimension=k, normalize_poissonian_noise=True, signal_mask=left_out.reshape(det), print_info=False)
        np.savez(kept, factors=s.learning_results.factors.T, loadings=s.learning_results.loadings.T)
    hs_ = np.load(kept)
    factors, loadings = hs_["factors"], hs_["loadings"]
    ours, theirs = misfits(maps.T @ patterns), misfits(loadings.T @ factors)
    cp = corr(patterns[:, keep], factors[:, keep])
    i, j = linear_sum_assignment(-cp)
    cm = corr(maps, loadings)
    pc = np.array([cp[x, y] for x, y in zip(i, j)])
    mc = np.array([cm[x, y] for x, y in zip(i, j)])
    print(f"{name}: misfit in counts {ours[0]:.5f} (HyperSpy {theirs[0]:.5f}), Poisson-scaled {ours[1]:.5f} (HyperSpy {theirs[1]:.5f})")
    print(f"  matched patterns: least {pc.min():.3f}, median {np.median(pc):.3f}; maps: least {mc.min():.3f}, median {np.median(mc):.3f}")
