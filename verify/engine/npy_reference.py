"""Write numpy's reading of a folder of .npy files, for crates/engine/tests/reading/npy.rs to compare with
the viewer's.

    python -I engine/npy_reference.py <folder>
    NPY_TEST_DIR=<folder> cargo test -p fsb_engine --test npy

Also writes, in <folder>/written_by_numpy, arrays of every number type the viewer reads, in both
byte orders and in C and Fortran order, in 2, 3 and 4 dimensions. Files kept online only are
skipped (reading them would download them). For each file, reference.json holds its shape, its
sum and some values at random places, or why numpy itself can't give numbers.
"""
import json
import os
import sys

import numpy as np

OFFLINE = 0x400000 | 0x1000 | 0x40000


def local(p):
    st = os.stat(p)
    return not (getattr(st, "st_file_attributes", 0) & OFFLINE)


def written(folder):
    out = os.path.join(folder, "written_by_numpy")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1)
    types = ["u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8"]
    shapes = [(17, 23), (3, 9, 11), (5, 7, 300), (4, 3, 6, 5)]
    for t in types:
        for end in "<>":
            for order in "CF":
                for shape in shapes:
                    dt = np.dtype(end + t if t not in ("u1", "i1") else t)
                    a = rng.integers(0, 100, size=shape).astype(dt)
                    a = np.asfortranarray(a) if order == "F" else np.ascontiguousarray(a)
                    name = f"{t}_{'le' if end == '<' else 'be'}_{order}_{len(shape)}d.npy"
                    np.save(os.path.join(out, name), a)
    np.save(os.path.join(out, "objects.npy"), np.array([{"a": 1}, None], dtype=object), allow_pickle=True)
    np.save(os.path.join(out, "complex.npy"), np.ones((4, 4), np.complex64))


def main(folder):
    written(folder)
    rng = np.random.default_rng(2)
    ref = {}
    for dp, _, names in os.walk(folder):
        for n in names:
            if not n.lower().endswith(".npy"):
                continue
            p = os.path.join(dp, n)
            if not local(p):
                continue
            rel = os.path.relpath(p, folder).replace(os.sep, "/")
            try:
                a = np.load(p, mmap_mode="r", allow_pickle=False)
            except ValueError as e:
                ref[rel] = {"refused": str(e)}
                continue
            if a.dtype.kind not in "biuf" or a.dtype.itemsize > 8 or a.dtype == np.float16:
                ref[rel] = {"refused": str(a.dtype)}
                continue
            points = []
            if a.size:
                for _ in range(8):
                    i = tuple(int(rng.integers(0, s)) for s in a.shape)
                    points.append([list(i), float(a[i])])
            ref[rel] = {"shape": list(a.shape), "dtype": a.dtype.str, "fortran": bool(a.flags.f_contiguous and not a.flags.c_contiguous),
                        "sum": float(np.asarray(a, dtype=np.float64).sum()), "points": points}
    with open(os.path.join(folder, "reference.json"), "w", encoding="utf-8", newline="") as f:
        json.dump(ref, f, indent=1)
    print(len(ref), "files")


if __name__ == "__main__":
    main(sys.argv[1])
