"""One full 4096 px patch-PCA run against the Python app, at the same number of components."""
import json
import time

import numpy as np

from common import OUT, python_core, tool

core = python_core()
m = json.loads((OUT / "meta.json").read_text())["haadf4k"]
img = np.fromfile(OUT / "haadf4k.f32", np.float32).reshape(m["h"], m["w"])
t = time.perf_counter()
py, k = core.denoise_auto(img, m["scale_nm"], k=12, template_nm=1.0)
py_s = time.perf_counter() - t
r = tool("patch", OUT / "haadf4k.f32", m["w"], m["h"], m["scale_nm"], OUT / "full4k", "k=12")[0]
rs = np.fromfile(OUT / "full4k_ch0.f32", np.float32).reshape(img.shape)
e = float(np.sqrt(np.mean((rs.astype(np.float64) - py) ** 2)) / img.std())
print(json.dumps({"python_s": round(py_s, 2), "rust_s_4t": r["seconds"], "k": k, "patches": r["n_patches"], "nrmse": e, "rust_peak_mb": r["peak_mb"]}))
(OUT / "full4k_ch0.f32").unlink()
