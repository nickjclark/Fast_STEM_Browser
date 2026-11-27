"""Write reference.json for the TIFF test: tifffile's reading of each .tif/.tiff in a folder.

    python scripts/tiff_reference.py FOLDER
    TIFF_TEST_DIR=FOLDER cargo test -p browse_core --test tiff

Needs tifffile and numpy (the conda environment named in CLAUDE.md has both).
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import tifffile

folder = Path(sys.argv[1])
out = {}
for p in sorted(folder.iterdir()):
    if p.suffix.lower() not in (".tif", ".tiff"):
        continue
    with tifffile.TiffFile(p) as t:
        page = t.pages[0]
        frames = sum(1 for q in t.pages if q.shape == page.shape and q.dtype == page.dtype)
        data = page.asarray()
        if data.ndim == 3:  # colour: the first channel
            data = data[..., 0]
        r = {
            "w": int(page.shape[1]),
            "h": int(page.shape[0]),
            "frames": frames,
            "dtype": str(page.dtype),
            "sum": float(data.astype(np.float32).astype(np.float64).sum()),
            "first": [float(v) for v in data.astype(np.float32).ravel()[:8]],
        }
        xml = page.tags.get(34683)
        if xml is not None:
            x = ET.fromstring(xml.value).find("BinaryResult/PixelSize/X")
            if x is not None and x.get("unit") == "m":
                r["pixel_m"] = float(x.text)
        out[p.name] = r
(folder / "reference.json").write_text(json.dumps(out, indent=1))
print(f"{len(out)} files")
