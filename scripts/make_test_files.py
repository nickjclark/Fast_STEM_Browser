"""Write synthetic Velox-style EMD files for cases the sample data lacks: images over 8,192 px
per side, and multi-frame series. Same layout as Velox: Data/Image/<id>/Data as (rows, cols,
frames), JSON metadata as a uint8 column per frame, chunks of whole rows of one frame.

    python make_test_files.py <output folder>
"""
import json
import sys
import uuid
from pathlib import Path

import h5py
import numpy as np


def lattice(h, w, shift=(0.0, 0.0), seed=0, a=9.0):
    """Hexagonal-ish lattice plus noise, as uint16."""
    y = np.arange(h, dtype=np.float32)[:, None] + shift[0]
    x = np.arange(w, dtype=np.float32)[None, :] + shift[1]
    k = 2 * np.pi / a
    img = np.zeros((h, w), np.float32)
    for ang in (0.0, np.pi / 3, 2 * np.pi / 3):
        img += np.cos(k * (x * np.cos(ang) + y * np.sin(ang)))
    img = 20000 + 6000 * img + 4000 * np.sin(x / w * 3) * np.cos(y / h * 2)
    rng = np.random.default_rng(seed)
    img += rng.normal(0, 1500, img.shape).astype(np.float32)
    return np.clip(img, 0, 65535).astype(np.uint16)


def write(path, frames, pixel_m=2e-11, contiguous=False):
    """frames: list of 2-D uint16 arrays."""
    h, w = frames[0].shape
    n = len(frames)
    with h5py.File(path, "w") as f:
        f.create_dataset("Version", data=np.array([json.dumps({"format": "Velox", "version": "3"})], dtype=h5py.string_dtype()))
        g = f.create_group("Data/Image").create_group(uuid.uuid4().hex)
        kw = {} if contiguous else {"chunks": (min(256, h), w, 1)}
        d = g.create_dataset("Data", shape=(h, w, n), dtype="uint16", **kw)
        for i, fr in enumerate(frames):
            d[:, :, i] = fr
        md = json.dumps({
            "BinaryResult": {
                "PixelSize": {"width": str(pixel_m), "height": str(pixel_m)},
                "PixelUnitX": "m",
                "PixelUnitY": "m",
                "Detector": "HAADF",
            }
        }).encode()
        col = np.zeros((len(md) + 16, n), np.uint8)
        col[: len(md), :] = np.frombuffer(md, np.uint8)[:, None]
        g.create_dataset("Metadata", data=col)
    print(path, (h, w, n), "contiguous" if contiguous else "chunked")


def main():
    out = Path(sys.argv[1])
    (out / "large").mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    write(out / "large" / "large 16384 x 12288.emd", [lattice(12288, 16384)])
    write(out / "large" / "large 9000 x 9000.emd", [lattice(9000, 9000, seed=1)], pixel_m=5e-11)
    write(out / "large" / "normal 2048.emd", [lattice(2048, 2048, seed=2)])
    write(out / "frames" / "series 1024 x 100 frames.emd",
          [lattice(1024, 1024, shift=(0.3 * i, 0.5 * i), seed=i) for i in range(100)])
    write(out / "frames" / "series 2048 x 40 frames contiguous.emd",
          [lattice(2048, 2048, shift=(0.2 * i, -0.4 * i), seed=100 + i) for i in range(40)], contiguous=True)


if __name__ == "__main__":
    main()
