"""Compare the EDS (Velox stream) and DM spectrum-image readers with RosettaSciIO / HyperSpy.

    python spectrum_files_check.py <folder written by spectrum_files_check>

Reads `index.json` and the spectra the Rust program wrote, loads each file with HyperSpy
(EDS: every frame and detector summed, as RosettaSciIO does by default), and prints the axes
and the largest differences.
"""
import json
import sys
from pathlib import Path

import numpy as np
import hyperspy.api as hs


def load(path, eds):
    if eds:
        found = hs.load(path, select_type="spectrum_image", sum_frames=True, sum_EDS_detectors=True)
        found = found if isinstance(found, list) else [found]
        return [s for s in found if s.axes_manager.signal_dimension == 1 and s.axes_manager.navigation_dimension == 2][0]
    return hs.load(path)


def main(folder):
    folder = Path(folder)
    for item in json.loads((folder / "index.json").read_text()):
        k = item["index"]
        s = load(item["file"], item["eds"])
        data = np.asarray(s.data, dtype=np.float64)  # (y, x, energy)
        ax = s.axes_manager.signal_axes[0]
        nav = s.axes_manager.navigation_axes
        print(f"[{k}] {Path(item['file']).name}")
        print(f"  size  ours {item['nx']} x {item['ny']} x {item['ne']}, HyperSpy {data.shape[1]} x {data.shape[0]} x {data.shape[2]}")
        print(f"  axis  ours {item['offset']} + {item['dispersion']} {item['unit']}, HyperSpy {ax.offset} + {ax.scale} {ax.units}")
        print(f"  pixel ours {item['dx']} {item['space_unit']}, HyperSpy {nav[0].scale} {nav[0].units}")
        def read(name):
            return np.fromfile(folder / f"{k}_{name}.f64", dtype=np.float64)
        total = data.sum(axis=(0, 1))
        ours = read("sum")
        print(f"  sum spectrum: total ours {ours.sum():.6g}, HyperSpy {total.sum():.6g}, largest difference {np.abs(ours - total).max():.3g}")
        for i, (x, y) in enumerate(item["pixels"]):
            d = np.abs(read(f"px{i}") - data[y, x]).max()
            print(f"  pixel ({x}, {y}): counts {data[y, x].sum():.6g}, largest difference {d:.3g}")
        a, b = item["window"]
        win = data[:, :, a:b].sum(axis=2).ravel()
        print(f"  window channels {a}-{b}: largest difference {np.abs(read('window') - win).max():.3g} (image total {win.sum():.6g})")
        x, y, w, h = item["rect"]
        rect = data[y:y + h, x:x + w].sum(axis=(0, 1))
        print(f"  rectangle {w} x {h} at ({x}, {y}): largest difference {np.abs(read('rect') - rect).max():.3g}")


if __name__ == "__main__":
    main(sys.argv[1])
