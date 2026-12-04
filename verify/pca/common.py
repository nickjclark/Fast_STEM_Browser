"""Shared helpers for the checks. Large files go to OUT, outside Dropbox."""
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")

OUT = Path(tempfile.gettempdir()) / "pca_core_out"
OUT.mkdir(parents=True, exist_ok=True)
PROJECTS = Path(__file__).resolve().parents[3]
PATCH_SRC = PROJECTS / "Patch_PCA_denoise" / "src"
TOOL = Path(os.environ.get("CARGO_TARGET_DIR", r"C:\STEM Viewer\build")) / "release" / "fsb_devtools.exe"


def is_online_only(path) -> bool:
    a = ctypes.windll.kernel32.GetFileAttributesW(str(path))
    return a == 0xFFFFFFFF or bool(a & (0x400000 | 0x40000 | 0x1000))


def require_local(path):
    if is_online_only(path):
        raise SystemExit(f"online-only or missing, not opening: {path}")
    return path


def tool(*args):
    r = subprocess.run([str(TOOL), "pca_tool", *map(str, args)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"pca_tool failed: {r.stderr[-1500:]}")
    return [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]


def python_core():
    if str(PATCH_SRC) not in sys.path:
        sys.path.insert(0, str(PATCH_SRC))
    from patch_pca import core
    return core
