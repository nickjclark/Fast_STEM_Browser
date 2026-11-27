"""Judge the mains-noise correction on a real image with the Python proof of concept's own
measures. Usage: python check_mains.py <image.dm4> <corrected.f32 written by mains_eval>

Uses the same 50/100/150 Hz line wobble and FFT peak-power measures as
experiments/mains_noise/mains_fix.py."""
import sys
from pathlib import Path

import numpy as np
from rsciio.digitalmicrograph import file_reader

path, fixed_path = sys.argv[1], sys.argv[2]
d = file_reader(path)[0]
raw = np.asarray(d["data"], dtype=np.float64)
H, W = raw.shape
ds = d["original_metadata"]["ImageList"]["TagGroup0"]["ImageTags"]["DigiScan"]
dt = float(ds["Sample Time"]) * 1e-6
T = W * dt + float(ds["Flyback"]) * 1e-6


def norm(a):
    a = a - np.median(a)
    return np.clip(a / (np.percentile(np.abs(a), 90) or 1), -8, 8)


def line_shifts(a, R=6, SEG=8):
    cum = np.cumsum(np.vstack([np.zeros((1, W)), a]), axis=0)
    n = W // SEG
    win = np.hanning(n)
    out = np.full((H, SEG), np.nan)
    for y in range(R, H - R):
        ref = (cum[y + R + 1] - cum[y - R] - a[y]) / (2 * R)
        for j in range(SEG):
            u = a[y, j * n:(j + 1) * n]
            v = ref[j * n:(j + 1) * n]
            u2 = np.fft.rfft((u - u.mean()) * win, 2 * n)
            v2 = np.fft.rfft((v - v.mean()) * win, 2 * n)
            c = np.fft.fftshift(np.fft.irfft(u2 * np.conj(v2)))
            i = n - 12 + int(np.argmax(c[n - 12:n + 13]))
            den = c[i - 1] - 2 * c[i] + c[i + 1]
            out[y, j] = i - n + (0.5 * (c[i - 1] - c[i + 1]) / den if den else 0)
    return out


def amp_at(s, cyc):
    x = np.nanmedian(s, axis=1)
    x = np.nan_to_num(x - np.nanmean(x))
    w = np.hanning(H)
    return 2 * abs(np.sum(x * w * np.exp(-2j * np.pi * cyc * np.arange(H)))) / w.sum()


def bragg(a):
    w = np.hanning(H)[:, None] * np.hanning(W)[None, :]
    p = np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * w))) ** 2
    yy, xx = np.ogrid[-H // 2:H - H // 2, -W // 2:W - W // 2]
    p = p[(yy**2 + xx**2) > 40**2]
    top = np.partition(p, -40)[-40:]
    return top.sum() / p.sum()


def load(p):
    return np.fromfile(p, dtype=np.float32).reshape(H, W).astype(np.float64)


s0 = line_shifts(norm(raw))
b0 = bragg(raw)
cyc = {h: min((50 * h * T) % 1, 1 - (50 * h * T) % 1) for h in (1, 2, 3)}
print(f"before: line wobble 50 Hz {amp_at(s0, cyc[1]):.3f} px, 100 Hz {amp_at(s0, cyc[2]):.3f}, 150 Hz {amp_at(s0, cyc[3]):.3f}; FFT peak share {b0:.4f}")
for name, label in (("h1", "50 Hz only"), ("h2", "100 Hz only"), ("h3", "150 Hz only"), ("h13", "50 + 150 Hz"), ("h123", "50, 100, 150 Hz (those above noise)")):
    p = Path(f"{fixed_path}.{name}")
    if not p.exists():
        continue
    f = load(p)
    s1 = line_shifts(norm(f))
    b1 = bragg(f)
    print(f"{label:38s} line wobble 50 Hz {amp_at(s1, cyc[1]):.3f} px, 100 Hz {amp_at(s1, cyc[2]):.3f}, 150 Hz {amp_at(s1, cyc[3]):.3f}; FFT peak share {b1:.4f} ({100 * (b1 / b0 - 1):+.1f} %)")
