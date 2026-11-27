"""Compare each filter's output (written by the layers_dump example) with scipy, numpy and
scikit-image. Usage: python check_filters.py <folder written by layers_dump>

Prints, for each filter, the largest and the RMS difference as a fraction of the image's
value range."""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.exposure import equalize_adapthist
from skimage.restoration import denoise_nl_means, rolling_ball

W, H = 512, 384
d = Path(sys.argv[1])


def load(name):
    return np.fromfile(d / f"{name}.f32", dtype=np.float32).reshape(H, W)


img = load("input")
span = float(img.max() - img.min())
results = []


def check(name, ref, margin=0):
    got = load(name).astype(np.float64)
    ref = np.asarray(ref, np.float64)
    if margin:
        got, ref = got[margin:-margin, margin:-margin], ref[margin:-margin, margin:-margin]
    e = np.abs(got - ref) / span
    results.append((name, float(e.max()), float(np.sqrt((e**2).mean()))))


for s in (0.7, 2.0, 20.0):
    check(f"gaussian_{s:g}", ndi.gaussian_filter(img, s, mode="reflect", truncate=4.0))
for r in (1, 2, 5):
    check(f"median_{r}", ndi.median_filter(img, size=2 * r + 1, mode="reflect"))

med = ndi.median_filter(img, size=3)
dev = np.abs(img - med)
thr = 8.0 * max(float(np.median(dev)), 1e-12)
check("despike", np.where(dev > thr, med, img))

check("sobel", np.hypot(ndi.sobel(img.astype(np.float64), 0), ndi.sobel(img.astype(np.float64), 1)))

# Local entropy, by brute force.
step = max(img.size >> 18, 1)
s = np.sort(img.ravel()[::step])
lo, hi = s[int((s.size - 1) * 0.001)], s[int((s.size - 1) * 0.999)]
q = np.clip(((img - lo) * (256.0 / (hi - lo))).astype(np.int32), 0, 255)
r = 4
win = np.lib.stride_tricks.sliding_window_view(np.pad(q, r, mode="symmetric"), (2 * r + 1, 2 * r + 1))
ent = np.zeros((H, W))
for y in range(H):
    for x in range(W):
        c = np.bincount(win[y, x].ravel())
        c = c[c > 0] / win[y, x].size
        ent[y, x] = -(c * np.log2(c)).sum()
got = load("entropy")
results.append(("entropy (bits)", float(np.abs(got - ent).max()), float(np.sqrt(((got - ent) ** 2).mean()))))


# Band-pass: FFT of the image mirrored in both directions, cropped back.
def band(fine, coarse, shape, n=3):
    m = np.block([[img, img[:, ::-1]], [img[::-1], img[::-1, ::-1]]]).astype(np.float64)
    fy = np.fft.fftfreq(2 * H)[:, None]
    fx = np.fft.fftfreq(2 * W)[None, :]
    f2 = fx**2 + fy**2
    f2[0, 0] = 1e-30
    if shape == "bw3":
        g = np.ones_like(f2)
        if fine:
            g /= np.sqrt(1 + (f2 * fine**2) ** n)
        if coarse:
            g /= np.sqrt(1 + (1 / (f2 * coarse**2)) ** n)
    else:
        keep = np.exp(-np.log(2) * f2 * fine**2) if fine else 1.0
        drop = np.exp(-np.log(2) * f2 * coarse**2) if coarse else 0.0
        g = keep - drop
    g[0, 0] = 1
    return np.fft.ifft2(np.fft.fft2(m) * g).real[:H, :W]


for nm in ("bw3", "gauss"):
    check(f"band_low_{nm}", band(6.0, None, nm))
    check(f"band_high_{nm}", band(None, 60.0, nm))
    check(f"band_band_{nm}", band(6.0, 60.0, nm))


# FFT filters: periodic-plus-smooth split, then the full complex FFT.
def per_smooth(u):
    u = u.astype(np.float64)
    v = np.zeros_like(u)
    a = u[-1, :] - u[0, :]
    v[0, :] += a
    v[-1, :] -= a
    b = u[:, -1] - u[:, 0]
    v[:, 0] += b
    v[:, -1] -= b
    cx = 2 * np.cos(2 * np.pi * np.arange(W) / W)
    cy = 2 * np.cos(2 * np.pi * np.arange(H) / H)
    den = cx[None, :] + cy[:, None] - 4
    den[0, 0] = 1
    S = np.fft.fft2(v) / den
    S[0, 0] = 0
    sm = np.fft.ifft2(S).real
    return u - sm, sm


p, sm = per_smooth(img)
F = np.fft.fft2(p)
S_ = max(W, H)
kx = np.minimum(np.arange(W), W - np.arange(W))[None, :] * (S_ / W)
ky = np.minimum(np.arange(H), H - np.arange(H))[:, None] * (S_ / H)
ring = (np.sqrt(kx**2 + ky**2) + 0.5).astype(int)
nr = ring.max() + 1
notdc = np.ones_like(ring, bool)
notdc[0, 0] = False


def rmean(v, mask=None):
    m = notdc if mask is None else (notdc & mask)
    n = np.bincount(ring[m], minlength=nr).astype(float)
    t = np.bincount(ring[m], weights=v[m], minlength=nr)
    return np.where(n > 0, t / np.maximum(n, 1), 0.0)


A = np.abs(F)
P = A**2
m = rmean(P)
for _ in range(2):
    t = rmean(P, P < 4 * m[ring])
    m = np.where(t > 0, t / 0.9254, m)
g = np.maximum(A - np.sqrt(np.pi / 4 * m)[ring], 0) / np.maximum(A, 1e-30)
g[0, 0] = 1
check("absf", np.fft.ifft2(F * g).real + sm)

g = np.maximum(P - m[ring], 0) / np.maximum(P, 1e-30)
g[0, 0] = 1
check("wiener", np.fft.ifft2(F * g).real + sm)

# The FFT peak mask keeps spots chosen by hand, so it has no automatic result to compare here.


# Flatten.
def poly_flat(order):
    s = max(1, min(H, W) // 128)
    sub = img[::s, ::s].astype(np.float64)
    Ys, Xs = np.mgrid[0:H:s, 0:W:s]
    xn, yn = 2 * Xs.ravel() / (W - 1) - 1, 2 * Ys.ravel() / (H - 1) - 1
    terms = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
    A_ = np.column_stack([xn**i * yn**j for i, j in terms])
    coef, *_ = np.linalg.lstsq(A_, sub.ravel(), rcond=None)
    Y, X = np.mgrid[0:H, 0:W]
    xf, yf = 2 * X / (W - 1) - 1, 2 * Y / (H - 1) - 1
    pl = sum(c * xf**i * yf**j for c, (i, j) in zip(coef, terms)).astype(np.float32)
    return img - pl + np.float32(pl.mean())


def python_app_flatten():
    h, w = img.shape
    s = max(1, min(h, w) // 128)
    sub = img[::s, ::s].astype(np.float64)
    Ys, Xs = np.mgrid[0:h:s, 0:w:s]
    A_ = np.column_stack([Xs.ravel(), Ys.ravel(), np.ones(sub.size)])
    coef, *_ = np.linalg.lstsq(A_, sub.ravel(), rcond=None)
    Y, X = np.mgrid[0:h, 0:w]
    plane = (coef[0] * X + coef[1] * Y + coef[2]).astype(np.float32)
    return img - plane + np.float32(plane.mean())


check("flatten_plane", python_app_flatten())
check("flatten_poly3", poly_flat(3))

# Rolling ball: the first pass against skimage, the whole opening against a brute-force one.
check("ball_erode_15", rolling_ball(img.astype(np.float64), radius=15))


def opening(radius, shape_margin):
    c = int(np.ceil(radius))
    yy, xx = np.mgrid[-c : c + 1, -c : c + 1]
    d2 = xx**2 + yy**2
    fp = d2 <= radius**2
    height = np.sqrt(np.maximum(radius**2 - d2, 0)) - radius  # top of the ball is 0
    e = rolling_ball(img.astype(np.float64), radius=radius)
    return ndi.grey_dilation(e, footprint=fp, structure=np.where(fp, height, 0), mode="nearest")


check("ball_open_10", opening(10, 10), margin=11)
check("ball_open_40", opening(40, 40), margin=41)

# CLAHE and non-local means.
norm = (img.astype(np.float64) - img.min()) / (img.max() - img.min())
ref = equalize_adapthist(norm, kernel_size=(48, 64), clip_limit=0.01, nbins=256)
got = load("clahe")
results.append(("clahe (0 to 1)", float(np.abs(got - ref).max()), float(np.sqrt(((got - ref) ** 2).mean()))))

sigma = float((d / "sigma.txt").read_text())
h_nlm = 0.8 * sigma
P_ = 16
pad = np.pad(img.astype(np.float64), P_, mode="symmetric")
acc, wts = np.zeros_like(pad), np.zeros_like(pad)
for dy in range(-5, 6):
    for dx in range(-5, 6):
        o = np.roll(pad, (-dy, -dx), (0, 1))
        D = ndi.uniform_filter((pad - o) ** 2 - 2 * sigma**2, size=5, mode="nearest")
        g = np.where(D / h_nlm**2 <= 5, np.exp(-np.maximum(D, 0) / h_nlm**2), 0.0)
        acc += g * o
        wts += g
check("nlm", (acc / wts)[P_:-P_, P_:-P_], margin=12)
# skimage's fast mode measures a 4 x 4 window for patch size 5, so it is compared separately.
ref = denoise_nl_means(img.astype(np.float64), patch_size=5, patch_distance=5, h=h_nlm, sigma=sigma, fast_mode=True, preserve_range=True)
e = np.abs(load("nlm").astype(np.float64) - ref)[12:-12, 12:-12] / span
results.append(("nlm vs skimage fast", float(e.max()), float(np.sqrt((e**2).mean()))))

# Window shapes.
def disk(r):
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return x**2 + y**2 <= r**2


check("median_circle_3", ndi.median_filter(img, footprint=disk(3), mode="reflect"))
med = ndi.median_filter(img, footprint=disk(2), mode="reflect")
dev = np.abs(img - med)
thr = 8.0 * max(float(np.median(dev)), 1e-12)
check("despike_circle_2", np.where(dev > thr, med, img))
q64 = np.clip(((img - lo) * (64.0 / (hi - lo))).astype(np.int32), 0, 63)
win64 = np.lib.stride_tricks.sliding_window_view(np.pad(q64, 4, mode="symmetric"), (9, 9))
fp = disk(4)
yy, xx = np.mgrid[-4:5, -4:5]
gw = np.exp(-(xx**2 + yy**2) / (2 * (9 / 4) ** 2)).ravel()
ec, eg = np.zeros((H, W)), np.zeros((H, W))
for y in range(H):
    for x in range(W):
        c = np.bincount(win64[y, x][fp])
        c = c[c > 0] / fp.sum()
        ec[y, x] = -(c * np.log2(c)).sum()
        c = np.bincount(win64[y, x].ravel(), weights=gw)
        c = c[c > 0] / gw.sum()
        eg[y, x] = -(c * np.log2(c)).sum()
for name, ref in (("entropy_circle", ec), ("entropy_gauss", eg)):
    got = load(name)
    results.append((name + " (bits)", float(np.abs(got - ref).max()), float(np.sqrt(((got - ref) ** 2).mean()))))

# Non-local means with Gaussian-weighted patches and a circular search area.
g1 = np.exp(-((np.arange(5) - 2.0) ** 2) / (2 * (5 / 3) ** 2))
kern = np.outer(g1, g1)
kern /= kern.sum()
acc, wts = np.zeros_like(pad), np.zeros_like(pad)
for dy in range(-5, 6):
    for dx in range(-5, 6):
        if dx * dx + dy * dy > 25:
            continue
        o = np.roll(pad, (-dy, -dx), (0, 1))
        D = ndi.correlate((pad - o) ** 2, kern, mode="nearest") - 2 * sigma**2
        g = np.where(D / h_nlm**2 <= 5, np.exp(-np.maximum(D, 0) / h_nlm**2), 0.0)
        acc += g * o
        wts += g
check("nlm_shaped", (acc / wts)[P_:-P_, P_:-P_], margin=12)

print(f"{'filter':24s} {'max diff':>11s} {'RMS diff':>11s}   (fraction of the image's value range)")
for n, a, b in results:
    print(f"{n:24s} {a:11.2e} {b:11.2e}")
