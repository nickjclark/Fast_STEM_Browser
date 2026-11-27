"""Reference values from n2v_stem for tests/ops.rs: the structN2V mask (masking.mask) and the DecoNoising blur
(util.gaussian_blur) on fixed inputs. Writes check/ref/. Run with a Python that has torch and numpy:

    python check/make_reference.py [path to n2v_options/src]

The inputs are made from a formula the Rust test repeats exactly, so only the outputs are stored.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parents[3] / "n2v_options" / "src"
sys.path.insert(0, str(src))
from n2v_stem.masking import blind_pixels, mask  # noqa: E402
from n2v_stem.util import gaussian_blur  # noqa: E402


def values(shape):
    """Fixed values in [-0.5, 0.5): a multiplicative hash of the flat index, exact in float32."""
    i = np.arange(int(np.prod(shape)), dtype=np.uint64)
    v = ((i * np.uint64(2654435761)) % np.uint64(2 ** 32)).astype(np.float64) / 2 ** 32 - 0.5
    return torch.from_numpy(v.astype(np.float32).reshape(shape))


out = here / "ref"
out.mkdir(exist_ok=True)

# masking: 2 crops of 96 x 96, the blind pixels fixed by a seeded generator, struct lengths 1 and 5
B, H, W = 2, 96, 96
spacing, jitter, void = 24, 8, 16
x = values((B, 1, H, W))
cases = []
for L in (1, 5):
    g = torch.Generator().manual_seed(7)
    b, r, c = blind_pixels(B, H, W, spacing, jitter, g, "cpu")
    # mask() draws its own blind pixels: give it the same generator state
    g = torch.Generator().manual_seed(7)
    xm, coords = mask(x, spacing, jitter, void, L, True, g)
    b2, r2, c2 = coords[0]
    assert torch.equal(b, b2) and torch.equal(r, r2) and torch.equal(c, c2)
    half = L // 2
    line = []
    for bb, rr, cc in zip(b.reshape(-1).tolist(), r.reshape(-1).tolist(), c.reshape(-1).tolist()):
        for d in range(-half, half + 1):
            line.append([bb, rr, cc + d, float(xm[bb, 0, rr, cc + d])])
    cases.append({"struct_length": L, "points": [[bb, rr, cc] for bb, rr, cc in
                                                  zip(b.reshape(-1).tolist(), r.reshape(-1).tolist(),
                                                      c.reshape(-1).tolist())],
                  "masked": line})
    # everything else unchanged
    keep = torch.ones_like(x, dtype=torch.bool)
    for bb, rr, cc, _ in line:
        keep[bb, 0, rr, cc] = False
    assert torch.equal(xm[keep], x[keep])
(out / "mask.json").write_text(json.dumps({"shape": [B, H, W], "spacing": spacing, "jitter": jitter, "void": void,
                                           "cases": cases}))

# blur: 2 images of 24 x 32, widths per image; radius 6 (reflect) and 30 (replicate down the columns)
B, H, W = 2, 24, 32
t = values((B, 1, H, W))
sx = torch.tensor([[1.3], [0.7]])
sy = torch.tensor([[0.9], [2.1]])
blur = []
for r in (6, 30):
    y = gaussian_blur(t, sx, sy, r)
    y.numpy().astype("<f4").tofile(out / f"blur_r{r}.bin")
    blur.append({"r": r, "file": f"blur_r{r}.bin"})
(out / "blur.json").write_text(json.dumps({"shape": [B, 1, H, W], "sx": sx.reshape(-1).tolist(),
                                           "sy": sy.reshape(-1).tolist(), "cases": blur}))
print("written to", out)
