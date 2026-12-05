"""Write the small Blosc-compressed 4D files the engine's tests read (crates/engine/tests/blosc):
every codec Blosc has, with byte shuffle, bit shuffle and none, made by c-blosc through
hdf5plugin. The tests work out the same numbers themselves.

    python -I verify/engine/blosc_files.py crates/engine/tests/blosc

Needs h5py, hdf5plugin and numpy.
"""

import os
import sys

import h5py
import hdf5plugin
import numpy as np

out = sys.argv[1]
B = hdf5plugin.Blosc
cases = [("u8_blosclz_byte", np.uint8, "blosclz", B.SHUFFLE),
         ("u16_blosclz_byte", np.uint16, "blosclz", B.SHUFFLE),
         ("u16_lz4_bit", np.uint16, "lz4", B.BITSHUFFLE),
         ("u16_lz4hc_none", np.uint16, "lz4hc", B.NOSHUFFLE),
         ("u16_snappy_byte", np.uint16, "snappy", B.SHUFFLE),
         ("u16_zlib_byte", np.uint16, "zlib", B.SHUFFLE),
         ("u32_zstd_bit", np.uint32, "zstd", B.BITSHUFFLE)]
# A scan of 2 x 3 patterns of 16 x 20: a bright disc, different at each position, on a low background.
sh, sw, h, w = 2, 3, 16, 20
y, x, r, c = np.meshgrid(np.arange(sh), np.arange(sw), np.arange(h), np.arange(w), indexing="ij")
d2 = (r - 8) ** 2 + (c - 10) ** 2
v = np.where(d2 < 36, 50 + 3 * y + x + d2, (r * c + y) % 3)
for name, t, cname, shuffle in cases:
    a = (v * {np.uint8: 1, np.uint16: 307, np.uint32: 80021}[t]).astype(t)
    p = os.path.join(out, f"blosc_{name}.hdf5")
    with h5py.File(p, "w", libver="latest") as f:
        f.create_dataset("Experiments/a/data", data=a, chunks=(1, 1, h, w), **B(cname=cname, clevel=5, shuffle=shuffle))
    with h5py.File(p, "r") as f:
        d = f["Experiments/a/data"]
        mask, raw = d.id.read_direct_chunk((1, 2, 0, 0))
        # Each frame stored compressed, with the codec asked for (LZ4HC writes LZ4's format).
        assert mask == 0 and (d[()] == a).all()
        assert raw[2] >> 5 == {"blosclz": 0, "lz4": 1, "lz4hc": 1, "snappy": 2, "zlib": 3, "zstd": 4}[cname]
        print(name, os.path.getsize(p), "bytes")
