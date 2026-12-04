"""Checks files written by `roundtrip` (crates/devtools) with HyperSpy, h5py, tifffile and Pillow.

    python -B check.py <out_dir> synth | real | speed | export

Prints one line per kind of check and a final count of failures.
"""
import ctypes
import hashlib
import json
import math
import os
import re
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

# The folder holding this project and the sample-data projects beside it.
PROJECTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def is_local(path):
    a = ctypes.windll.kernel32.GetFileAttributesW(str(path))
    return a != 0xFFFFFFFF and a != -1 and not a & (0x400000 | 0x40000 | 0x1000)


class Tally:
    def __init__(self):
        self.counts = {}
        self.failures = []

    def check(self, kind, ok, detail=""):
        c = self.counts.setdefault(kind, [0, 0])
        c[0 if ok else 1] += 1
        if not ok:
            self.failures.append(f"{kind}: {detail}")

    def report(self):
        for k, (good, bad) in self.counts.items():
            print(f"{'PASS' if not bad else 'FAIL'}  {k}: {good} of {good + bad}")
        for f in self.failures[:40]:
            print("  ", f)
        n = sum(c[1] for c in self.counts.values())
        print(f"failed checks: {n}")
        return n


RESERVED = ("_sig_", "_list_", "_tuple_", "_bs_", "_datetime_", "_hspy_AxesManager_", "_ragged_shapes_", "_None_")


def clean_key(k):
    s = k.replace("/", "_").replace("\0", "_")
    if s == "":
        s = "_empty"
    if s == ".":
        s = "_dot"
    elif s == "..":
        s = "_dotdot"
    if s.startswith(RESERVED):
        s = "key" + s
    return s


def same_value(want, got, path, problems):
    """Exact comparison of a stored metadata tree against what HyperSpy returned."""
    if isinstance(want, dict):
        if not isinstance(got, dict):
            problems.append(f"{path}: expected a group, got {type(got).__name__}")
            return
        want2 = {clean_key(k): v for k, v in want.items()}
        if set(want2) != set(got):
            problems.append(f"{path}: keys differ, missing {sorted(set(want2) - set(got))[:5]}, "
                            f"extra {sorted(set(got) - set(want2))[:5]}")
        for k in set(want2) & set(got):
            same_value(want2[k], got[k], f"{path}.{k}", problems)
    elif isinstance(want, list):
        if isinstance(got, np.ndarray):
            got = got.tolist()
        if not isinstance(got, (list, tuple)) or len(got) != len(want):
            problems.append(f"{path}: list differs ({type(got).__name__})")
            return
        for i, (a, b) in enumerate(zip(want, got)):
            same_value(a, b, f"{path}[{i}]", problems)
    elif want is None:
        if not (got is None or (isinstance(got, (float, np.floating)) and math.isnan(got))):
            problems.append(f"{path}: expected None, got {got!r}")
    elif isinstance(want, bool):
        if not isinstance(got, (bool, np.bool_)) or bool(got) != want:
            problems.append(f"{path}: expected {want!r}, got {got!r} ({type(got).__name__})")
    elif isinstance(want, int):
        if not isinstance(got, (int, np.integer)) or int(got) != want:
            problems.append(f"{path}: expected {want!r}, got {got!r} ({type(got).__name__})")
    elif isinstance(want, float):
        if not isinstance(got, (float, np.floating)) or float(got) != want:
            problems.append(f"{path}: expected {want!r}, got {got!r} ({type(got).__name__})")
    elif isinstance(want, str):
        if got != want:
            problems.append(f"{path}: text differs ({str(got)[:40]!r} against {want[:40]!r})")
    else:
        problems.append(f"{path}: unhandled {type(want)}")


def load(path, **kw):
    import hyperspy.api as hs
    return hs.load(path, **kw)


def check_plain_load(t, path):
    """A saved file must open with plain hs.load."""
    import hyperspy.api as hs
    t.check("plain hs.load opens .hspy", hs.load(path) is not None, path)


def data_hash(a):
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


def as_list(x):
    return x if isinstance(x, list) else [x]


def check_signal(t, tag, s, e, folder):
    t.check(f"{tag} title", s.metadata.General.title == e["title"], f"{s.metadata.General.title!r} vs {e['title']!r}")
    t.check(f"{tag} data type", s.data.dtype.name == e["dtype"], f"{e['title']}: {s.data.dtype} vs {e['dtype']}")
    t.check(f"{tag} shape", list(s.data.shape) == e["shape"], f"{e['title']}: {s.data.shape}")
    if e["sha256"]:
        t.check(f"{tag} pixels identical", data_hash(s.data) == e["sha256"], f"{e['title']}")
    axes = s.axes_manager._axes
    t.check(f"{tag} axis count", len(axes) == len(e["axes"]), e["title"])
    for got, want in zip(axes, e["axes"]):
        name = None if want["name"] == "" else want["name"]
        # HyperSpy shows "no units" as its Undefined marker.
        got_units = None if str(got.units) == "<undefined>" else got.units
        units = None if want["units"] == "" else want["units"]
        ok = got.name == name and got.size == want["size"] and got.scale == want["scale"] \
            and got.offset == want["offset"] and got_units == units and got.navigate == want["navigate"]
        t.check(f"{tag} axes (name, size, scale, offset, units, navigate)", ok,
                f"{e['title']}: {got.name} {got.size} {got.scale} {got.offset} {got.units} {got.navigate} vs {want}")
    t.check(f"{tag} signal type", s.metadata.Signal.signal_type == e["signal_type"],
            f"{e['title']}: {s.metadata.Signal.signal_type!r} vs {e['signal_type']!r}")
    if e["quantity"]:
        t.check(f"{tag} quantity", s.metadata.Signal.quantity == e["quantity"], e["title"])
    problems = []
    with open(os.path.join(folder, e["om_file"]), encoding="utf8") as f:
        want = json.load(f)
    same_value(want, s.original_metadata.as_dictionary(), "om", problems)
    t.check(f"{tag} original metadata identical", not problems, f"{e['title']}: {problems[:4]}")
    if e["metadata"]:
        problems = []
        got = s.metadata.as_dictionary()
        for grp, vals in e["metadata"].items():
            same_value_subset(vals, got.get(grp), grp, problems)
        t.check(f"{tag} metadata", not problems, f"{e['title']}: {problems[:4]}")


def same_value_subset(want, got, path, problems):
    if isinstance(want, dict):
        if not isinstance(got, dict):
            problems.append(f"{path}: missing")
            return
        for k, v in want.items():
            same_value_subset(v, got.get(k), f"{path}.{k}", problems)
    else:
        same_value(want, got, path, problems)


def check_recipes(t, tag, path, signals):
    import h5py
    want = [(i, e["title"], e["recipe"]) for i, e in enumerate(signals) if e["recipe"] is not None]
    with h5py.File(path, "r") as f:
        if not want:
            t.check(f"{tag} no recipe group when none given", "viewer" not in f, path)
            return
        doc = json.loads(bytes(f["viewer/recipes_json"][()]).decode("utf8"))
    got = [(r["index"], r["title"], r["recipe"]) for r in doc["signals"]]
    t.check(f"{tag} recipe stored", got == want, path)


def check_files(t, tag, folder, entries):
    for entry in entries:
        path = os.path.join(folder, entry["file"])
        loaded = as_list(load(path))
        t.check(f"{tag} opens in HyperSpy, signal count", len(loaded) == len(entry["signals"]),
                f"{entry['file']}: {len(loaded)}")
        for s, e in zip(loaded, entry["signals"]):
            check_signal(t, tag, s, e, folder)
        check_recipes(t, tag, path, entry["signals"])


def run_synth(out, t):
    folder = os.path.join(out, "rt")
    with open(os.path.join(folder, "expect_synth.json"), encoding="utf8") as f:
        entries = json.load(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_plain_load(t, os.path.join(folder, "syn_image_uint16_gzip.hspy"))
        check_files(t, "synthetic", folder, entries)
        import hyperspy.api as hs
        # Lazy loading needs chunked data.
        for name in ("syn_tiled_series_f32_gzip.hspy", "syn_tiled_si_u16_plain.hspy", "syn_image_uint16_gzip.hspy"):
            e = next(x for x in entries if x["file"] == name)["signals"][0]
            s = load(os.path.join(folder, name), lazy=True)
            s.compute(show_progressbar=False)
            t.check("synthetic lazy load", data_hash(s.data) == e["sha256"], name)
        # HyperSpy can load, change and save the file again.
        p = os.path.join(folder, "syn_channels_gzip.hspy")
        s = load(p)[1]
        p2 = os.path.join(folder, "resaved_by_hyperspy.hspy")
        s.save(p2, overwrite=True)
        s3 = hs.load(p2)
        t.check("synthetic re-saved by HyperSpy", np.array_equal(s3.data, s.data, equal_nan=True), p2)
        os.remove(p2)


def unit_text(u):
    """"No units" may be None, empty, or HyperSpy's Undefined marker."""
    return "" if u is None or str(u) == "<undefined>" else str(u)


def phys(scale, units):
    f = {"m": 1.0, "mm": 1e-3, "µm": 1e-6, "um": 1e-6, "nm": 1e-9, "Å": 1e-10, "pm": 1e-12}.get(units)
    return None if f is None else scale * f


def normalise(x):
    """Bring HyperSpy's tree and ours to one form: lists for Data0, Data1, ... and for
    TagGroup0, TagGroup1, ..., and DM images keyed by name (HyperSpy reorders them)."""
    if isinstance(x, dict):
        if x and all(re.fullmatch(r"Data\d+", str(k)) for k in x):
            return [normalise(x[f"Data{i}"]) for i in range(len(x))]
        out = {}
        for k, v in x.items():
            m = re.fullmatch(r"TagGroup(\d+)", str(k))
            out[int(m.group(1)) if m else k] = normalise(v)
        if "ImageList" in out:
            items = out["ImageList"]
            items = list(items.values()) if isinstance(items, dict) else items
            out["ImageList"] = {(it.get("Name") if isinstance(it, dict) else None) or i: it for i, it in enumerate(items)}
        if out and all(isinstance(k, int) for k in out):
            return [out[k] for k in sorted(out)]
        return out
    if isinstance(x, (list, tuple)):
        return [normalise(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def flatten(d, prefix=()):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, prefix + (k,)))
    elif isinstance(d, list) and any(isinstance(x, (dict, list)) for x in d):
        for i, v in enumerate(d):
            out.update(flatten(v, prefix + (i,)))
    else:
        out[prefix] = d
    return out


def is_pixel_descriptor(k):
    """HyperSpy and this library describe the pixel array itself differently; it isn't metadata."""
    return "ImageData" in k and "Data" in k[k.index("ImageData") + 1:k.index("ImageData") + 2]


def leaf_equal(a, b):
    if isinstance(a, np.ndarray):
        a = a.tolist()
    if isinstance(b, np.ndarray):
        b = b.tolist()
    # HyperSpy's DM reader gives an empty text as an empty list.
    if (isinstance(a, list) and a == [] and b == "") or (a == "" and isinstance(b, list) and b == []):
        return True
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        try:
            return bool(a) == bool(b)
        except Exception:
            return False
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        a, b = float(a), float(b)
        return a == b or (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-6)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(leaf_equal(x, y) for x, y in zip(a, b))
    return str(a) == str(b)


def check_emd_raw(t, src, s):
    """The saved type and bytes equal the EMD's dataset (the title ends in its id)."""
    import h5py
    uid = s.metadata.General.title.rsplit(" ", 1)[-1]
    with h5py.File(src, "r") as f:
        key = next(k for k in f["Data/Image"] if k.startswith(uid))
        d = f["Data/Image"][key]["Data"]
        t.check("real data type equals the EMD dataset", d.dtype == s.data.dtype, f"{uid}: {d.dtype} vs {s.data.dtype}")
        t.check("real bytes equal the EMD dataset", np.array_equal(d[..., 0], s.data, equal_nan=True), uid)


def same_leaf(a, b):
    return leaf_equal(a, b) or octets_equal(a, b)


def octets_equal(a, b):
    """DM byte arrays: HyperSpy reads them as signed, this library as unsigned."""
    if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and a):
        return False
    try:
        x, y = np.array(a), np.array(b)
    except ValueError:
        return False
    return x.dtype.kind in "iu" and y.dtype.kind in "iu" and x.min() >= -128 and y.max() <= 255 \
        and np.array_equal(x % 256, y % 256)


def run_real(out, t):
    import hyperspy.api as hs
    folder = os.path.join(out, "rt")
    with open(os.path.join(folder, "expect_real.json"), encoding="utf8") as f:
        entries = json.load(f)
    sys.path.insert(0, os.path.join(PROJECTS, "HS_load"))
    import velox_emd

    cache = {}

    def reference(src, kind):
        key = (src, kind)
        if key not in cache:
            assert is_local(src), src
            if kind == "eels":
                lst = [dict(data=d["data"], axes=d["axes"], om=d["original_metadata"], title=d["metadata"]["General"]["title"])
                       for d in velox_emd.file_reader(src)]
            else:
                kw = {"select_type": "images"} if src.lower().endswith(".emd") else {}
                lst = [dict(data=s.data, axes=[dict(name=a.name, scale=a.scale, offset=a.offset, units=a.units, size=a.size)
                                               for a in s.axes_manager._axes],
                            om=s.original_metadata.as_dictionary(), title=s.metadata.General.title,
                            kv=s.metadata.get_item("Acquisition_instrument.TEM.beam_energy"))
                       for s in as_list(hs.load(src, **kw))]
            for r in lst:
                r["hash"] = data_hash(np.asarray(r["data"]).astype("<f8"))
            cache[key] = lst
        return cache[key]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_files(t, "real", folder, entries)
        tag_totals = {}
        shown = set()
        for entry in entries:
            kind = "eels" if "_eels_" in entry["file"] else "img"
            refs = reference(entry["source"], kind)
            loaded = as_list(load(os.path.join(folder, entry["file"])))
            for s in loaded:
                # HyperSpy's Velox reader returns float64, so values are compared, not bytes.
                h = data_hash(s.data.astype("<f8"))
                match = [r for r in refs if r["hash"] == h]
                t.check("real pixels equal the source read by HyperSpy / HS_load", bool(match),
                        f"{entry['file']} {s.metadata.General.title}")
                if not match:
                    continue
                r = match[0]
                if kind == "img" and entry["source"].lower().endswith(".emd"):
                    check_emd_raw(t, entry["source"], s)
                for got, want in zip(s.axes_manager._axes, r["axes"]):
                    a, b = phys(got.scale, got.units), phys(want["scale"], want["units"])
                    if a is None or b is None:
                        ok = unit_text(got.units) == unit_text(want["units"]) \
                            and math.isclose(got.scale, want["scale"], rel_tol=1e-9)
                    else:
                        ok = math.isclose(a, b, rel_tol=1e-6)
                    t.check("real scale and units equal the source", ok,
                            f"{entry['file']} {got.name}: {got.scale} {got.units} vs {want['scale']} {want['units']}")
                    oa = phys(got.offset, got.units)
                    ob = phys(want["offset"], want["units"])
                    if oa is None or ob is None:
                        ok = got.offset == want["offset"]
                    else:
                        ok = math.isclose(oa, ob, rel_tol=1e-6, abs_tol=1e-15)
                    t.check("real offset equals the source", ok,
                            f"{entry['file']} {got.name}: {got.offset} {got.units} vs {want['offset']} {want['units']}")
                if r.get("kv") is not None:
                    kv = s.metadata.get_item("Acquisition_instrument.TEM.beam_energy")
                    t.check("real beam energy equals the source", kv is not None and math.isclose(kv, r["kv"]), entry["file"])
                # Every value HyperSpy read from the source should be in our original metadata.
                # DetectorMetadata isn't in the source: HyperSpy derives it while loading.
                want = {k: v for k, v in flatten(normalise(r["om"])).items()
                        if not is_pixel_descriptor(k) and k[0] != "DetectorMetadata"}
                got = flatten(normalise(s.original_metadata.as_dictionary()))
                common = [k for k in want if k in got]
                if len(common) != len(want) or any(not same_leaf(want[k], got[k]) for k in common):
                    missing = [k for k in want if k not in got][:3]
                    wrong = [k for k in common if not same_leaf(want[k], got[k])][:3]
                    detail_key = entry["file"].split("_gzip")[0].split("_plain")[0]
                    if detail_key not in shown:
                        shown.add(detail_key)
                        print(f"  {detail_key}: e.g. missing {missing}; differing "
                              f"{[(k, str(want[k])[:30], str(got[k])[:30]) for k in wrong]}")
                same = sum(same_leaf(want[k], got[k]) for k in common)
                c = tag_totals.setdefault(entry["file"].split("_gzip")[0].split("_plain")[0], [0, 0, 0])
                c[0] += len(want)
                c[1] += len(common)
                c[2] += same
        for k, (n, common, same) in tag_totals.items():
            print(f"  {k}: source metadata values seen by HyperSpy {n}, present in saved file {common}, equal {same}")


def run_speed(out, t):
    import h5py
    import hyperspy.api as hs
    folder = os.path.join(out, "speed")
    with open(os.path.join(folder, "expect_speed.json"), encoding="utf8") as f:
        entries = json.load(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = hs.load(entries[0]["source"]).data.astype("<f4")
        for entry in entries:
            path = os.path.join(folder, entry["file"])
            s = load(path, lazy=True)
            e = entry["signals"][0]
            t.check("series lazy open shape", list(s.data.shape) == e["shape"], path)
            t.check("series dtype", s.data.dtype.name == e["dtype"], path)
            with h5py.File(path, "r") as f:
                group = f["Experiments"][list(f["Experiments"])[0]]
                d = group["data"]
                good = True
                for i in range(d.shape[0]):
                    want = np.roll(base, (i * 7 % base.shape[0], i * 3 % base.shape[1]), axis=(0, 1))
                    good &= np.array_equal(d[i], want, equal_nan=True)
                t.check("series every frame identical", good, path)
            frame = s.inav[37].data.compute()
            want = np.roll(base, (37 * 7 % base.shape[0], 37 * 3 % base.shape[1]), axis=(0, 1))
            t.check("series frame through HyperSpy", np.array_equal(frame, want, equal_nan=True), path)
        import tifffile
        p = os.path.join(folder, "series.tif")
        with tifffile.TiffFile(p) as tf:
            t.check("big TIFF read as ImageJ", tf.is_imagej, p)
            ser = tf.series[0]
            t.check("big TIFF shape", ser.shape == (64,) + base.shape, str(ser.shape))
            mm = tifffile.memmap(p, mode="r")
            good = all(np.array_equal(mm[i], np.roll(base, (i * 7 % base.shape[0], i * 3 % base.shape[1]), axis=(0, 1)), equal_nan=True)
                       for i in (0, 1, 37, 63))
            t.check("big TIFF frames identical", good, p)


def nice_length(field):
    target = field / 5.0
    mag = 10.0 ** math.floor(math.log10(target))
    best = mag
    for m in (1.0, 2.0, 5.0, 10.0):
        if m * mag <= target * 1.0000001:
            best = m * mag
    return best


def expected_grey(values, low=0.1, high=99.9):
    v = values.ravel()
    step = max(len(v) >> 20, 1)
    s = v[::step]
    s = np.sort(s[np.isfinite(s)])
    at = lambda p: s[int(math.floor((len(s) - 1) * (p / 100.0) + 0.5))]
    lo, hi = at(low), at(high)
    span = float(np.float32(hi) - np.float32(lo))
    t = (values.astype(np.float32) - np.float32(lo)).astype(np.float64) / span
    t = np.nan_to_num(t, nan=0.0)
    t = np.clip(t, 0.0, 1.0)
    return np.floor(t * 255.0 + 0.5).astype(np.uint8)


def run_export(out, t):
    import tifffile
    from PIL import Image
    import hyperspy.api as hs
    Image.MAX_IMAGE_PIXELS = None
    folder = os.path.join(out, "export")
    with open(os.path.join(folder, "expect_export.json"), encoding="utf8") as f:
        doc = json.load(f)
    dm = os.path.join(PROJECTS, r"TMDfinder\inputs\HAADF_0333.dm4")
    emd = os.path.join(PROJECTS, r"n2v_options\example_data\STEM HAADF 6.50 Mx 1320 0001.emd")
    assert is_local(dm) and is_local(emd)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        src_dm = hs.load(dm).data
        src_emd = hs.load(emd).data

    for e in doc["tiffs"]:
        p = os.path.join(folder, e["file"])
        with tifffile.TiffFile(p) as tf:
            t.check("TIFF recognised as ImageJ", tf.is_imagej, e["file"])
            md = tf.imagej_metadata or {}
            page = tf.pages[0]
            ser = tf.series[0]
            arr = ser.asarray()
            rx = page.tags["XResolution"].value
            ry = page.tags["YResolution"].value
        want_shape = tuple(e["shape"])
        t.check("TIFF shape", arr.shape == want_shape, f"{e['file']}: {arr.shape} vs {want_shape}")
        want_type = "float32" if e["depth"] == "Float32" else "uint16"
        t.check("TIFF data type", arr.dtype.name == want_type, e["file"])
        units = e["units"]
        factor = 0.1 if units in ("Å", "A") else 1.0
        want_unit = {"µm": "um", "Å": "nm", "A": "nm", "": None}.get(units, units)
        t.check("TIFF unit", md.get("unit") == want_unit, f"{e['file']}: {md.get('unit')!r} vs {want_unit!r}")
        sx, sy = rx[1] / rx[0], ry[1] / ry[0]
        t.check("TIFF x scale", math.isclose(sx, e["scale_x"] * factor, rel_tol=1e-8), f"{e['file']}: {sx} vs {e['scale_x'] * factor}")
        t.check("TIFF y scale", math.isclose(sy, e["scale_y"] * factor, rel_tol=1e-8), f"{e['file']}: {sy} vs {e['scale_y'] * factor}")
        if e["offset_x"] != 0:
            t.check("TIFF x origin", math.isclose(float(md.get("xorigin", 1e99)), -e["offset_x"] / e["scale_x"], rel_tol=1e-9), e["file"])
        if e["offset_y"] != 0:
            t.check("TIFF y origin", math.isclose(float(md.get("yorigin", 1e99)), -e["offset_y"] / e["scale_y"], rel_tol=1e-9), e["file"])
        if len(e["shape"]) == 3:
            t.check("TIFF frame interval", math.isclose(float(md.get("finterval", -1)), e["frame_scale"]), e["file"])
            t.check("TIFF frame count", int(md.get("frames", 0)) == e["shape"][0], e["file"])
        if e["file"].startswith("dm4"):
            src = src_dm
        elif e["file"].startswith("emd"):
            src = src_emd
        else:
            src = None
        if src is not None:
            if e["depth"] == "Float32":
                ok = np.array_equal(arr, src.astype(np.float32), equal_nan=True)
            elif "Exact" in e["depth"]:
                ok = np.array_equal(arr, src)
            else:
                x = src.astype(np.float64)
                if "Auto" in e["depth"]:
                    lo, hi = float(x[np.isfinite(x)].min()), float(x[np.isfinite(x)].max())
                else:
                    lo, hi = e["range"]
                step = (hi - lo) / 65535.0
                ok = np.array_equal(arr, np.clip((x - lo) / step + 0.5, 0, 65535).astype(np.uint16))
                c0, c1 = float(md.get("c0", 1e99)), float(md.get("c1", 1e99))
                t.check("TIFF 16-bit value calibration", math.isclose(c0, lo, rel_tol=1e-9, abs_tol=1e-12)
                        and math.isclose(c1, step, rel_tol=1e-9), f"{e['file']} {c0} {c1}")
            t.check("TIFF pixels equal the source", ok, e["file"])

    # PNG: every pixel outside the bar area follows the contrast and colour map.
    base = expected_grey(src_dm)
    lut_inf = np.array(doc["lut_inferno"], dtype=np.uint8)
    lut_vir = np.array(doc["lut_viridis"], dtype=np.uint8)
    h, w = src_dm.shape
    for e in doc["pngs"]:
        im = np.asarray(Image.open(os.path.join(folder, e["file"])))
        t.check("PNG size", im.shape[:2] == (e["height"], e["width"]), e["file"])
        name = e["file"]
        if "inferno" in name:
            want = lut_inf[base]
        elif "viridis" in name:
            x = expected_float(src_dm)
            # In float32, as the program and the screen work it out.
            idx = np.floor(np.power(x.astype(np.float32), np.float32(0.7)) * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
            want = lut_vir[idx]
        elif "range" in name:
            lo, hi = doc["contrast_range"]
            lo32, hi32 = np.float32(lo), np.float32(hi)
            x = (src_dm.astype(np.float32) - lo32).astype(np.float64) / float(hi32 - lo32)
            want = np.floor(np.clip(np.nan_to_num(x), 0, 1) * 255.0 + 0.5).astype(np.uint8)
        else:
            want = base
        diff = (im != want)
        if diff.ndim == 3:
            diff = diff.any(axis=2)
        if not e["bar"]:
            t.check("PNG pixels follow contrast and colour map", not diff.any(), f"{name}: {int(diff.sum())} differ")
        else:
            ys, xs = np.nonzero(diff)
            frac = diff.mean()
            box = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1) / (h * w)
            t.check("PNG changes only in the small scale-bar area", frac < 0.01 and box < 0.05, f"{name}: {frac:.4f}, box {box:.4f}")
            colour = 255 if "white" in name else 0  # the bar is black unless the name says white
            g = im if im.ndim == 2 else im[..., 0]
            row_max = max(longest_run(g[y] == colour) for y in range(ys.min(), ys.max() + 1))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sc = hs.load(dm).axes_manager[-1].scale
            want_px = round(nice_length(sc * w) / sc)
            t.check("PNG scale bar has the right length", abs(row_max - want_px) <= 1, f"{name}: {row_max} vs {want_px}")

    # Clipboard: the bitmap matches the RGBA image.
    c = doc["clipboard"]
    rgba = np.fromfile(os.path.join(folder, "clipboard.rgba"), dtype=np.uint8)
    t.check("clipboard RGBA hash", hashlib.sha256(rgba.tobytes()).hexdigest() == c["sha256_rgba"], "")
    rgba = rgba.reshape(c["height"], c["width"], 4)
    bmp = np.asarray(Image.open(os.path.join(folder, "clipboard.bmp")).convert("RGB"))
    t.check("clipboard bitmap equals the image", np.array_equal(bmp, rgba[..., :3]), "")
    png = np.asarray(Image.open(os.path.join(folder, "clipboard.png")).convert("RGB"))
    t.check("clipboard PNG equals the image", np.array_equal(png, rgba[..., :3]), "")

    # CSV.
    with open(os.path.join(folder, "profile.csv"), encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    comments = [x for x in lines if x.startswith("#")]
    t.check("CSV header comments", len(comments) == 2, str(comments))
    import csv as csvmod
    rows = list(csvmod.reader([x for x in lines if not x.startswith("#")]))
    t.check("CSV column names", rows[0] == ["distance (µm)", "HAADF", 'BF, inverted "x"'], str(rows[0]))
    d = np.array([float(r[0]) for r in rows[1:]])
    a = np.array([float(r[1]) for r in rows[1:]])
    b = np.array([float(r[2]) for r in rows[1:]])
    p = doc["profile"]
    t.check("CSV distances exact", np.array_equal(d, np.array(p["distance"])), "")
    t.check("CSV values exact", np.array_equal(a, np.array(p["a"])), "")
    wb = np.array([np.nan if v is None else v for v in p["b"]])
    t.check("CSV values with NaN exact", np.array_equal(b, wb, equal_nan=True), "")


def expected_float(values, low=0.1, high=99.9):
    v = values.ravel()
    step = max(len(v) >> 20, 1)
    s = v[::step]
    s = np.sort(s[np.isfinite(s)])
    at = lambda p: s[int(math.floor((len(s) - 1) * (p / 100.0) + 0.5))]
    lo, hi = at(low), at(high)
    t = (values.astype(np.float32) - np.float32(lo)) / (np.float32(hi) - np.float32(lo))
    return np.clip(np.nan_to_num(t, nan=0.0), 0.0, 1.0)


def longest_run(mask):
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def main():
    out, what = sys.argv[1], sys.argv[2]
    t = Tally()
    {"synth": run_synth, "real": run_real, "speed": run_speed, "export": run_export}[what](out, t)
    sys.exit(1 if t.report() else 0)


if __name__ == "__main__":
    main()
