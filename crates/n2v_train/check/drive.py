"""Drives n2v_train over its standard input and output, as the viewer does, and checks what comes back:
training (loss falls, finite output, held-out loss, live images, region), Stop, Continue, save and load (file and
bytes), denoise (own normalisation, output and average_flips overrides), DecoNoising, several frames, errors.

    python check/drive.py [n2v_train.exe] [scratch folder]

Needs numpy. Small images and few steps: about 15 s on a GPU; without one, a smaller batch and crop. libtorch's
lib folder is added to the library path (PATH, LD_LIBRARY_PATH or DYLD_LIBRARY_PATH) from LIBTORCH, else
C:/STEM Viewer/libtorch/2.9.0-cu128/libtorch.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

EXE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("C:/STEM Viewer/build/release/n2v_train.exe")
SCRATCH = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix="n2v_train_check_"))
SCRATCH.mkdir(parents=True, exist_ok=True)
LIBTORCH = Path(os.environ.get("LIBTORCH", "C:/STEM Viewer/libtorch/2.9.0-cu128/libtorch"))

SETTINGS = {"depth": 3, "first_channels": 32, "first_kernel": 5, "spacing": 24, "jitter": 8, "void": 16,
            "struct_length": 1, "steps": 1000, "batch": 16, "crop": 256, "lr": 1e-4, "lr_final": 0, "flips": True,
            "holdout": 0.1, "eval_every": 100, "seed": 0, "deco": False, "base_nm": 0.08, "target_nm": 0.025,
            "learn_widths": True, "widths_lr": 0.01, "output": "denoised", "average_flips": False,
            "update_seconds": 1.0}

failures = []


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        failures.append(what)


def lattice(h, w, seed, a=11.0, sigma=1.8, noise=0.6):
    """Atom columns on a slightly rotated lattice, and that image with Gaussian noise added."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    t = 0.1
    u, v = (x * np.cos(t) + y * np.sin(t)) / a, (-x * np.sin(t) + y * np.cos(t)) / a
    du, dv = u - np.round(u), v - np.round(v)
    clean = np.exp(-(du ** 2 + dv ** 2) * a * a / (2 * sigma ** 2))
    clean = (100 + 50 * clean).astype(np.float32)
    rng = np.random.default_rng(seed)
    return clean, (clean + rng.normal(0, 50 * noise, clean.shape)).astype(np.float32)


class Trainer:
    def __init__(self, name="stderr"):
        env = dict(os.environ)
        var = {"win32": "PATH", "darwin": "DYLD_LIBRARY_PATH"}.get(sys.platform, "LD_LIBRARY_PATH")
        env[var] = str(LIBTORCH / "lib") + os.pathsep + env.get(var, "")
        self.log = open(SCRATCH / f"{name}.txt", "wb")
        self.p = subprocess.Popen([str(EXE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env,
                                  bufsize=0)

    def send(self, msg, data=None):
        line = json.dumps(msg) + "\n"
        self.p.stdin.write(line.encode())
        if data is not None:
            self.p.stdin.write(data)
        self.p.stdin.flush()

    def recv(self, timeout=60):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("n2v_train ended; see " + str(SCRATCH / "stderr.txt"))
        m = json.loads(line)
        data = None
        if "bytes" in m:
            n, chunks = m["bytes"], []
            while n:
                c = self.p.stdout.read(n)
                if not c:
                    raise RuntimeError("short read")
                chunks.append(c)
                n -= len(c)
            data = b"".join(chunks)
        return m, data

    def until(self, kind, on=None):
        """Messages up to and including the first of kind; on(msg, data) is called for each."""
        got = []
        while True:
            m, d = self.recv()
            got.append((m, d))
            if on:
                on(m, d)
            if m["msg"] == kind:
                return got
            if m["msg"] == "error":
                print("      error:", m["text"], flush=True)


def image_of(m, d):
    x0, y0, w, h = m["region"]
    return np.frombuffer(d, "<f4").reshape(h, w)


def train_cmd(settings, frames, show=0, region=None, frm="none", **extra):
    msg = {"cmd": "train", "settings": settings, "frames": [{"h": f.shape[0], "w": f.shape[1], "nm": nm}
                                                            for f, nm in frames],
           "show": show, "region": region, "from": frm}
    msg.update(extra)
    return msg, b"".join(np.ascontiguousarray(f, "<f4").tobytes() for f, _ in frames)


def rms(a, b):
    return float(np.sqrt(np.mean((a.astype(np.float64) - b) ** 2)))


def main():
    t_all = time.time()
    clean, noisy = lattice(512, 512, 1)
    t = Trainer()
    m, _ = t.recv()
    check(m["msg"] == "ready", f"ready: {m}")
    check(m.get("gpu") in ("cuda", "mps", "none"), f"gpu: {m.get('gpu')}")
    if m.get("gpu") == "none":
        # the processor: a smaller batch and crop, so the whole check stays near a minute
        SETTINGS.update(batch=4, crop=128)
        print("      no GPU: batch 4, crop 128", flush=True)

    # 1. 50 steps from scratch, default settings except the learning rate
    s = dict(SETTINGS, steps=50, lr=1e-3, eval_every=10, update_seconds=0.3)
    msg, data = train_cmd(s, [(noisy, 0.02)], source="synthetic.npy", version="check")
    t.send(msg, data)
    got = t.until("done")
    kinds = [g[0]["msg"] for g in got]
    started = [g[0] for g in got if g[0]["msg"] == "started"]
    check(started and started[0]["steps"] == 50 and started[0]["held_out"], f"started: {started}")
    steps = [g[0] for g in got if g[0]["msg"] == "step"]
    losses = np.array([x["loss"] for x in steps])
    ms = np.array([x["ms"] for x in steps])
    check(len(steps) == 50 and [x["step"] for x in steps] == list(range(1, 51)), "a step message for every step")
    check(np.all(np.isfinite(losses)), "losses finite")
    first, last = losses[:5].mean(), losses[-5:].mean()
    check(last < first, f"loss falls: first 5 steps {first:.4f}, last 5 {last:.4f}")
    held = [g[0] for g in got if g[0]["msg"] == "heldout"]
    check([h["step"] for h in held] == [0, 10, 20, 30, 40, 50], f"held-out at {[h['step'] for h in held]}")
    # 72 held-out rows give 7 crops of 72 x 72 with one blind pixel each: too few for the loss to fall reliably
    check(all(np.isfinite(h["loss"]) for h in held),
          f"held-out loss finite: {held[0]['loss']:.4f} at step 0, {held[-1]['loss']:.4f} at step 50")
    live = [g for g in got if g[0]["msg"] == "image" and not g[0]["final"]]
    final = [g for g in got if g[0]["msg"] == "image" and g[0]["final"]]
    check(len(live) >= 1, f"live images: {len(live)}")
    check(len(final) == 1 and final[0][0]["region"] == [0, 0, 512, 512], "final whole image")
    den = image_of(*final[0])
    check(np.all(np.isfinite(den)), "final image finite")
    check(rms(den, clean) < 0.6 * rms(noisy, clean),
          f"denoised closer to the clean image: rms {rms(den, clean):.2f} against noisy {rms(noisy, clean):.2f}")
    done = got[-1][0]
    check(done["steps"] == 50 and done["stopped"] is False, f"done: {done}")
    print(f"      step time: median {np.median(ms[10:]):.1f} ms (steps 11-50), first step {ms[0]:.0f} ms; "
          f"kinds {sorted(set(kinds))}", flush=True)

    # 2. Continue from current with a region, then Stop mid-run
    s2 = dict(SETTINGS, steps=1000, lr=1e-3, eval_every=100, update_seconds=0.2)
    msg, data = train_cmd(s2, [(noisy, 0.02)], region=[100, 120, 128, 96], frm="current")
    t.send(msg, data)
    stop_sent = [False]
    region_sent = [False]

    def on(m, d):
        if m["msg"] == "step" and m["step"] == 15 and not region_sent[0]:
            t.send({"cmd": "region", "region": [300, 40, 64, 80]})
            region_sent[0] = True
        if m["msg"] == "step" and m["step"] == 40 and not stop_sent[0]:
            t.send({"cmd": "stop"})
            stop_sent[0] = True

    t0 = time.time()
    got = t.until("done", on)
    live = [g[0]["region"] for g in got if g[0]["msg"] == "image" and not g[0]["final"]]
    check([100, 120, 128, 96] in live, f"live image of the region: {live[:3]}")
    check([300, 40, 64, 80] in live, "region changed during training")
    final = [g for g in got if g[0]["msg"] == "image" and g[0]["final"]]
    done = got[-1][0]
    check(done["stopped"] is True and done["steps"] < 60, f"stopped: {done}, {time.time() - t0:.1f} s")
    check(len(final) == 1 and final[0][0]["region"] == [0, 0, 512, 512] and np.all(np.isfinite(image_of(*final[0]))),
          "final whole image after Stop")
    cont = [g[0]["loss"] for g in got if g[0]["msg"] == "step"]
    check(np.mean(cont[:5]) < first, f"Continue starts from the trained weights: loss {np.mean(cont[:5]):.4f}")

    # 3. denoise, save (file and bytes), load (file and bytes), denoise again: the same image
    t.send({"cmd": "denoise", "h": 512, "w": 512, "nm": 0.02}, noisy.tobytes())
    m, d = t.until("image")[-1]
    a = image_of(m, d).copy()
    check(m["final"] and np.all(np.isfinite(a)), "denoise")
    path = str(SCRATCH / "model.safetensors")
    t.send({"cmd": "save", "path": path})
    m, _ = t.until("saved")[-1]
    check(m["path"] == path and os.path.getsize(path) > 1000, f"saved to a file: {os.path.getsize(path)} bytes")
    t.send({"cmd": "save", "path": None})
    m, blob = t.until("saved")[-1]
    check(m["path"] is None and blob is not None and blob == open(path, "rb").read(), "saved to bytes, same as the file")
    # read by Python's own rules: header length, JSON, metadata
    n = int.from_bytes(blob[:8], "little")
    header = json.loads(blob[8:8 + n])
    meta = json.loads(header["__metadata__"]["n2v"])
    check(meta["source"] == "synthetic.npy" and meta["version"] == "check" and meta["steps_done"] > 50
          and meta["settings"]["depth"] == 3 and len(meta["heldout"]) > 0 and len(meta["loss"]) > 0,
          f"metadata: steps_done {meta['steps_done']}, loss points {len(meta['loss'])}, heldout {len(meta['heldout'])}")
    w = header["enc0.conv1.weight"]
    check(w["dtype"] == "F32" and w["shape"] == [32, 1, 5, 5], f"weights stored channels-first: {w}")
    try:
        from safetensors.numpy import load as st_load
        tensors = st_load(blob)
        check(len(tensors) == len(header) - 1, f"Python safetensors reads it: {len(tensors)} tensors")
    except ImportError:
        print("      (safetensors package not installed: not checked)")

    t.send({"cmd": "train", "settings": dict(SETTINGS, steps=5), "frames": [{"h": 8, "w": 8, "nm": None}],
            "show": 0, "region": None, "from": "none"}, np.zeros(64, "<f4").tobytes())
    m, _ = t.recv()
    check(m["msg"] == "error", f"too small an image is an error: {m.get('text')}")

    t.send({"cmd": "load", "path": path})
    m, _ = t.until("model")[-1]
    check(m["meta"]["steps_done"] == meta["steps_done"], "load from a file")
    t.send({"cmd": "denoise", "h": 512, "w": 512, "nm": 0.02}, noisy.tobytes())
    b = image_of(*t.until("image")[-1]).copy()
    check(np.max(np.abs(a - b)) <= 1e-5 * max(1.0, np.abs(a).max()), f"same image after load: largest difference {np.max(np.abs(a - b)):.2e}")
    t.send({"cmd": "load", "path": None, "bytes": len(blob)}, blob)
    m, _ = t.until("model")[-1]
    t.send({"cmd": "denoise", "h": 512, "w": 512, "nm": 0.02}, noisy.tobytes())
    c = image_of(*t.until("image")[-1]).copy()
    check(np.max(np.abs(a - c)) <= 1e-5 * max(1.0, np.abs(a).max()), f"same image after load from bytes: {np.max(np.abs(a - c)):.2e}")

    # a fresh program: load from bytes and denoise straight away, as the Noise2Void filter does
    t2 = Trainer("stderr_2")
    t2.recv()
    t2.send({"cmd": "load", "path": None, "bytes": len(blob)}, blob)
    t2.until("model")
    t2.send({"cmd": "denoise", "h": 512, "w": 512, "nm": None}, noisy.tobytes())
    e = image_of(*t2.until("image")[-1]).copy()
    check(np.max(np.abs(a - e)) <= 1e-5 * max(1.0, np.abs(a).max()), f"new program, load then denoise: {np.max(np.abs(a - e)):.2e}")
    t2.send({"cmd": "denoise", "h": 300, "w": 200, "nm": None, "average_flips": True}, noisy[:300, :200].copy().tobytes())
    f4 = image_of(*t2.until("image")[-1])
    check(f4.shape == (300, 200) and np.all(np.isfinite(f4)), "denoise with average_flips, odd size")
    t2.send({"cmd": "quit"})
    t2.p.wait(10)
    check(t2.p.returncode == 0, "quit ends the program")

    # 4. train on from the loaded model
    msg, data = train_cmd(dict(SETTINGS, steps=10, lr=1e-3), [(noisy, 0.02)], frm="model")
    t.send(msg, data)
    got = t.until("done")
    check(got[-1][0]["steps"] == 10, "train from the loaded model")

    # 5. DecoNoising: needs nm, learns widths; denoised (blurred) and deconvolved outputs
    sd = dict(SETTINGS, steps=50, lr=1e-3, eval_every=25, deco=True, struct_length=5, update_seconds=0.5)
    msg, data = train_cmd(sd, [(noisy, None)])
    t.send(msg, data)
    m, _ = t.recv()
    check(m["msg"] == "error" and "pixel size" in m["text"], f"DecoNoising without nm: {m.get('text')}")
    msg, data = train_cmd(sd, [(noisy, 0.02)])
    t.send(msg, data)
    got = t.until("done")
    held = [g[0] for g in got if g[0]["msg"] == "heldout"]
    w0, w1 = held[0]["widths"], held[-1]["widths"]
    start = (0.08 ** 2 - 0.025 ** 2) ** 0.5
    check(w0 is not None and abs(w0[0] - start) < 1e-6 and w1 != w0, f"widths learned: {w0} to {w1}")
    dl = np.array([g[0]["loss"] for g in got if g[0]["msg"] == "step"])
    check(np.all(np.isfinite(dl)) and dl[-5:].mean() < dl[:5].mean(), f"DecoNoising loss falls: {dl[:5].mean():.4f} to {dl[-5:].mean():.4f}")
    fin = image_of(*[g for g in got if g[0]["msg"] == "image" and g[0]["final"]][0])
    t.send({"cmd": "denoise", "h": 512, "w": 512, "nm": 0.02, "output": "deconvolved"}, noisy.tobytes())
    dec = image_of(*t.until("image")[-1])
    t.send({"cmd": "denoise", "h": 512, "w": 512, "nm": 0.02}, noisy.tobytes())
    den = image_of(*t.until("image")[-1])
    check(np.all(np.isfinite(fin)) and np.all(np.isfinite(dec)) and np.all(np.isfinite(den)), "DecoNoising images finite")
    # blurred back is smoother than the network output
    lap = lambda z: float(np.mean(np.abs(np.diff(z, 2, axis=1))))
    check(lap(den) < lap(dec), f"denoised smoother than deconvolved: {lap(den):.3f} against {lap(dec):.3f}")
    t.send({"cmd": "denoise", "h": 512, "w": 512, "nm": None}, noisy.tobytes())
    m, _ = t.recv()
    check(m["msg"] == "error", f"denoised output without nm: {m.get('text')}")

    # 6. several frames of different sizes, live image of the second
    c2, n2 = lattice(384, 448, 2)
    msg, data = train_cmd(dict(SETTINGS, steps=20, lr=1e-3, update_seconds=0.2), [(noisy, 0.02), (n2, 0.02)], show=1)
    t.send(msg, data)
    got = t.until("done")
    fin = [g for g in got if g[0]["msg"] == "image" and g[0]["final"]][0]
    check(fin[0]["region"] == [0, 0, 448, 384] and got[-1][0]["steps"] == 20, "two frames, final image of frame 1")

    # 7. errors carry on
    t.send({"cmd": "nonsense"})
    m, _ = t.recv()
    check(m["msg"] == "error", "unknown command is an error")
    t.p.stdin.write(b"not json\n")
    t.p.stdin.flush()
    m, _ = t.recv()
    check(m["msg"] == "error", "a bad line is an error")
    t.send({"cmd": "quit"})
    t.p.wait(10)
    check(t.p.returncode == 0, "quit")
    print(f"{len(failures)} failures, {time.time() - t_all:.1f} s; log in {SCRATCH / 'stderr.txt'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
