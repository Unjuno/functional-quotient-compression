import ctypes as ct, subprocess, tempfile, json, csv, sys, time, hashlib
import numpy as np
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    lib = tmp + "/kernel.so"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-mavx2",
            "-fno-tree-vectorize",
            "-shared",
            "-fPIC",
            "source/epilogue.c",
            "-o",
            lib,
        ],
        check=True,
    )
    dll = ct.CDLL(lib)
    for fn in [dll.scalar, dll.simd]:
        fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int]
        fn.restype = None


def rot(x, c, s):
    u, v = x[..., ::2], x[..., 1::2]
    return (
        np.stack([u * c - v * s, u * s + v * c], -1).reshape(*c.shape[:-1], 128)
        if x.ndim == 2
        else np.stack([u * c - v * s, u * s + v * c], -1).reshape(32, 128, 128)
    )


def export(m, w, a):
    h = json.dumps([m, 32, 128]).encode().ljust(128)
    if m == "full":
        return h + rot(w[None], np.cos(a[:, None]), np.sin(a[:, None])).tobytes()
    return h + w.tobytes() + a.tobytes()


def load(buf):
    m, _, _ = json.loads(buf[:128])
    z = np.frombuffer(buf, "<f4", offset=128)
    if m == "full":
        w = z.reshape(32, 128, 128)
    else:
        w = z[:16384].reshape(128, 128)
        c, s = np.cos(z[16384:].reshape(32, 64)), np.sin(z[16384:].reshape(32, 64))

    def run(x, ids):
        if m in ("full", "group"):
            order = np.argsort(ids, kind="stable")
            ix = ids[order]
            y = np.empty_like(x)
            start = 0
            for end in np.r_[np.flatnonzero(np.diff(ix)) + 1, len(ids)]:
                rows = order[start:end]
                y[rows] = x[rows] @ (w[ix[start]] if m == "full" else w)
                start = end
            if m == "full":
                return np.maximum(y, 0, out=y)
        else:
            y = x @ w
        if m == "numpy":
            return np.maximum(rot(y, c[ids], s[ids]), 0)
        fn = dll.scalar if m == "scalar" else dll.simd
        fn(y.ctypes.data, c.ctypes.data, s.ctypes.data, ids.ctypes.data, len(ids))
        return y

    return run


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = (g.normal(size=(128, 128)) / 128**0.5).astype("f")
    a = g.uniform(-1, 1, (32, 64)).astype("f")
    x = g.normal(size=(1024, 128)).astype("f")
    ids = g.choice(
        32, 1024, p=None if kind == "aligned" else [0.95 / 4] * 4 + [0.05 / 28] * 28
    ).astype("u1")
    fs = []
    rows = []
    for m in ["full", "group", "scalar", "simd", "numpy"]:
        b = export(m, w, a)
        f = load(b)
        fs.append(f)
        y = f(x, ids)
        if m == "full":
            target = y
        np.testing.assert_equal(y, load(bytes(bytearray(b)))(x, ids))
        rows.append(
            dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float(((y - target) ** 2).sum() / (target**2).sum()),
                model=len(b),
                cache=0 if m == "full" else 16384,
                dense_macs=x.size * 128,
                updates=0,
                sha=hashlib.sha256(b).hexdigest(),
            )
        )
    times = np.zeros((56, 5))
    for j in range(len(times)):
        for k in g.permutation(5):
            start = time.perf_counter_ns()
            fs[k](x, ids)
            times[j, k] = time.perf_counter_ns() - start
    for r, col in zip(rows, times[5:].T):
        wall = float(np.median(col) * 1e-9)
        yield dict(**r, eval_s=wall, output_Bps=x.nbytes / wall)


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ("aligned", "stress")
        for r in run(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == "simd":
            print(r)
