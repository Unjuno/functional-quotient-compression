import ctypes as ct, subprocess, tempfile, json, csv, sys, time, hashlib
import numpy as np
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    lib = tmp + "/epilogue.so"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            "source/epilogue.c",
            "-o",
            lib,
        ],
        check=True,
    )
    apply = ct.CDLL(lib).apply
    apply.argtypes = [ct.c_void_p] * 3 + [ct.c_int]
    apply.restype = None


def rotate(x, c, s):
    u, v = x[..., ::2], x[..., 1::2]
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(-1, x.shape[-2], 128)


def export(m, w, a):
    vals = [rotate(w, np.cos(a), np.sin(a))] if m == "full" else [w, a]
    return json.dumps([m, 8, 128]).encode().ljust(128) + b"".join(
        v.tobytes() for v in vals
    )


def load(buf, n):
    m, r, d = json.loads(buf[:128])
    assert (r, d) == (8, 128)
    z = np.frombuffer(buf, "<f4", offset=128)
    cache = 0
    if m == "full":
        w = z.reshape(8, 128, 128)
    else:
        w = z[:16384].reshape(128, 128)
        a = z[16384:].reshape(8, 1, 64)
        c, s = np.cos(a), np.sin(a)
        cache = c.nbytes + s.nbytes
        if m == "fold":
            w = rotate(w, c, s)
            cache = w.nbytes
            del c, s
    out = np.empty((8, n, 128), "f")

    def forward(x):
        if m in ("full", "fold"):
            np.matmul(x, w, out=out)
        elif m == "loop":
            for j in range(8):
                out[j] = rotate(x[j] @ w, c[j], s[j])[0]
        else:
            np.matmul(x.reshape(-1, 128), w, out=out.reshape(-1, 128))
            if m == "fused":
                apply(out.ctypes.data, c.ctypes.data, s.ctypes.data, n)
                return out
            out[:] = rotate(out, c, s)
        return np.maximum(out, 0, out=out)

    return forward, cache


def run(seed, kind):
    g = np.random.default_rng(seed)
    n = 64 if kind == "aligned" else 1
    x = g.normal(size=(8, n, 128)).astype("f")
    w = (g.normal(size=(128, 128)) / 128**0.5).astype("f")
    a = g.uniform(-1, 1, (8, 1, 64)).astype("f")
    methods = ["full", "loop", "packed", "fused", "fold"]
    rows = []
    fs = []
    for m in methods:
        b = export(m, w, a)
        start = time.perf_counter_ns()
        f, cache = load(b, n)
        setup = (time.perf_counter_ns() - start) * 1e-9
        y = f(x)
        if m == "full":
            target = y.copy()
        np.testing.assert_equal(y, load(bytes(bytearray(b)), n)[0](x))
        rows.append(
            dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float(((y - target) ** 2).sum() / (target**2).sum()),
                model=len(b),
                cache=cache,
                setup_s=setup,
                dense_macs=8 * n * 128**2,
                updates=0,
                sha=hashlib.sha256(b).hexdigest(),
            )
        )
        fs.append(f)
    times = np.zeros((56, 5))
    for j in range(56):
        for k in g.permutation(5):
            f = fs[k]
            start = time.perf_counter_ns()
            f(x)
            times[j, k] = time.perf_counter_ns() - start
    for r, col in zip(rows, times[5:].T):
        wall = float(np.median(col) * 1e-9)
        yield dict(
            **r,
            eval_s=wall,
            output_Bps=x.nbytes / wall,
            p25_ns=float(np.percentile(col, 25)),
            p75_ns=float(np.percentile(col, 75)),
        )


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
        if r["mode"] == "fused":
            print(r)
