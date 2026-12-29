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


from collections import OrderedDict


def export(m, w, a):
    h = json.dumps([m, 32, 128, [0, 1, 2, 3] if m == "hot" else []]).encode().ljust(128)
    if m == "full":
        return h + rotate(w, np.cos(a), np.sin(a)).tobytes()
    codes = (
        a.tobytes()
        if m != "int8"
        else np.float32(1 / 127).tobytes() + np.rint(a * 127).astype("i1").tobytes()
    )
    return h + w.tobytes() + codes


def trace(buf, x, ids):
    m, r, d, hot = json.loads(buf[:128])
    w = np.frombuffer(buf, "<f4", r * d * d if m == "full" else d * d, 128).reshape(
        -1, d, d
    )
    cache = OrderedDict()
    off = 128 + d * d * 4
    if m != "full":
        if m == "int8":
            a = np.frombuffer(buf, "i1", offset=off + 4).reshape(r, 64)
            scale = np.frombuffer(buf, "<f4", 1, off)[0]
        else:
            a = np.frombuffer(buf, "<f4", offset=off).reshape(r, 64)

    def fold(k):
        return rotate(w[0], np.cos(a[k]), np.sin(a[k]))[0]

    for k in range(r) if m == "eager" else hot:
        cache[k] = fold(k)
    hits = 0
    out = np.empty_like(x)
    for i, k in enumerate(ids):
        y = out[i]
        if m == "full":
            weight = w[k]
        elif k in cache:
            hits += 1
            weight = cache[k]
            if m == "lru":
                cache.move_to_end(k)
        elif m in ("lazy", "lru"):
            if m == "lru" and len(cache) == 4:
                cache.popitem(last=False)
            weight = cache[k] = fold(k)
        else:
            np.matmul(x[i], w[0], out=y)
            angle = a[k] * scale if m == "int8" else a[k]
            c, s = np.cos(angle), np.sin(angle)
            apply(y.ctypes.data, c.ctypes.data, s.ctypes.data, len(y))
            continue
        np.matmul(x[i], weight, out=y)
        np.maximum(y, 0, out=y)
    return (
        out,
        hits / len(ids),
        sum(v.nbytes for v in cache.values()) + len(bytes(cache.keys())),
    )


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = (g.normal(size=(128, 128)) / 128**0.5).astype("f")
    a = g.uniform(-1, 1, (32, 1, 64)).astype("f")
    x = g.normal(size=(128, 8, 128)).astype("f")
    ids = g.choice(
        32, 128, p=[0.95 / 4] * 4 + [0.05 / 28] * 28 if kind == "aligned" else None
    ).tolist()
    methods = ["full", "eager", "lazy", "hot", "lru", "fused", "int8"]
    bufs = [export(m, w, a) for m in methods]
    rows = []
    for m, b in zip(methods, bufs):
        y, hit, cache = trace(b, x, ids)
        if m == "full":
            target = y
        np.testing.assert_equal(y, trace(bytes(bytearray(b)), x, ids)[0])
        rows.append(
            dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float(((y - target) ** 2).sum() / (target**2).sum()),
                model=len(b),
                cache=cache,
                hit=hit,
                unique=len(set(ids)),
                dense_macs=x.size * 128,
                updates=0,
                sha=hashlib.sha256(b).hexdigest(),
            )
        )
    times = np.zeros((17, len(methods)))
    for j in range(17):
        for k in g.permutation(len(methods)):
            start = time.perf_counter_ns()
            trace(bufs[k], x, ids)
            times[j, k] = time.perf_counter_ns() - start
    for r, col in zip(rows, times[2:].T):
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
        if r["mode"] == "fused":
            print(r)
