import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def codes(m, n, seed):
    g = np.random.default_rng(seed)
    if m == "sign":
        return g.choice([-1, 1], (n, 8, 1)).astype("f")
    return np.exp(2j * np.pi * g.random((n, 8, 1))).astype("complex64")


def positions(idx):
    seen = set()
    ids = []
    for k in idx.flat:
        ids.append(int(k) if k not in seen else 64 + len(ids) - len(seen))
        seen.add(k)
    return np.array(ids).reshape(idx.shape)


def dump(m, idx, w, seed):
    h = (
        json.dumps([m, len(w), seed, 64, 16, 8]).encode().ljust(128)
        + idx.astype("u1").tobytes()
    )
    if m in ["sign", "mirror"]:
        w = (codes(m, len(w), seed) * w).sum(0)
    if m == "scatter":
        pos = positions(idx)
        z = np.zeros((max(64, int(pos.max()) + 1), 16), "f")
        z[pos] = w
        w = z
    if m == "int8":
        s = np.abs(w).max((1, 2), keepdims=True) / 127
        return h + s.tobytes() + np.rint(w / s).astype("i1").tobytes()
    return h + w.tobytes()


def load(b):
    m, n, seed, *_ = json.loads(b[:128])
    idx = np.frombuffer(b, "u1", count=n * 8, offset=128).reshape(n, 8)
    off = 128 + n * 8
    if m in ["sign", "mirror"]:
        c = codes(m, n, seed).conj()
    if m == "scatter":
        pos = positions(idx)

    def f(x):
        if m == "int8":
            s = np.frombuffer(b, "<f4", count=n, offset=off)
            w = (
                np.frombuffer(b, "i1", offset=off + 4 * n).reshape(n, 8, 16)
                * s[:, None, None]
            )
        else:
            z = np.frombuffer(b, "<c8" if m == "mirror" else "<f4", offset=off).reshape(
                -1, 16
            )
            if m in ["sign", "mirror"]:
                w = (z * c).real
            elif m == "scatter":
                w = z[pos]
            else:
                w = z.reshape(n, 8, 16)
        return np.take_along_axis(x, idx[: len(x), None, :], axis=2) @ w[: len(x)]

    return f


def run(seed, kind):
    g = np.random.default_rng(seed)
    a = g.normal(size=(8, 64, 16)).astype("f")
    score = np.linalg.norm(a, axis=-1)
    for j in range(8):
        start = 8 * j if kind == "aligned" else 0
        score[j, start : start + 8] *= 10
    idx = np.sort(score.argsort(1)[:, -8:], axis=1)
    w = a[np.arange(8)[:, None], idx]
    x = g.normal(size=(8, 256, 64)).astype("f")
    for n in [2, 4, 8]:
        test = x[: n - 1]
        y = np.take_along_axis(test, idx[: n - 1, None, :], axis=2) @ w[: n - 1]
        for m in ["exact", "scatter", "int8", "sign", "mirror"]:
            b = dump(m, idx[:n], w[:n], seed + 1000)
            f = load(b)
            out = f(test)
            np.testing.assert_equal(out, load(bytes(bytearray(b)))(test))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                f(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                n=n,
                mode=m,
                nmse=float(((out - y) ** 2).sum() / (y**2).sum()),
                retention=float((out.argmax(-1) == y.argmax(-1)).mean()),
                model=len(b),
                bytes_per_task=len(b) / n,
                sha=hashlib.sha256(b).hexdigest(),
                updates=0,
                eval_s=statistics.median(times[3:]),
                examples=len(test) * 256,
                mac_per_query=128,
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
        if r["mode"] == "mirror":
            print(r)
