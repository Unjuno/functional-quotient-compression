import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def rot(w, a):
    c, s = np.cos(a[:, None]), np.sin(a[:, None])
    u, v = w[..., ::2], w[..., 1::2]
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(-1, 16, 16)


def dump(m, w, t):
    a = t - w
    if m in ["angle", "mirror"]:
        z = w.T @ t
        r = np.arange(0, 16, 2)
        a = np.arctan2(z[:, r, r + 1] - z[:, r + 1, r], z[:, r, r] + z[:, r + 1, r + 1])
    return (
        json.dumps([m, 6, 16, "triples", 0.5]).encode().ljust(128)
        + w.tobytes()
        + a.tobytes()
    )


import itertools

ids = np.array(list(itertools.combinations(range(6), 3)))


def ties(x):
    k = x.shape[-1] // 2
    ix = np.argsort(abs(x), axis=-1)[..., :k]
    y = x.copy()
    np.put_along_axis(y, ix, 0, axis=-1)
    s = np.sign(y.sum(1))
    major = np.sign(s.sum(-1, keepdims=True))
    s = np.where(s == 0, major, s)
    keep = y * s[:, None] > 0
    return (y * keep).sum(1) / np.maximum(1, keep.sum(1)).astype("f")


def load(b):
    m = json.loads(b[:128])[0]
    z = np.frombuffer(b, "<f4", offset=128)
    w = z[:256].reshape(16, 16)
    a = z[256:].reshape(6, -1)

    def f():
        u = a[ids]
        p = (
            ties(u)
            if m in ["ties", "mirror"]
            else u.sum(1)
            if m == "sum"
            else u.mean(1)
        )
        return rot(w, p) if p.shape[-1] == 8 else w + p.reshape(-1, 16, 16)

    return f, a


def run(seed, kind):
    g = np.random.default_rng(seed)

    def rand(*shape):
        return g.normal(size=shape).astype("f")

    w = np.linalg.qr(rand(16, 16))[0]
    if kind == "aligned":
        a = 0.45 * rand(1, 8) + 0.15 * rand(6, 8)
        a[g.random(a.shape) < 0.25] *= -1
        clean = rot(w, a)
    else:
        a = 0.08 * rand(1, 16, 16) + 0.04 * rand(6, 16, 16)
        a[g.random(a.shape) < 0.25] *= -1
        clean = w + a
    t = clean + 0.02 * rand(6, 16, 16)
    x = rand(20, 256, 16)
    y = x[:, None] @ clean[ids]
    for m in ["sum", "mean", "ties", "angle", "mirror"]:
        b = dump(m, w, t)
        f, a = load(b)
        out = x @ f()
        np.testing.assert_equal(out, x @ load(bytes(bytearray(b)))[0]())
        times = []
        for _ in range(24):
            start = time.perf_counter()
            x @ f()
            times.append(time.perf_counter() - start)
        err = ((out[:, None] - y) ** 2).sum((2, 3)) / (y * y).sum((2, 3))
        conflict = (a[ids].min(1) < 0) & (a[ids].max(1) > 0)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=float(err.mean()),
            worst=float(err.max(1).mean()),
            conflict=float(conflict.mean()),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            eval_s=statistics.median(times[3:]),
            examples=5120,
            projection_macs=5120 * 256,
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
