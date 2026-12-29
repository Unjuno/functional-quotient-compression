import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path


def lloyd(x):
    c = np.quantile(x, (np.arange(16) + 0.5) / 16)
    for _ in range(20):
        ix = np.searchsorted((c[:-1] + c[1:]) / 2, x)
        for j in range(16):
            if np.any(ix == j):
                c[j] = x[ix == j].mean()
    return ix.astype("u1"), c.astype("<f4")


def features(x):
    return np.stack(
        [np.ones_like(x), x, x * x, np.maximum(x + 3, 0), np.maximum(x - 3, 0)], 1
    )


def export(m, w):
    pairs = [lloyd(x) for x in w]
    i, c = map(np.stack, zip(*pairs))
    base = c.mean(0)
    if m == "joint":
        i, base = lloyd(w)
    a = [i[..., ::2] + i[..., 1::2] * 16, c if m == "full" else base]
    if m == "mirror":
        u, d, v = np.linalg.svd(c - base, full_matrices=False)
        a.extend([u[:, :1] * d[0], v[:1]])
    if m == "poly":
        a.append(np.linalg.lstsq(features(base), c.T, rcond=None)[0])
    if m == "rank1":
        u, d, v = np.linalg.svd(w - base[i], full_matrices=False)
        a.extend([u[:, :, :1] * d[:, None, :1], v[:, :1]])
    return json.dumps([m, 64, 4, [(v.dtype.str, v.shape) for v in a]]).encode().ljust(
        128
    ) + b"".join(v.tobytes() for v in a)


def load(b):
    m, h, v, meta = json.loads(b[:128])
    assert (h, v) == (64, 4)
    a = []
    i = 128
    for typ, s in meta:
        z = np.frombuffer(b, typ, np.prod(s), i).reshape(s)
        a.append(z)
        i += z.nbytes
    assert i == len(b)
    return m, a


def decode(m, a):
    z = a[0]
    ix = np.stack([z % 16, z // 16], -1).reshape(*z.shape[:-1], 64)
    c = a[1]
    if m == "mirror":
        c = c + a[2] @ a[3]
    if m == "poly":
        c = (features(c) @ a[2]).T
    if c.ndim == 2:
        return c[np.arange(4)[:, None, None], ix]
    return c[ix] + a[2] @ a[3] if m == "rank1" else c[ix]


def run(seed, kind):
    g = np.random.default_rng(seed)
    j = np.arange(16)
    centers = (
        j - 7.5 + np.array([-1, -0.4, 0.4, 1])[:, None] * 0.4 * (-1.0) ** j
        if kind == "aligned"
        else np.sort(g.normal(0, 5, (4, 16)), 1)
    )
    w = (
        centers[np.arange(4)[:, None, None], g.integers(16, size=(4, 64, 64))]
        + g.normal(0, 0.02, (4, 64, 64))
    ).astype("f")
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    for m in ["full", "tied", "poly", "joint", "rank1", "mirror"]:
        b = export(m, w)
        args = load(b)
        v = decode(*args)
        np.testing.assert_equal(v, decode(*load(bytes(bytearray(b)))))
        nmse = lambda a, b: (
            (np.square(a - b).sum((1, 2)) / np.square(a).sum((1, 2))).mean()
        ).item()
        start = time.perf_counter()
        for _ in range(100):
            decode(*args)
        dec = (time.perf_counter() - start) / 100
        start = time.perf_counter()
        for _ in range(100):
            x @ decode(*args)
        wall = (time.perf_counter() - start) / 100
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=nmse(y, x @ v),
            weight_nmse=nmse(w, v),
            model=len(b),
            decode_s=dec,
            eval_s=wall,
            macs=4 * 512 * 64 * 64,
            updates=0,
            sha=hashlib.sha256(b).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for s in json.load(open("PROTOCOL.json"))[stage]["worlds_or_seeds"]
        for k in ["aligned", "private"]
        for r in run(s, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r["mode"], r["nmse"], r["model"])
