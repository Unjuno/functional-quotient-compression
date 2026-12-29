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


def export(m, w):
    pairs = [lloyd(x) for x in w]
    i, c = pairs[0]
    if m == "full":
        i = np.stack([p[0] for p in pairs])
        c = np.stack([p[1] for p in pairs])
    a = [i[..., ::2] + i[..., 1::2] * 16, c]
    if m == "mirror":
        a.append((w * w[0]).sum((1, 2)) / (w[0] ** 2).sum())
    if m == "offset":
        a.append((w - w[0]).mean((1, 2)))
    if m == "tables":
        a[1] = np.stack([w[:, i == j].mean(1) for j in range(16)], 1)
    if m == "rank1":
        u, s, v = np.linalg.svd(w - c[i], full_matrices=False)
        a.extend([u[:, :, :1] * s[:, None, :1], v[:, :1]])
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
    if m in ("full", "tables"):
        return a[1][np.arange(4)[:, None, None], ix]
    w = a[1][ix]
    if m == "mirror":
        return a[2][:, None, None] * w
    if m == "offset":
        return a[2][:, None, None] + w
    if m == "rank1":
        return w + a[2] @ a[3]
    return np.broadcast_to(w, (4, 64, 64))


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = g.normal(size=(4, 64, 64)).astype("f")
    if kind == "aligned":
        w[1:] = w[0]
    w *= np.array([1, 0.5, 1.5, 2])[:, None, None]
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    for m in ["full", "tied", "offset", "tables", "rank1", "mirror"]:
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
