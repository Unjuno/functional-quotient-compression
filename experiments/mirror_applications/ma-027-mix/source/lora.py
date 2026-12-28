import numpy as np, time, json, sys, csv, hashlib, io
from pathlib import Path

protocol = json.load(open("PROTOCOL.json"))
side = "rank"


import itertools


def maps():
    return np.stack(
        [
            np.roll(np.diag(sign), k, axis=0)
            for sign in [[1] * 4, [1, -1, 1, -1]]
            for k in range(4)
        ]
    ).astype("f")


def teacher(g, a, b):
    return (
        b
        @ np.einsum(
            "ni,ijk->njk", g.dirichlet([0.5] * 8, 8) * g.choice([-1, 1], (8, 8)), maps()
        )
        @ a
    )


def project(x):
    z = -np.sort(-x, axis=1)
    a = (z.cumsum(1) - 1) / np.arange(1, 9)
    return np.maximum(0, x - a[np.arange(len(x)), (z > a).sum(1) - 1, None])


def fit(m, a, b, y):
    u, s, v = np.linalg.svd(y, full_matrices=False)
    if m == "bank":
        return [u[:, :, :4] * s[:, None, :4], v[:, :4]]
    if m == "hyper":
        u, s, v = np.linalg.svd(
            (np.linalg.pinv(b) @ y @ np.linalg.pinv(a)).reshape(8, -1),
            full_matrices=False,
        )
        return [a, b, u[:, :2] * s[:2], v[:2]]
    d = (b @ maps() @ a).reshape(8, -1)
    z = y.reshape(8, -1)
    if m == "dense":
        return [a, b, z @ np.linalg.pinv(d)]
    if m == "affine":
        return [a, b, (z - d[-1]) @ np.linalg.pinv(d[:-1] - d[-1])]
    if m in ["mirror", "simplex", "ball"]:
        gram = d @ d.T
        rhs = z @ d.T
        step = 1 / np.linalg.norm(gram, 2)
        c = np.full((8, 8), 0.125)
        for _ in range(200):
            x = c - step * (c @ gram - rhs)
            if m == "simplex":
                c = project(x)
            else:
                c = np.where(x >= 0, 1, -1) * project(abs(x))
                if m == "ball":
                    c = np.where(abs(x).sum(1, keepdims=True) <= 1, x, c)
        return (
            [a, b, c[:, :7], (c[:, 7] < 0).astype("uint8")]
            if m == "mirror"
            else [a, b, c]
        )
    ids = np.array(list(itertools.combinations(range(8), 1 if m == "one" else 2)))
    scores = []
    weights = []
    for i in ids:
        c = z @ np.linalg.pinv(d[i])
        scores.append(((z - c @ d[i]) ** 2).sum(1))
        weights.append(c)
    best = np.argmin(scores, 0)
    return [
        a,
        b,
        np.stack(weights)[best, np.arange(8)],
        *([maps()] if m == "ordinary" else []),
        ids[best].astype("uint8"),
    ]


def pack(m, base, args):
    p = [base, *args]
    return json.dumps([m, [x.shape for x in p]]).encode().ljust(128) + b"".join(
        x.astype("uint8" if x.dtype == np.uint8 else "<f4").tobytes() for x in p
    )


def decode(blob):
    m, sh = json.loads(blob[:128])
    p = []
    i = 128
    for j, shape in enumerate(sh):
        z = np.frombuffer(
            blob,
            "uint8" if m in ["top2", "mirror"] and j == len(sh) - 1 else "<f4",
            int(np.prod(shape)),
            i,
        ).reshape(shape)
        p.append(z)
        i += z.nbytes
    assert i == len(blob)
    base = p.pop(0)
    a, b = p[:2]
    if m == "bank":
        return base, a @ b
    if m == "hyper":
        return base, b @ (p[2] @ p[3]).reshape(8, 4, 4) @ a
    if m == "mirror":
        p[2] = np.c_[p[2], (1 - abs(p[2]).sum(1)) * np.where(p[3], -1.0, 1.0)].astype(
            "f"
        )
    if m == "affine":
        p[2] = np.c_[p[2], 1 - p[2].sum(1)]
    if m in ["mirror", "ball", "simplex", "dense"]:
        return base, b @ np.einsum("ni,ijk->njk", p[2], maps()) @ a
    d = p[3] if m == "ordinary" else maps()
    return base, b @ (d[p[-1]] * p[2][:, :, None, None]).sum(1) @ a


def world(seed, kind):
    g = np.random.default_rng(seed)
    n = lambda *s: g.normal(0, 0.15, s)
    base = n(32, 32)
    a = n(4, 32)
    b = n(32, 4)

    y = teacher(g, a, b) if kind == "aligned" else n(8, 32, 4) @ n(8, 4, 32)
    noisy = y + g.normal(0, 0.01, y.shape)
    x = g.normal(size=(8, 512, 32)).astype("f")
    for m in ["bank", "hyper", "dense", "top2", "ball", "simplex", "mirror"]:
        start = time.perf_counter()
        blob = pack(m, base, fit(m, a, b, noisy))
        fit_s = time.perf_counter() - start
        start = time.perf_counter()
        w, d = decode(blob)
        pred = x @ (w + d).transpose(0, 2, 1)
        wall = time.perf_counter() - start
        assert np.array_equal(d, decode(bytes(bytearray(blob)))[1])
        err = np.mean((pred - x @ (base + y).transpose(0, 2, 1)) ** 2, (1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            mse=err.mean(),
            worst=err.max(),
            bytes=len(blob),
            adapter=len(blob) - 4096,
            fit_s=fit_s,
            eval_s=wall,
            macs=1024,
            updates=200 if m in ["mirror", "simplex", "ball"] else 0,
            sha=hashlib.sha256(blob).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for s in protocol[stage]["worlds_or_seeds"]
        for k in ["aligned", "private"]
        for r in world(s, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for k in ["aligned", "private"]:
        for m in dict.fromkeys(r["mode"] for r in rows):
            print(
                k,
                m,
                np.mean(
                    [
                        [r[h] for h in ["mse", "adapter", "eval_s"]]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
