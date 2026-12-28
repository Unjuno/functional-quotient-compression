import numpy as np, time, json, sys, csv, hashlib, io
from pathlib import Path

protocol = json.load(open("PROTOCOL.json"))
side = "rank"


def J(n):
    return np.kron(np.eye(n // 2), [[0, -1], [1, 0]])


def basis(a, b):
    return np.stack(
        [b @ a, {"A": b @ a @ J(32), "B": J(32) @ b @ a, "rank": b @ J(4) @ a}[side]]
    )


def fit(m, a, b, y):
    u, s, v = np.linalg.svd(y, full_matrices=False)
    if m == "bank":
        return [u[:, :, :4] * s[:, None, :4], v[:, :4]]
    if m == "tie":
        return [a, b]
    if m == "hyper":
        # Generate the varying factor, with the other factor fixed.
        x = y @ np.linalg.pinv(a) if side == "B" else np.linalg.pinv(b) @ y
        if side == "rank":
            x = x @ np.linalg.pinv(a)
        u, s, v = np.linalg.svd(x.reshape(8, -1), full_matrices=False)
        return [
            *([a] if side == "B" else [b] if side == "A" else [a, b]),
            u[:, :2] * s[:2],
            v[:2],
        ]
    f = basis(a, b).reshape(2, -1)
    c = y.reshape(8, -1) @ np.linalg.pinv(f[:1] if m == "gate" else f)
    if m in ["mirror", "first", "centroid", "all"]:
        import itertools

        theta = np.arctan2(c[:, 1], c[:, 0])
        if m == "all":
            return [a, b, theta[:, None]]
        coords = np.c_[np.cos(theta), np.sin(theta)]
        d = ((coords[:, None] - coords[None]) ** 2).sum(2)
        ids = np.array(list(itertools.combinations(range(8), 4)))
        best = ids[0 if m == "first" else np.argmin(d[ids].min(1).sum(1))]
        j = d[best].argmin(0)
        if m == "centroid":
            z = np.stack([c[j == i].mean(0) for i in range(4)])
        else:
            z = theta[best, None]
        return [a, b, z, j.astype("uint8")]
    return [a, b, c]


def pack(m, base, args):
    p = [base, *args]
    return json.dumps([m, side, [x.shape for x in p]]).encode().ljust(128) + b"".join(
        x.astype("uint8" if x.dtype == np.uint8 else "<f4").tobytes() for x in p
    )


def decode(blob):
    m, r, sh = json.loads(blob[:128])
    assert r == side
    p = []
    i = 128
    for j, shape in enumerate(sh):
        z = np.frombuffer(
            blob,
            "uint8" if j == 4 and m in ["first", "mirror", "centroid"] else "<f4",
            int(np.prod(shape)),
            i,
        ).reshape(shape)
        p.append(z)
        i += z.nbytes
    assert i == len(blob)
    base = p.pop(0)
    if m == "bank":
        return base, p[0] @ p[1]
    if m == "hyper":
        x = p[-2] @ p[-1]
        if r == "B":
            return base, x.reshape(8, 32, 4) @ p[0]
        if r == "A":
            return base, p[0] @ x.reshape(8, 4, 32)
        return base, p[1] @ x.reshape(8, 4, 4) @ p[0]
    a, b = p[:2]
    if m == "tie":
        return base, np.broadcast_to(b @ a, (8, 32, 32))
    c = p[2]
    if m == "gate":
        return base, c[:, :, None] * (b @ a)
    if m in ["mirror", "first", "centroid"]:
        c = c[p[3]]
    if m in ["mirror", "first", "all"]:
        c = np.c_[np.cos(c), np.sin(c)]
    return base, np.einsum("ni,ijk->njk", c, basis(a, b).astype("f"))


def world(seed, kind):
    g = np.random.default_rng(seed)
    n = lambda *s: g.normal(0, 0.15, s)
    base = n(32, 32)
    a = n(4, 32)
    b = n(32, 4)
    angles = g.permutation(np.repeat(g.uniform(-1, 1, 4), 2))
    y = (
        np.einsum("ni,ijk->njk", np.c_[np.cos(angles), np.sin(angles)], basis(a, b))
        if kind == "aligned"
        else n(8, 32, 4) @ n(8, 4, 32)
    )
    noisy = y + g.normal(0, 0.01, y.shape)
    x = g.normal(size=(8, 512, 32)).astype("f")
    for m in ["bank", "first", "centroid", "hyper", "all", "mirror"]:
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
            updates=0,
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
