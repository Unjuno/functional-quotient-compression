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


idx = np.arange(16)
mask = idx % 5 != 0
design = np.c_[np.eye(4)[idx // 4], np.eye(4)[idx % 4]]


def fit(m, a, b, y):
    if m == "bank":
        u, s, v = np.linalg.svd(y, full_matrices=False)
        return [u[:, :, :4] * s[:, None, :4], v[:, :4]]
    if m == "tie":
        return [a, b]
    if m == "hyper":
        u, s, v = np.linalg.svd(
            (np.linalg.pinv(b) @ y @ np.linalg.pinv(a)).reshape(12, -1),
            full_matrices=False,
        )
        return [a, b, u[:, :2] * s[:2], v[:2]]
    c = y.reshape(12, -1) @ np.linalg.pinv(basis(a, b).reshape(2, -1))
    D = np.linalg.pinv(design[mask])
    if m == "additive":
        return [a, b, D @ c]
    t = D @ np.arctan2(c[:, 1], c[:, 0])
    if m == "complex":
        return [a, b, np.c_[np.cos(t), np.sin(t)]]
    return [a, b, t]


def pack(m, base, args):
    p = [base, *args]
    return json.dumps([m, side, [x.shape for x in p]]).encode().ljust(128) + b"".join(
        x.astype("<f4").tobytes() for x in p
    )


def decode(blob):
    m, r, sh = json.loads(blob[:128])
    assert r == side
    p = []
    i = 128
    for shape in sh:
        z = np.frombuffer(blob, "<f4", int(np.prod(shape)), i).reshape(shape)
        p.append(z)
        i += z.nbytes
    assert i == len(blob)
    base = p.pop(0)
    a, b = p[:2]
    if m in ["bank", "hyper"]:
        z = a @ b if m == "bank" else b @ (p[2] @ p[3]).reshape(12, 4, 4) @ a
        out = np.tile(z.mean(0), (16, 1, 1))
        out[mask] = z
        return base, out
    if m == "tie":
        return base, np.tile(b @ a, (16, 1, 1))
    g = p[2]
    if m == "complex":
        q = g[:, 0] + 1j * g[:, 1]
        z = q[idx // 4] * q[4 + idx % 4]
        c = np.c_[z.real, z.imag]
    elif m == "mirror":
        t = design @ g
        c = np.c_[np.cos(t), np.sin(t)]
    else:
        c = design @ g
    return base, np.einsum("ni,ijk->njk", c, basis(a, b)).astype("f")


def world(seed, kind):
    g = np.random.default_rng(seed)
    n = lambda *s: g.normal(0, 0.15, s)
    base = n(32, 32)
    a = n(4, 32)
    b = n(32, 4)
    angles = design @ g.uniform(-0.7, 0.7, 8)
    y = (
        np.einsum("ni,ijk->njk", np.c_[np.cos(angles), np.sin(angles)], basis(a, b))
        if kind == "aligned"
        else n(16, 32, 4) @ n(16, 4, 32)
    )
    noisy = y + g.normal(0, 0.01, y.shape)
    x = g.normal(size=(16, 512, 32)).astype("f")
    for m in ["bank", "tie", "additive", "hyper", "complex", "mirror"]:
        start = time.perf_counter()
        blob = pack(m, base, fit(m, a, b, noisy[mask]))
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
            mse=err[~mask].mean(),
            seen=err[mask].mean(),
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
