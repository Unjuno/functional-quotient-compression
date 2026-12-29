import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path


def rotate(x, angles):
    z = x[..., 0] + 1j * x[..., 1]
    r = z * np.exp(1j * angles[:, None])
    return np.stack([r.real, r.imag], -1)


def lloyd(x):
    c = x[:16].astype(float)
    for _ in range(20):
        ix = ((x[:, None] - c) ** 2).sum(-1).argmin(1)
        for j in range(16):
            if np.any(ix == j):
                c[j] = x[ix == j].mean(0)
    return ix.astype("u1"), c.astype("<f4")


def export(m, w):
    blocks = w.reshape(4, -1, 2)
    pairs = [lloyd(x) for x in blocks]
    i, c = pairs[0]
    if m == "full":
        i = np.stack([p[0] for p in pairs])
        c = np.stack([p[1] for p in pairs])
    a = [i[..., ::2] + i[..., 1::2] * 16, c]
    if m == "mirror":
        z = blocks[:, :, 0] + 1j * blocks[:, :, 1]
        a.append(np.angle((z * z[0].conj()).sum(1)))
    if m == "gain":
        a.append((w * w[0]).sum((1, 2)) / (w[0] ** 2).sum())
    if m == "tables":
        a[1] = np.stack(
            [
                blocks[:, i == j].mean(1) if np.any(i == j) else np.zeros((4, 2), "f")
                for j in range(16)
            ],
            1,
        )
    if m == "rank1":
        u, d, v = np.linalg.svd(w - c[i].reshape(64, 64), full_matrices=False)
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
    ix = np.stack([z % 16, z // 16], -1).reshape(*z.shape[:-1], 2048)
    if m in ("full", "tables"):
        return a[1][np.arange(4)[:, None], ix].reshape(4, 64, 64)
    if m == "mirror":
        return rotate(a[1], a[2])[:, ix].reshape(4, 64, 64)
    w = a[1][ix].reshape(64, 64)
    if m == "gain":
        return a[2][:, None, None] * w
    if m == "rank1":
        return w + a[2] @ a[3]
    return np.broadcast_to(w, (4, 64, 64))


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = g.normal(size=(4, 64, 64)).astype("f")
    if kind == "aligned":
        angles = g.uniform(-np.pi, np.pi, 4).astype("f")
        angles[0] = 0
        w = rotate(w[0].reshape(-1, 2), angles).reshape(4, 64, 64)
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    for m in ["full", "tied", "gain", "tables", "rank1", "mirror"]:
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
