import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path


def fit(x):
    c = [x[0]]
    dist = np.full(len(x), np.inf)
    for _ in range(15):
        dist = np.minimum(dist, ((x - c[-1]) ** 2).sum(1))
        c.append(x[dist.argmax()])
    c = np.array(c)
    for _ in range(12):
        z = ((x[:, None] - c) ** 2).sum(-1).argmin(1)
        for j in np.unique(z):
            c[j] = x[z == j].mean(0)
    return z, c


def export(m, w):
    x = w.reshape(4, 256, 2, 8).transpose(0, 2, 1, 3)
    pairs = [fit(y) for role in x[: 4 if m == "full" else 1] for y in role]
    z = np.array([p[0] for p in pairs], dtype="u1").reshape(-1, 2, 256)
    c = np.array([p[1] for p in pairs]).reshape(-1, 2, 16, 8)
    a = [z[..., ::2] + 16 * z[..., 1::2], c]
    if m in ("mirror", "refit", "offset"):
        target = np.zeros((3, 2, 16, 8), "f")
        for k in range(2):
            for j in np.unique(z[0, k]):
                target[:, k, j] = x[1:, k][:, z[0, k] == j].mean(1)
        if m == "refit":
            a.append(target)
        elif m == "offset":
            a.append((target - c).mean(-1, keepdims=True))
        else:
            a.append(
                (target * c).sum(-1, keepdims=True)
                / np.maximum((c * c).sum(-1, keepdims=True), 1e-20)
            )
    if m == "rank1":
        u, d, v = np.linalg.svd(w[1:] - decode("tied", a)[0])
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
    b, c = a[:2]
    z = np.stack([b % 16, b // 16], -1).reshape(-1, 2, 256)
    if m in ("mirror", "offset", "refit"):
        more = c * a[2] if m == "mirror" else c + a[2] if m == "offset" else a[2]
        c = np.concatenate([c, more])
    y = (
        c[np.arange(len(c))[:, None, None], np.arange(2)[None, :, None], z]
        .transpose(0, 2, 1, 3)
        .reshape(-1, 64, 64)
    )
    if m == "rank1":
        return np.concatenate([y, y + a[2] @ a[3]])
    return np.broadcast_to(y, (4, 64, 64))


def run(seed, kind):
    g = np.random.default_rng(seed)
    c = g.normal(size=(4, 2, 16, 8))
    z = g.integers(16, size=(4, 256, 2))
    gain = g.lognormal(0, 0.5, (3, 2, 16, 1))
    if kind == "aligned":
        c[1:] = c[0] * gain
        z[1:] = z[0]
    w = (
        (
            c[np.arange(4)[:, None, None], np.arange(2), z]
            + g.normal(0, 0.03, (4, 256, 2, 8))
        )
        .reshape(4, 64, 64)
        .astype("f")
    )
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    for m in ["full", "tied", "offset", "refit", "rank1", "mirror"]:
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
