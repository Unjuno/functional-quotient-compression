import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path


def export(m, w):
    scale = np.maximum(abs(w).max(-1, keepdims=True) / 7, 1e-20)
    q = np.rint(w / scale)
    i = (q + 7).astype("u1")
    packed = i[..., ::2] + 16 * i[..., 1::2]
    a = [packed[:1], scale[:1]]
    if m == "full":
        a = [packed, scale]
    if m in ("gain", "mirror", "activation"):
        x, y = (q[0] * scale[0]).reshape(64, 32, 2).transpose(2, 0, 1)
        u, v = w.reshape(4, 64, 32, 2).transpose(3, 0, 1, 2)
        dot = (x * u + y * v).sum(1)
        cross = (x * v - y * u).sum(1)
        a.append(
            dot / np.maximum((x * x + y * y).sum(0), 1e-20)
            if m == "gain"
            else np.arctan2(cross, dot)
        )
    if m == "rank1":
        u, d, v = np.linalg.svd(w - q[0] * scale[0], full_matrices=False)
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
    w = (ix.astype("f") - 7) * a[1]
    if m == "mirror":
        return rotate(w, a[2])
    if m == "activation":
        return w, a[2]
    if m == "gain":
        return w * np.repeat(a[2], 2, axis=1)[:, None, :]
    if m == "rank1":
        return w + a[2] @ a[3]
    return np.broadcast_to(w, (4, 64, 64))


def rotate(w, t):
    c = np.cos(t)[:, None, :]
    s = np.sin(t)[:, None, :]
    x, y = w[..., ::2], w[..., 1::2]
    return np.stack([x * c - y * s, y * c + x * s], -1).reshape(len(t), -1, 64)


def apply(x, v):
    return rotate(x @ v[0], v[1]) if isinstance(v, tuple) else x @ v


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = g.normal(size=(4, 64, 64)).astype("f")
    t = g.uniform(-np.pi, np.pi, (4, 32)).astype("f")
    if kind == "aligned":
        w = rotate(w[:1], t)
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    for m in ["full", "tied", "gain", "activation", "rank1", "mirror"]:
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
            apply(x, decode(*args))
        wall = (time.perf_counter() - start) / 100
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=nmse(y, apply(x, v)),
            weight_nmse=nmse(w, apply(np.eye(64, dtype="f"), v)),
            model=len(b),
            decode_s=dec,
            eval_s=wall,
            macs=(1 if m == "activation" else 4) * 512 * 64 * 64,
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
