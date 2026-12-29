import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path


def export(m, w, router):
    scale = np.maximum(abs(w).max(-1, keepdims=True) / 7, 1e-20)
    q = np.rint(w / scale)
    i = (q + 7).astype("u1")
    packed = i[..., ::2] + 16 * i[..., 1::2]
    a = [packed[:1], scale[:1]]
    if m == "full":
        a = [packed, scale]
    a.append(router)
    d = w[:, 1]
    if m in ("mirror", "gate", "output"):
        a.append(np.packbits((d * d[0]).sum(1 if m == "output" else 2) < 0))
    if m == "rank1":
        u, s, v = np.linalg.svd(d - q[0, 1] * scale[0, 1])
        a.extend([u[:, :, :1] * s[:, None, :1], v[:, :1]])
    return json.dumps([m, 64, 4, [(v.dtype.str, v.shape) for v in a]]).encode().ljust(
        256
    ) + b"".join(v.tobytes() for v in a)


def load(b):
    m, h, v, meta = json.loads(b[:256])
    assert (h, v) == (64, 4)
    a = []
    i = 256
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
    up, down = w[:, 0], w[:, 1]
    gate = None
    if m in ("mirror", "gate", "output"):
        signs = 1 - 2 * np.unpackbits(a[3]).reshape(4, 64).astype("f")
        if m == "gate":
            gate = signs
        else:
            down = down * (signs[:, None, :] if m == "output" else signs[:, :, None])
    if m == "rank1":
        down = down + a[3] @ a[4]
    return up, down, a[2], gate


def forward(x, up, down, r, gate=None):
    ids = (x @ r).argmax(1)
    y = np.empty_like(x)
    for j in range(4):
        mask = ids == j
        h = np.maximum(0, x[mask] @ up[j % len(up)])
        if gate is not None:
            h *= gate[j]
        y[mask] = h @ down[j % len(down)]
    return y


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = g.normal(size=(4, 2, 64, 64)).astype("f")
    signs = g.choice([-1, 1], (4, 64, 1))
    if kind == "aligned":
        w[1:] = w[0]
        w[:, 1] *= signs
    x = g.normal(size=(512, 64)).astype("f")
    r = g.normal(size=(64, 4)).astype("f")
    ids = (x @ r).argmax(1)
    y = forward(x, w[:, 0], w[:, 1], r)
    for m in ["full", "tied", "output", "gate", "rank1", "mirror"]:
        b = export(m, w, r)
        args = load(b)
        v = forward(x, *decode(*args))
        np.testing.assert_equal(v, forward(x, *decode(*load(bytes(bytearray(b))))))

        def error(mask):
            return float(np.square(y[mask] - v[mask]).sum() / np.square(y[mask]).sum())

        start = time.perf_counter()
        for _ in range(100):
            decode(*args)
        dec = (time.perf_counter() - start) / 100
        start = time.perf_counter()
        for _ in range(100):
            forward(x, *decode(*args))
        wall = (time.perf_counter() - start) / 100
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=error(slice(None)),
            loads=np.bincount(ids, minlength=4).tolist(),
            worst=max(error(ids == j) for j in np.unique(ids)),
            model=len(b),
            decode_s=dec,
            eval_s=wall,
            macs=512 * 64 * (128 + 4),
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
