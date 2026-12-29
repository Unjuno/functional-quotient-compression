import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path


bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
signs = (2 * bits - 1).astype("f")


def export(m, w):
    b = w.reshape(-1, 4)
    ix = ((b > 0) @ (1 << np.arange(4))).astype("u1")
    c = np.stack([b[ix == j].mean(0) for j in range(16)])
    if m == "lloyd":
        for _ in range(20):
            ix = ((b[:, None] - c) ** 2).sum(-1).argmin(1).astype("u1")
            for j in range(16):
                if (ix == j).any():
                    c[j] = b[ix == j].mean(0)
    a = [ix[::2] + ix[1::2] * 16]
    if m in ("full", "lloyd"):
        a.append(c)
    if m == "mirror":
        a.append(abs(b).mean(0))
    if m == "binary":
        a.append(
            np.array(
                [[b[(b[:, j] > 0) == s, j].mean() for j in range(4)] for s in (0, 1)],
                dtype="<f2",
            )
        )
    if m in ("scalar", "rank1"):
        a.append(np.array([abs(b).mean()], dtype="f"))
        if m == "rank1":
            u, d, v = np.linalg.svd(w - np.sign(w) * a[1], full_matrices=False)
            a.extend([u[:, :1] * d[0], v[:1]])
    return json.dumps([m, 128, 4, [(v.dtype.str, v.shape) for v in a]]).encode().ljust(
        128
    ) + b"".join(v.tobytes() for v in a)


def load(b):
    m, h, v, meta = json.loads(b[:128])
    assert (h, v) == (128, 4)
    a = []
    i = 128
    for typ, s in meta:
        z = np.frombuffer(b, typ, np.prod(s), i).reshape(s)
        a.append(z)
        i += z.nbytes
    assert i == len(b)
    return m, a


def decode(m, a):
    ix = np.stack([a[0] % 16, a[0] // 16], -1).ravel()
    if m in ("full", "lloyd"):
        c = a[1]
    elif m == "binary":
        c = a[1][bits, np.arange(4)].astype("f")
    else:
        c = signs * a[1]
    w = c[ix].reshape(128, 128)
    return w + a[2] @ a[3] if m == "rank1" else w


def run(seed, kind):
    g = np.random.default_rng(seed)
    mag = (
        np.array([0.5, 1, 1.5, 2])
        if kind == "aligned"
        else g.uniform(0.25, 2.25, (16, 4))
    )
    w = (
        ((mag * signs)[g.permutation(4096) % 16] + g.normal(0, 0.05, (4096, 4)))
        .reshape(128, 128)
        .astype("f")
    )
    x = g.normal(size=(512, 128)).astype("f")
    y = x @ w
    for m in ["full", "lloyd", "binary", "scalar", "rank1", "mirror"]:
        b = export(m, w)
        args = load(b)
        v = decode(*args)
        np.testing.assert_equal(v, decode(*load(bytes(bytearray(b)))))
        nmse = lambda a, b: (
            (np.square(a - b).sum() / np.square(a).sum()).mean()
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
