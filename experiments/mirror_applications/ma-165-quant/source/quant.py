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
    diff = w[1:] - q[0] * scale[0]
    if m in ("mirror", "few", "many"):
        n = dict(mirror=64, few=16, many=128)[m]
        ids = np.argsort(-abs(diff.reshape(3, -1)), axis=1)[:, :n].astype("<u2")
        a.extend(
            [ids, np.take_along_axis(w[1:].reshape(3, -1), ids, axis=1).astype("<f2")]
        )
    if m == "rank1":
        u, d, v = np.linalg.svd(diff, full_matrices=False)
        a.extend([(u[:, :, :1] * d[:, None, :1]).astype("<f2"), v[:, :1].astype("<f2")])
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
    if m == "rank1":
        return np.concatenate([w, w + a[2].astype("f") @ a[3].astype("f")])
    if m in ("mirror", "few", "many"):
        out = np.tile(w, (4, 1, 1))
        np.put_along_axis(out[1:].reshape(3, -1), a[2], a[3], 1)
        return out
    return np.broadcast_to(w, (4, 64, 64))


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = np.tile(g.normal(size=(64, 64)), (4, 1, 1)).astype("f")
    n = 64 if kind == "aligned" else 1024
    for row in w[1:]:
        row.flat[g.permutation(4096)[:n]] = g.normal(0, 2, n)
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    for m in ["full", "tied", "few", "many", "rank1", "mirror"]:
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
