import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def export(m, k, w, g):
    if m == "full":
        a = [k, w]
    elif m == "raw":
        a = [k]
    elif m == "pool":
        a = [k, w.mean(0)]
    elif m == "mirror":
        u, d, v = np.linalg.svd(w, full_matrices=False)
        a = [k, u[:, :1] * d[0], v[:1]]
    else:
        v = (
            g.permutation(64)[:4].astype("u1")
            if m == "walsh"
            else np.packbits(g.random((4, 64)) > 0.5, axis=1)
        )
        a = [k, (w * signs(m, v)).sum(0), v]
    return json.dumps([m, 128, 64, [(v.dtype.str, v.shape) for v in a]]).encode().ljust(
        128
    ) + b"".join(v.tobytes() for v in a)


def load(b):
    m, h, v, meta = json.loads(b[:128])
    assert (h, v) == (128, 64)
    a = []
    i = 128
    for typ, s in meta:
        z = np.frombuffer(b, typ, np.prod(s), i).reshape(s)
        a.append(z)
        i += z.nbytes
    assert i == len(b)
    return m, a


def retrieve(m, a, q):
    if m != "raw":
        if m == "mirror":
            bias = a[1] @ a[2]
        elif m in ("map", "walsh"):
            bias = a[1] * signs(m, a[2])
        else:
            bias = a[1].reshape(-1, 64)
        q = q - bias[:, None, :]
    return (q @ a[0].T).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(128, 64)).astype("<f4")
    drift = (
        g.normal(size=(1 if kind == "aligned" else 4, 64))
        * np.array([-3, -2, 2, 3])[:, None]
    )
    cal = g.normal(size=(4, 256, 64))
    w = (
        ((cal + drift[:, None] + g.normal(0, 1.5, cal.shape)) - cal)
        .mean(1)
        .astype("<f4")
    )
    ids = np.tile(np.arange(128), 4)
    q = (k[ids] + drift[:, None] + g.normal(0, 1.5, (4, 512, 64))).astype("f")
    for m in ["full", "raw", "pool", "map", "walsh", "mirror"]:
        b = export(m, k, w, g)
        args = load(b)
        y = retrieve(*args, q)
        np.testing.assert_equal(y, retrieve(*load(bytes(bytearray(b))), q))
        start = time.perf_counter()
        for _ in range(30):
            retrieve(*args, q)
        wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            recall=(y == ids).mean(),
            worst_role=(y == ids).mean(1).min(),
            model=len(b),
            eval_s=wall,
            queries_s=30 * 2048 / wall,
            macs_query=128 * 64,
            correction_products_batch=256 if m == "mirror" else 0,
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
        print(r["mode"], r["recall"], r["model"])
