import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def unit(k):
    return k / np.linalg.norm(k, axis=-1, keepdims=True)


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def export(m, k, g):
    b = k[0]
    d = k[1:] - b
    if m == "full":
        a = [unit(k)]
    elif m == "tied":
        a = [unit(b)]
    elif m == "mean":
        a = [unit(k.mean(0))]
    elif m == "mirror":
        u = np.linalg.svd(np.concatenate(d, axis=1), full_matrices=False)[0][:, :1]
        a = [b, u, u.T @ d]
    elif m == "separate":
        u = np.linalg.svd(d, full_matrices=False)[0][:, :, :1]
        a = [b, u, u.transpose(0, 2, 1) @ d]
    else:
        v = (
            g.permutation(64)[:4].astype("u1")
            if m == "walsh"
            else np.packbits(g.random((4, 64)) > 0.5, axis=1)
        )
        a = [unit((unit(k) * signs(m, v)[:, None, :]).sum(0)), v]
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
    if m in ("mirror", "separate"):
        banks = unit(np.concatenate([a[0][None], a[0] + a[1] @ a[2]]))
        return (q @ banks.transpose(0, 2, 1)).argmax(-1)
    if m == "full":
        return (q @ a[0].transpose(0, 2, 1)).argmax(-1)
    if m in ("map", "walsh"):
        q = q * signs(m, a[1])[:, None, :]
    return (q @ a[0].T).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    b = g.normal(size=(128, 64))
    scalar = g.normal(size=(1 if kind == "aligned" else 3, 128, 1))
    k = np.concatenate([b[None], b + scalar * g.normal(size=(3, 1, 64))]).astype("<f4")
    ids = np.tile(np.arange(128), 4)
    q = unit(k)[:, ids] + g.normal(0, 0.18, (4, 512, 64)).astype("f")
    for m in ["full", "tied", "mean", "map", "walsh", "separate", "mirror"]:
        b = export(m, k, g)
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
            extra_factor_products_batch=24576 if m in ("mirror", "separate") else 0,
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
