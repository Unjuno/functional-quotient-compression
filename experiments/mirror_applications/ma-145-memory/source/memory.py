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
    elif m == "tied":
        a = [k, w[0]]
    elif m in ("mirror", "rank1"):
        r = 2 if m == "mirror" else 1
        u, d, v = np.linalg.svd(w - w[0], full_matrices=False)
        a = [k, w[0], u[:, :, :r] * d[:, None, :r], v[:, :r]]
    else:
        v = (
            g.permutation(64)[:4].astype("u1")
            if m == "walsh"
            else np.packbits(g.random((4, 64)) > 0.5, axis=1)
        )
        a = [k, (w * signs(m, v)[:, None, :]).sum(0), v]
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
    z = q @ a[1]
    if m in ("mirror", "rank1"):
        z += (q @ a[2]) @ a[3]
    if m in ("map", "walsh"):
        z *= signs(m, a[2])[:, None, :]
    return (z @ a[0].T).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(128, 64)).astype("<f4")
    w = np.linalg.qr(g.normal(size=(4, 64, 64)))[0]
    if kind == "aligned":
        u = w[1:, :, :2]
        w[1:] = w[0] @ (np.eye(64) - 2 * u @ u.transpose(0, 2, 1))
    w = w.astype("<f4")
    ids = np.tile(np.arange(128), 4)
    q = k[ids] @ w.transpose(0, 2, 1) + g.normal(0, 1.5, (4, 512, 64)).astype("f")
    for m in ["full", "tied", "rank1", "map", "walsh", "mirror"]:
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
            macs_query=128 * 64 + 64 * 64 + 128 * dict(mirror=2, rank1=1).get(m, 0),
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
