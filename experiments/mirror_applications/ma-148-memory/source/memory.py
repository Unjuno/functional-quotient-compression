import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def rotate(x, theta):
    z = x[..., ::2] + 1j * x[..., 1::2]
    r = z * np.exp(1j * theta[:, None, :])
    return np.stack([r.real, r.imag], -1).reshape(*r.shape[:-1], 64)


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def export(m, b, k, u, v, g):
    if m == "full":
        a = [k]
    elif m == "query":
        a = [b, u]
    elif m == "document":
        a = [b, v]
    elif m == "fused":
        a = [b, v - u]
    elif m == "mirror":
        a = [b, u, v]
    else:
        ids = (
            g.permutation(64)[:4].astype("u1")
            if m == "walsh"
            else np.packbits(g.random((4, 64)) > 0.5, axis=1)
        )
        a = [(k * signs(m, ids)[:, None, :]).sum(0), ids]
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


def scores(m, a, q):
    b = a[0]
    if m in ("query", "mirror"):
        q = rotate(q, a[1])
    if m in ("document", "mirror", "fused"):
        b = rotate(b, a[-1])
    if m in ("map", "walsh"):
        q = q * signs(m, a[1])[:, None, :]
    return q @ b.swapaxes(-1, -2)


def retrieve(m, a, q):
    return scores(m, a, q).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    base = g.normal(size=(1, 128, 64)).astype("<f4")
    u, v = g.uniform(-np.pi, np.pi, (2, 4, 32)).astype("<f4")
    k = (
        rotate(base, v - u)
        if kind == "aligned"
        else g.normal(size=(4, 128, 64)).astype("<f4")
    )
    ids = np.tile(np.arange(128), 4)
    q = k[:, ids] + g.normal(0, 1.5, (4, 512, 64)).astype("f")
    for m in ["full", "query", "document", "fused", "map", "walsh", "mirror"]:
        b = export(m, base, k, u, v, g)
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
            rotated_pairs_batch=32
            * (
                2048 * (m in ("query", "mirror"))
                + 512 * (m in ("document", "mirror", "fused"))
            ),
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
