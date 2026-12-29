import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def rotate(x, theta):
    z = x[..., ::2] + 1j * x[..., 1::2]
    r = z * np.exp(1j * theta[:, None, :])
    return np.stack([r.real, r.imag], -1).reshape(*r.shape[:-1], 64)


def fit(keys):
    z = keys[..., ::2] + 1j * keys[..., 1::2]
    return np.angle((z * z[0].conj()).sum(1))


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def export(m, k, g):
    b = k[0]
    if m == "full":
        a = [k]
    elif m == "tied":
        a = [b]
    elif m == "mirror":
        a = [b, fit(k)]
    else:
        if m == "walsh":
            v = g.permutation(64)[:4].astype("u1")
        else:
            v = np.packbits(
                (k * b).sum(1) >= 0 if m == "diag" else g.random((4, 64)) > 0.5, axis=1
            )
        a = [b if m == "diag" else (k * signs(m, v)[:, None, :]).sum(0), v]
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
    if m == "full":
        return (q @ a[0].transpose(0, 2, 1)).argmax(-1)
    if m == "mirror":
        q = rotate(q, -a[1])
    elif m != "tied":
        q = q * signs(m, a[1])[:, None, :]
    return (q @ a[0].T).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(4, 128, 64)).astype("<f4")
    if kind == "aligned":
        angles = g.uniform(-np.pi, np.pi, (4, 32)).astype("f")
        angles[0] = 0
        k = rotate(k[:1], angles)
    ids = np.tile(np.arange(128), 4)
    q = k[:, ids] + g.normal(0, 1.5, (4, 512, 64)).astype("f")
    for m in ["full", "tied", "diag", "map", "walsh", "mirror"]:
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
