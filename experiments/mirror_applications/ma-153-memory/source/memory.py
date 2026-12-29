import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def export(m, k, t, g):
    if m == "full":
        a = [np.tile(k, (4, 1, 1)), t]
    elif m == "lookup":
        a = [k, t]
    elif m == "tied":
        a = [k, t[0]]
    elif m == "mirror":
        mask = np.packbits(np.unpackbits(t ^ t[0], axis=-1).mean(1) > 0.5, axis=1)
        a = [k, t[0], mask]
    else:
        v = (
            g.permutation(64)[:4].astype("u1")
            if m == "walsh"
            else np.packbits(g.random((4, 64)) > 0.5, axis=1)
        )
        values = np.unpackbits(t, axis=-1).astype("f") * 2 - 1
        a = [k, (values * signs(m, v)[:, None, :]).sum(0).astype("i1"), v]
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
    y = (q @ a[0].swapaxes(-1, -2)).argmax(-1)
    if m in ("full", "lookup"):
        v = a[1][np.arange(4)[:, None], y]
    elif m == "tied":
        v = a[1][y]
    elif m == "mirror":
        v = a[1][y] ^ a[2][:, None, :]
    else:
        v = np.packbits(a[1][y] * signs(m, a[2])[:, None, :] >= 0, axis=-1)
    return y, v


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(128, 64)).astype("<f4")
    t = g.integers(256, size=(4, 128, 8), dtype="u1")
    if kind == "aligned":
        t = t[0] ^ g.integers(256, size=(4, 1, 8), dtype="u1")
    rows = np.tile(np.arange(128), 4)
    q = k[rows] + g.normal(0, 1.5, (4, 512, 64)).astype("f")
    for m in ["full", "lookup", "tied", "map", "walsh", "mirror"]:
        b = export(m, k, t, g)
        args = load(b)
        y, v = retrieve(*args, q)
        correct = (y == rows) & (v == t[:, rows]).all(-1)
        np.testing.assert_equal((y, v), retrieve(*load(bytes(bytearray(b))), q))
        start = time.perf_counter()
        for _ in range(30):
            retrieve(*args, q)
        wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            recall=correct.mean(),
            row_recall=(y == rows).mean(),
            bit_accuracy=1 - np.unpackbits(v ^ t[:, rows]).mean(),
            worst_role=correct.mean(1).min(),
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
