import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def append(m, prev, k, g):
    old = load(prev)[1] if prev else []
    if m == "full":
        a = [np.concatenate([old[0], k[None]]) if old else k[None]]
    elif m == "latest":
        a = [k]
    elif m in ("map", "walsh"):
        v = (
            np.array([len(old[1]) if old else 0], dtype="u1")
            if m == "walsh"
            else np.packbits(g.random((1, 64)) > 0.5, axis=1)
        )
        a = [
            (old[0] if old else 0) + k * signs(m, v)[0],
            np.concatenate([old[1], v]) if old else v,
        ]
    else:
        base = old[0] if old else k
        mask = (
            np.packbits((base * k).sum(0) >= 0)[None]
            if m != "dedup"
            else np.empty((1, 0), "u1")
        )
        target = base if m == "dedup" else base * signs(m, mask)[0]
        ix = (
            np.flatnonzero((target != k).any(1)).astype("u1")
            if m != "sign"
            else np.empty(0, "u1")
        )
        extra = [mask, np.array([len(ix)], "u1"), ix, k[ix]]
        a = [base] + (
            [np.concatenate([u, v]) for u, v in zip(old[1:], extra)] if old else extra
        )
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
    b = a[0]
    if m in ("map", "walsh"):
        q = q * signs(m, a[1])[:, None, :]
    elif m in ("sign", "dedup", "mirror"):
        b = (
            np.tile(b, (len(q), 1, 1))
            if m == "dedup"
            else b * signs(m, a[1])[:, None, :]
        )
        start = 0
        for j, n in enumerate(a[2]):
            end = start + int(n)
            b[j, a[3][start:end]] = a[4][start:end]
            start = end
    return (q @ b.swapaxes(-1, -2)).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(4, 128, 64)).astype("<f4")
    for j in range(1, 4):
        ix = g.permutation(128)[16 if kind == "aligned" else 128 :]
        k[j, ix] = k[0, ix] * g.choice([-1, 1], 64)
    ids = np.tile(np.arange(128), 4)
    q = k[:, ids] + g.normal(0, 1.5, (4, 512, 64)).astype("f")
    for m in ["full", "latest", "map", "walsh", "dedup", "sign", "mirror"]:
        b = None
        for n in range(1, 5):
            start = time.perf_counter()
            b = append(m, b, k[n - 1], g)
            write = time.perf_counter() - start
            args = load(b)
            y = retrieve(*args, q[:n])
            np.testing.assert_equal(y, retrieve(*load(bytes(bytearray(b))), q[:n]))
            start = time.perf_counter()
            for _ in range(10):
                retrieve(*args, q[:n])
            wall = time.perf_counter() - start
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                stage=n,
                recall=(y == ids).mean(),
                old=(y[:-1] == ids).mean() if n > 1 else None,
                new=(y[-1] == ids).mean(),
                model=len(b),
                eval_s=wall,
                write_s=write,
                queries_s=10 * n * 512 / wall,
                macs_query=8192,
                updates=n,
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
