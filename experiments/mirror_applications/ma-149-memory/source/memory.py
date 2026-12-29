import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


pairs = np.array(np.triu_indices(4, 1)).T


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def export(m, b, k, v, g):
    if m == "full":
        a = [k]
    elif m in ("mirror", "fused", "top"):
        a = [b, v]
    else:
        ids = (
            g.permutation(64)[:6].astype("u1")
            if m == "walsh"
            else np.packbits(g.random((6, 64)) > 0.5, axis=1)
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
    if m == "full":
        return q @ a[0].swapaxes(-1, -2)
    gates = signs(m, a[1])
    if m in ("map", "walsh"):
        return (q * gates[:, None, :]) @ a[0].T
    first, second = gates[pairs].transpose(1, 0, 2)[:, :, None, :]
    if m == "mirror":
        return ((q * first) @ a[0].T + (q * second) @ a[0].T) * 0.5
    return (q * (first if m == "top" else (first + second) * 0.5)) @ a[0].T


def retrieve(m, a, q):
    return scores(m, a, q).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    base = g.normal(size=(128, 64)).astype("<f4")
    v = np.packbits(g.random((4, 64)) > 0.5, axis=1)
    k = (
        base * signs("mirror", v)[pairs].mean(1)[:, None, :]
        if kind == "aligned"
        else g.normal(size=(6, 128, 64)).astype("<f4")
    )
    ids = np.tile(np.arange(128), 4)
    q = k[:, ids] + g.normal(size=(6, 512, 64)).astype("f")
    for m in ["full", "top", "fused", "map", "walsh", "mirror"]:
        b = export(m, base, k, v, g)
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
            queries_s=30 * 3072 / wall,
            macs_query=128 * 64 * (1 + (m == "mirror")),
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
