import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def unit(k):
    return k / np.linalg.norm(k, axis=-1, keepdims=True)


def export(m, k, g):
    ix = np.flatnonzero((k[0] != k[1]).any(1)).astype("u1")
    if m == "full":
        a = [unit(k)]
    elif m == "long":
        a = [unit(k[0])]
    elif m == "replay":
        a = [unit(k[0]), ix, unit(k[1, ix])]
    elif m in ("rank1", "mirror"):
        r = 1 if m == "rank1" else 4
        u, d, v = np.linalg.svd(k[1, ix] - k[0, ix], full_matrices=False)
        a = [k[0], ix, u[:, :r] * d[:r], v[:r]]
    else:
        ids = (
            g.permutation(64)[:2].astype("u1")
            if m == "walsh"
            else np.packbits(g.random((2, 64)) > 0.5, axis=1)
        )
        a = [unit((unit(k) * signs(m, ids)[:, None, :]).sum(0)), ids]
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


def decode(m, a):
    if m in ("mirror", "rank1", "replay"):
        out = np.stack([a[0], a[0]])
        if m == "replay":
            out[1, a[1]] = a[2]
        else:
            out[1, a[1]] += a[2] @ a[3]
            out = unit(out)
        return out
    return a[0]


def retrieve(m, a, q):
    if m in ("map", "walsh"):
        q = q * signs(m, a[1])[:, None, :]
    return (q @ decode(m, a).swapaxes(-1, -2)).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = np.tile(g.normal(size=(128, 64)), (2, 1, 1)).astype("<f4")
    ix = g.permutation(128)[:32]
    k[1, ix] += (
        g.normal(size=(32, 4)) @ g.normal(size=(4, 64)) / 2
        if kind == "aligned"
        else g.normal(size=(32, 64))
    )
    ids = np.tile(np.arange(128), 8)
    q = unit(k)[:, ids] + g.normal(0, 0.18, (2, 1024, 64)).astype("f")
    modes = ["full", "long", "map", "walsh", "replay", "rank1", "mirror"]
    blobs = {m: export(m, k, g) for m in modes}
    args = {m: load(b) for m, b in blobs.items()}
    times = {m: [] for m in modes}
    for r in range(10):
        for m in modes[:: (-1) ** r]:
            start = time.perf_counter()
            for _ in range(5):
                retrieve(*args[m], q)
            times[m].append(time.perf_counter() - start)
    for m, b in blobs.items():
        y = retrieve(*args[m], q)
        np.testing.assert_equal(y, retrieve(*load(bytes(bytearray(b))), q))
        if m == "replay" or (m == "mirror" and kind == "aligned"):
            np.testing.assert_allclose(decode(*args[m]), unit(k), atol=1e-6)
        wall = sum(times[m])
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            recall=(y == ids).mean(),
            changed=(y[1] == ids)[np.isin(ids, ix)].mean(),
            original=(y[0] == ids).mean(),
            factor_macs_batch=32 * 64 * dict(rank1=1, mirror=4).get(m, 0),
            model=len(b),
            eval_s=wall,
            queries_s=50 * 2048 / wall,
            macs_query=8192,
            updates=0,
            sha=hashlib.sha256(b).hexdigest(),
            paired_ratios=(np.array(times["replay"]) / times[m]).tolist(),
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
