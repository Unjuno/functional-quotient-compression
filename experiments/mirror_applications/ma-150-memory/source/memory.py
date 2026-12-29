import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def export(m, k, g):
    if m == "full":
        a = [k]
    elif m == "latest":
        a = [k[-1]]
    elif m in ("mirror", "replay"):
        ix = np.stack(
            [np.flatnonzero((k[j] != k[j - 1]).any(1)) for j in range(1, 4)]
        ).astype("u1")
        a = [
            np.concatenate([k[0], k[np.arange(1, 4)[:, None], ix].reshape(-1, 64)]),
            ix,
        ]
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


def decode(m, a):
    if m == "mirror":
        table = np.tile(np.arange(128), (4, 1))
        for j, ix in enumerate(a[1]):
            table[j + 1 :, ix] = 128 + j * len(ix) + np.arange(len(ix))
        return a[0][table]
    if m == "replay":
        out = np.empty((4, 128, 64), dtype="f")
        out[0] = a[0][:128]
        for j, ix in enumerate(a[1]):
            out[j + 1] = out[j]
            out[j + 1, ix] = a[0][128 + j * len(ix) : 128 + (j + 1) * len(ix)]
        return out
    return a[0]


def retrieve(m, a, q):
    if m in ("map", "walsh"):
        q = q * signs(m, a[1])[:, None, :]
    return (q @ decode(m, a).swapaxes(-1, -2)).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(4, 128, 64)).astype("<f4")
    for j in range(1, 4):
        same = g.permutation(128)[16 if kind == "aligned" else 96 :]
        k[j, same] = k[j - 1, same]
    ids = np.tile(np.arange(128), 4)
    stale = (k != k[-1]).any(-1)[:, ids]
    q = k[:, ids] + g.normal(0, 1.5, (4, 512, 64)).astype("f")
    modes = ["full", "latest", "map", "walsh", "replay", "mirror"]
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
        if m in ("mirror", "replay"):
            np.testing.assert_equal(decode(*args[m]), k)
        wall = sum(times[m])
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            recall=(y == ids).mean(),
            stale=(y == ids)[stale].mean(),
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
