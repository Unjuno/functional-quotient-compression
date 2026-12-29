import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def quant(k, limit):
    scale = np.maximum(abs(k).max(-1, keepdims=True) / limit, 1e-20)
    q = np.rint(k / scale).astype("i1")
    if limit == 7:
        z = (q + 7).astype("u1")
        q = z[..., ::2] + 16 * z[..., 1::2]
    return [q, scale]


def export(m, k, g):
    if m == "full":
        a = [k]
    elif m == "ind4":
        a = quant(k, 7)
    elif m == "tied":
        a = quant(k[0], 7)
    elif m in ("mirror", "int8"):
        a = quant(k[0], 7 if m == "mirror" else 127) + [
            np.packbits((k * k[0]).sum(1) >= 0, axis=1)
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
    if m in ("map", "walsh", "full"):
        return a[0]
    if m == "int8":
        return a[0] * a[1]
    z = np.stack([a[0] % 16, a[0] // 16], -1).reshape(*a[0].shape[:-1], 64)
    return (z.astype("f") - 7) * a[1]


def retrieve(m, a, q):
    if m in ("map", "walsh", "mirror", "int8"):
        q = q * signs(m, a[-1])[:, None, :]
    return (q @ decode(m, a).swapaxes(-1, -2)).argmax(-1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(4, 128, 64)).astype("<f4")
    if kind == "aligned":
        k = (k[0] * g.choice([-1, 1], (4, 1, 64))).astype("<f4")
    ids = np.tile(np.arange(128), 4)
    q = k[:, ids] + g.normal(0, 1.5, (4, 512, 64)).astype("f")
    modes = ["full", "ind4", "int8", "tied", "map", "walsh", "mirror"]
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
        wall = sum(times[m])
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            recall=(y == ids).mean(),
            other_roles=(y[1:] == ids).mean(),
            model=len(b),
            eval_s=wall,
            queries_s=50 * 2048 / wall,
            macs_query=8192,
            updates=0,
            sha=hashlib.sha256(b).hexdigest(),
            paired_ratios=(np.array(times["ind4"]) / times[m]).tolist(),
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
