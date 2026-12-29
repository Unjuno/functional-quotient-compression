import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def export(m, k, t, g):
    banks = k[np.argsort(t, axis=1)]
    if m == "full":
        a = [banks]
    elif m == "lookup":
        a = [k, t]
    elif m == "mirror":
        a = [k, np.stack([(t[:, 1] - t[:, 0]) % 128, t[:, 0]], 1)]
    elif m == "shift":
        a = [
            k,
            np.array(
                [np.bincount((row - np.arange(128)) % 128).argmax() for row in t],
                dtype="u1",
            ),
        ]
    else:
        v = (
            g.permutation(64)[:4].astype("u1")
            if m == "walsh"
            else np.packbits(g.random((4, 64)) > 0.5, axis=1)
        )
        a = [(banks * signs(m, v)[:, None, :]).sum(0), v]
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
    if m in ("map", "walsh"):
        q = q * signs(m, a[1])[:, None, :]
    y = (q @ a[0].T).argmax(-1)
    if m == "mirror":
        return (y * a[1][:, :1] + a[1][:, 1:]) % 128
    if m == "shift":
        return (y + a[1][:, None]) % 128
    if m == "lookup":
        return np.take_along_axis(a[1], y, axis=1)
    return y


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(128, 64)).astype("<f4")
    t = (
        (
            (2 * g.integers(1, 64, (4, 1)) + 1) * np.arange(128)
            + g.integers(128, size=(4, 1))
        )
        % 128
        if kind == "aligned"
        else np.stack([g.permutation(128) for _ in range(4)])
    ).astype("u1")
    rows = np.tile(np.arange(128), 4)
    ids = t[:, rows]
    q = k[rows] + g.normal(0, 1.5, (4, 512, 64)).astype("f")
    for m in ["full", "lookup", "shift", "map", "walsh", "mirror"]:
        b = export(m, k, t, g)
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
