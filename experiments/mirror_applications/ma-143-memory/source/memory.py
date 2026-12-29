import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.linalg import hadamard


def signs(m, v):
    if m == "walsh":
        return hadamard(64, dtype="f")[v]
    return np.unpackbits(v, axis=1).astype("f") * 2 - 1


def export(m, k, t, g):
    if m == "full":
        a = [k, t]
    elif m == "tied":
        a = [k]
    elif m in ("mirror", "factor"):
        a = [k, (t - k).mean(1)]
    else:
        v = (
            g.permutation(64)[:4].astype("u1")
            if m == "walsh"
            else np.packbits(g.random((4, 64)) > 0.5, axis=1)
        )
        a = [k, (t * signs(m, v)[:, None, :]).sum(0), v]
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
    fact = (q[:512] @ a[0].T).argmax(1)
    z = q[512:]
    if m == "factor":
        return fact, (z @ a[0].T).argmax(1) + 128 * (z @ a[1].T).argmax(1)
    if m == "tied":
        return fact, (z @ a[0].T).argmax(1)
    if m == "full":
        banks = a[1]
    elif m == "mirror":
        banks = a[0] + a[1][:, None, :]
    else:
        banks = a[1] * signs(m, a[2])[:, None, :]
    return fact, (z @ banks.reshape(512, 64).T).argmax(1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = g.normal(size=(128, 64)).astype("<f4")
    t = k + g.normal(0, 0.6, (4, 1 if kind == "aligned" else 128, 64)).astype("<f4")
    facts = np.tile(np.arange(128), 4)
    ids = np.tile(np.arange(512), 4)
    q = np.concatenate([k[facts], t.reshape(512, 64)[ids]]) + g.normal(
        0, 1.5, (2560, 64)
    ).astype("f")
    for m in ["full", "tied", "factor", "map", "walsh", "mirror"]:
        b = export(m, k, t, g)
        args = load(b)
        f, y = retrieve(*args, q)
        np.testing.assert_equal((f, y), retrieve(*load(bytes(bytearray(b))), q))
        start = time.perf_counter()
        for _ in range(20):
            retrieve(*args, q)
        wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            recall=(y == ids).mean(),
            fact=(f == facts).mean(),
            entity=(y % 128 == ids % 128).mean(),
            episode=(y // 128 == ids // 128).mean(),
            model=len(b),
            eval_s=wall,
            queries_s=20 * 2560 / wall,
            macs_batch=64 * (512 * 128 + 2048 * dict(factor=132, tied=128).get(m, 512)),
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
