import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path


def export(m, w):
    codes = np.rint(w + 7.5).clip(0, 15).astype("u1")
    bits = np.packbits(
        (codes[:, None] >> np.arange(4, dtype="u1")[None, :, None, None]) & 1, axis=-1
    )
    a = [bits[0]]
    if m == "full":
        a = [bits]
    if m == "mirror":
        a.append(bits[1:, :2])
    if m == "low":
        a.append(bits[1:, 2:])
    if m == "three":
        a.append(bits[1:, :1])
    if m == "rank1":
        u, d, v = np.linalg.svd(w - (codes[0].astype("f") - 7.5), full_matrices=False)
        a.extend([u[:, :, :1] * d[:, None, :1], v[:, :1]])
    return json.dumps([m, 64, 4, [(v.dtype.str, v.shape) for v in a]]).encode().ljust(
        128
    ) + b"".join(v.tobytes() for v in a)


def load(b):
    m, h, v, meta = json.loads(b[:128])
    assert (h, v) == (64, 4)
    a = []
    i = 128
    for typ, s in meta:
        z = np.frombuffer(b, typ, np.prod(s), i).reshape(s)
        a.append(z)
        i += z.nbytes
    assert i == len(b)
    return m, a


def decode(m, a):
    bits = a[0] if m == "full" else np.tile(a[0], (4, 1, 1, 1))
    if m == "mirror":
        bits[1:, :2] = a[1]
    if m == "low":
        bits[1:, 2:] = a[1]
    if m == "three":
        bits[1:, :1] = a[1]
    v = (
        np.einsum(
            "rbij,b->rij",
            np.unpackbits(bits, axis=-1),
            np.array([1, 2, 4, 8], dtype="f"),
        )
        - 7.5
    )
    return v + a[1] @ a[2] if m == "rank1" else v


def run(seed, kind):
    g = np.random.default_rng(seed)
    codes = g.integers(16, size=(4, 64, 64))
    if kind == "aligned":
        codes = codes % 4 + 4 * (codes[0] // 4)
    w = (codes - 7.5 + g.uniform(-0.4, 0.4, codes.shape)).astype("f")
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    for m in ["full", "tied", "low", "three", "rank1", "mirror"]:
        b = export(m, w)
        args = load(b)
        v = decode(*args)
        np.testing.assert_equal(v, decode(*load(bytes(bytearray(b)))))
        nmse = lambda a, b: (
            (np.square(a - b).sum((1, 2)) / np.square(a).sum((1, 2))).mean()
        ).item()
        start = time.perf_counter()
        for _ in range(100):
            decode(*args)
        dec = (time.perf_counter() - start) / 100
        start = time.perf_counter()
        for _ in range(100):
            x @ decode(*args)
        wall = (time.perf_counter() - start) / 100
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=nmse(y, x @ v),
            weight_nmse=nmse(w, v),
            model=len(b),
            decode_s=dec,
            eval_s=wall,
            macs=4 * 512 * 64 * 64,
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
        print(r["mode"], r["nmse"], r["model"])
