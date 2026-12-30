import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def basis(seed, k, d):
    g = np.random.Generator(np.random.PCG64(seed))
    a = g.choice([-1, 1], (k + 16, d)).astype("f")
    return a[:k, None, :] * a[None, k:, :]


def pack(m, w, p, seed):
    k = p.shape[1]
    d = dict(small=16, mirror=32, wide=128, large=512).get(m, 0)
    if d:
        a = basis(seed, k, d)
        z = np.packbits(a[np.arange(k), p].sum(1) >= 0, axis=1)
    elif m == "packed":
        z = p[:, ::2] + 16 * p[:, 1::2]
    else:
        z = p
    h = json.dumps([m, k, d, seed, "PCG64", len(p)]).encode()
    assert len(h) <= 128
    return h.ljust(128) + w.astype("<f4").tobytes() + z.astype("u1").tobytes()


def decode(b):
    m, k, d, seed, _, n = json.loads(b[:128])
    w = np.frombuffer(b, "<f4", 1024, 128).reshape(16, 8, 8)
    z = np.frombuffer(b, "u1", offset=4224).reshape(n, -1)
    if d:
        a = basis(seed, k, d)
        y = np.unpackbits(z, axis=1).astype("f") * 2 - 1
        p = (y @ a.reshape(-1, d).T).reshape(n, k, 16).argmax(2)
    elif m == "packed":
        p = np.stack([z % 16, z // 16], 2).reshape(n, k)
    else:
        p = z
    return w, p, d


def execute(w, p, x):
    for i in p.T:
        x = (x[:, None] @ w[i])[:, 0]
    return x


def run(seed, kind):
    g = np.random.default_rng(seed)
    k = 8 if kind == "aligned" else 16
    w = np.linalg.qr(g.normal(size=(16, 8, 8)))[0].astype("f")
    p = g.integers(16, size=(1024, k))
    x = g.normal(size=(1024, 8)).astype("f")
    target = execute(w, p, x)
    for m in ["explicit", "packed", "small", "mirror", "wide", "large"]:
        b = pack(m, w, p, seed + 100)
        v, q, d = decode(b)
        ts = []
        ds = []
        for _ in range(7):
            t = time.perf_counter()
            v, q, d = decode(b)
            ds.append(time.perf_counter() - t)
            y = execute(v, q, x)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(np.mean((target - y) ** 2)),
            exact=(p == q).all(1).mean(),
            slot=(p == q).mean(),
            model=len(b),
            address=len(b) - 4224,
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            decode_s=statistics.median(ds),
            mac=1024 * k * (64 + 16 * d),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ("aligned", "stress")
        for r in run(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == "mirror":
            print(r)
