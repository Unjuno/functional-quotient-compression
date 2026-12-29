import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def basis(seed):
    return np.linalg.qr(np.random.default_rng(seed).normal(size=(64, 6)))[0].T.astype(
        "f"
    )


def dump(m, seed, w):
    return (
        json.dumps([m, seed, 32, 12, 6, 0.7]).encode().ljust(128)
        + w.astype("f").tobytes()
    )


def load(b):
    m, seed, n, d, k, sd = json.loads(b[:128])
    B = basis(seed)
    z = np.frombuffer(b, "<f4", offset=128)

    def f(c, x, ids=None):
        j = None
        if m == "oracle":
            j = ids
            u = z.reshape(n, k)[ids]
        elif m == "mirror":
            u = c @ z.reshape(d, k)
        elif m == "mean":
            u = np.broadcast_to(z, (len(c), k))
        else:
            a = z[: n * d].reshape(n, d)
            v = z[n * d :].reshape(n, k)
            scores = (2 * c @ a.T - (a * a).sum(1)) / (2 * sd**2)
            j = scores.argmax(1)
            if m == "hard":
                u = v[j]
            else:
                p = np.exp(scores - scores.max(1, keepdims=True))
                u = (p / p.sum(1, keepdims=True)) @ v
        return np.einsum("ni,nij->nj", x, (u @ B).reshape(-1, 8, 8)), u, j

    return f


def run(seed, kind):
    g = np.random.default_rng(seed)

    def rand(*s):
        return g.normal(size=s).astype("f")

    a = rand(32, 12)
    B = basis(seed + 10000)
    u = a @ rand(12, 6) / 12**0.5 if kind == "aligned" else rand(32, 6)
    w = u @ B + 0.025 * rand(32, 64)
    v = w @ B.T
    train = a[:, None] + 0.7 * rand(32, 64, 12)
    ids = np.arange(32).repeat(64)
    c = a[ids] + 0.7 * rand(len(ids), 12)
    x = rand(len(ids), 8)
    target = np.einsum("ni,nij->nj", x, w[ids].reshape(-1, 8, 8))
    bank = np.concatenate([train.mean(1), v], 1)
    params = np.r_[bank[:, :12].flatten(), bank[:, 12:].flatten()]
    coef = np.linalg.lstsq(train.reshape(-1, 12), v[ids], rcond=None)[0]
    for m, p in dict(
        oracle=v, hard=params, soft=params, mean=v.mean(0), mirror=coef
    ).items():
        b = dump(m, seed + 10000, p)
        f = load(b)
        args = (c, x, ids if m == "oracle" else None)
        out, code, j = f(*args)
        np.testing.assert_equal(out, load(bytes(bytearray(b)))(*args)[0])
        if m == "oracle":
            ref = out
        if j is None:
            j = ((code[:, None] - v) ** 2).sum(-1).argmin(1)
        times = []
        for _ in range(24):
            start = time.perf_counter()
            f(*args)
            times.append(time.perf_counter() - start)

        def err(d):
            return float((d * d).sum() / (target**2).sum())

        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=err(out - target),
            routing=err(out - ref),
            representation=err(ref - target),
            cross=float(2 * ((out - ref) * (ref - target)).sum() / (target**2).sum()),
            accuracy=float((j == ids).mean()),
            model=len(b),
            cache=B.nbytes,
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            eval_s=statistics.median(times[3:]),
            examples=len(ids),
            mac_per_query=448 + dict(hard=384, soft=576, mirror=72).get(m, 0),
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
