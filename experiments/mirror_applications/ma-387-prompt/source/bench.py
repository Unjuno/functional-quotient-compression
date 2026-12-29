import numpy as np, json, statistics, hashlib, time, sys, csv
from pathlib import Path


def norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-10)


def err(y, z):
    return float(((y - z) ** 2).sum() / (z * z).sum())


def pack(m, parts):
    h = json.dumps(
        [m, [[p.shape, p.dtype.str] for p in parts]], separators=(",", ":")
    ).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(p.tobytes() for p in parts)


def load(b):
    m, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for s, d in shapes:
        a = np.frombuffer(b, d, int(np.prod(s)), i).reshape(s)
        parts.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, parts


def signs(n, seed):
    return (
        2 * np.random.default_rng(seed).integers(2, size=(n, 64), dtype=np.int8) - 1
    ).astype("f")


def encode(m, x):
    n = len(x)
    if m == "full":
        p = [x]
    elif m == "int8":
        scale = abs(x).max(1, keepdims=True).clip(1e-10) / 127
        p = [(x / scale).round().astype("i1"), scale]
    elif m == "svd":
        r = min(n, 1280 // (64 + n))
        u, s, v = np.linalg.svd(x, full_matrices=False)
        p = [u[:, :r] * s[:r], v[:r]]
    else:
        p = [(x * signs(n, 387)).reshape(-1, 16, 64).sum(0)]
        if m == "mirror":
            p.append(np.linalg.svd(x, full_matrices=False)[2][:4])
    return pack([m, n, 387, 16], p)


def decode(meta, p):
    m, n, seed, k = meta
    if m == "full":
        return p[0][np.arange(n)]
    if m == "int8":
        return p[0] * p[1]
    if m == "svd":
        return p[0] @ p[1]
    z = p[0][np.arange(n) % k] * signs(n, seed)
    return z @ p[1].T @ p[1] if m == "mirror" else z


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def rand(*s):
        return rng.standard_normal(s).astype("f")

    bank = (
        rand(128, 4) @ rand(4, 64) / 2 + 0.03 * rand(128, 64)
        if kind == "aligned"
        else rand(128, 64)
    )
    for n in [16, 32, 64, 128]:
        x = bank[:n]
        for m in ["full", "raw", "int8", "svd", "mirror"]:
            start = time.perf_counter()
            b = encode(m, x)
            fit = time.perf_counter() - start
            state = load(b)
            times = []
            for _ in range(39):
                start = time.perf_counter()
                y = decode(*state)
                times.append(time.perf_counter() - start)
            hit = (norm(y) @ norm(x).T).argmax(1) == np.arange(n)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                count=n,
                error=err(y, x),
                accuracy=float(hit.mean()),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                fit_s=fit,
                eval_s=statistics.median(times[8:]),
                mac=n
                * 64
                * (8 if m == "mirror" else state[1][1].shape[0] if m == "svd" else 0),
                sign_products=n * 64 if m in ("mirror", "raw") else 0,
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
