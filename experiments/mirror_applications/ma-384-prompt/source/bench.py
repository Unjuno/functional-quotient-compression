import numpy as np, json, statistics, hashlib, time, sys, csv
from pathlib import Path


def norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-10)


def err(y, z):
    return float(((y - z) ** 2).sum() / (z * z).sum())


def factor(x):
    u, s, v = np.linalg.svd(x, full_matrices=False)
    return [u[:, :8] * s[:8], v[:8]]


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


def encode(m, x):
    k, v = x[:, :32], x[:, 32:]
    if m == "mirror":
        parts = factor(x)
    elif m == "int8":
        scale = abs(x).max(1, keepdims=True).clip(1e-10) / 127
        parts = [(x / scale).round().astype("i1"), scale]
    else:
        parts = (factor(k) if m in ["keys", "separate"] else [k]) + (
            factor(v) if m in ["values", "separate"] else [v]
        )
    return pack(m, parts)


def decode(m, p):
    if m in ["mirror", "int8"]:
        x = p[0] @ p[1] if m == "mirror" else p[0] * p[1]
        return x[:, :32], x[:, 32:]
    return (
        p[0] @ p[1] if m in ["keys", "separate"] else p[0],
        p[-2] @ p[-1] if m in ["values", "separate"] else p[-1],
    )


def forward(q, state):
    k, v = decode(*state)
    ids = (norm(q) @ norm(k).T).argmax(1)
    return ids, v[ids]


def world(seed, kind):
    rng = np.random.default_rng(seed)

    def rand(*s):
        return rng.standard_normal(s).astype("f")

    z, other = rand(64, 8), rand(64, 8)
    a = rand(8, 96) / 8**0.5
    x = z @ a
    if kind == "stress":
        x[:, 32:] = other @ a[:, 32:]
    x += 0.05 * rand(64, 96)
    ids = np.repeat(np.arange(64), 32)
    q = norm(x[:, :32])[ids] + 0.12 * rand(len(ids), 32)
    return x, q, ids


def run(seed, kind):
    x, q, ids = world(seed, kind)
    for m in ["full", "keys", "values", "separate", "int8", "mirror"]:
        before = encode(m, x[:32])
        old = forward(q[:1024], load(before))[0]
        start = time.perf_counter()
        b = encode(m, x)
        fit = time.perf_counter() - start
        state = load(b)
        k, v = decode(*state)
        times = []
        for _ in range(39):
            start = time.perf_counter()
            pred, out = forward(q, state)
            times.append(time.perf_counter() - start)
        hit = pred == ids
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err(out, x[ids, 32:]),
            oracle=err(v, x[:, 32:]),
            accuracy=float(hit.mean()),
            drop=float((old == ids[:1024]).mean() - hit[:1024].mean()),
            model=len(b),
            initial=len(before),
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=fit,
            eval_s=statistics.median(times[8:]),
            examples=len(ids),
            mac=2048 * 64 * 32
            + 512 * dict(mirror=96, separate=96, keys=32, values=64).get(m, 0),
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
