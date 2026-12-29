import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def pack(m, ids, p):
    h = json.dumps([m, ids, [a.shape for a in p]], separators=(",", ":")).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(a.astype("<f4").tobytes() for a in p)


def load(b):
    m, ids, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for shape in shapes:
        a = np.frombuffer(b, "<f4", int(np.prod(shape)), i).reshape(shape)
        parts.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, ids, parts


def rotate(x, a):
    u, v = x.reshape(-1, 24, 4, 2).transpose(3, 0, 1, 2)
    c, s = np.cos(a[:, None]), np.sin(a[:, None])
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(-1, 24, 8)


def fit(m, k):
    if m == "full":
        return [k]
    if m in ("two", "four"):
        r = 2 if m == "two" else 4
        u, s, v = np.linalg.svd(k.reshape(8, -1), full_matrices=False)
        return [u[:, :r] * s[:r], v[:r]]
    base = k[np.arange(8) % 2].reshape(8, 24, 4, 2)
    y = k.reshape(base.shape)
    dot = (base * y).sum((1, 3))
    cross = (base[..., 0] * y[..., 1] - base[..., 1] * y[..., 0]).sum(1)
    return [
        k[:2],
        np.arctan2(cross, dot) if m == "mirror" else dot / (base**2).sum((1, 3)),
    ]


def bank(m, p):
    if m == "full":
        return p[0]
    a, b = p
    if m in ("two", "four"):
        return (a @ b).reshape(8, 24, 8)
    x = a[np.arange(8) % 2]
    return rotate(x, b) if m == "mirror" else x * b.repeat(2, 1)[:, None]


def forward(x, m, rule, p):
    z = x.mean(1) * np.sqrt(np.float32(12)) @ p[0]
    a = np.exp(z - z.max(1, keepdims=True))
    w = (a / a.sum(1, keepdims=True)) @ bank(m, p[1:]).reshape(8, -1)
    windows = np.concatenate([x[:, i : i + 10] for i in range(3)], 2)
    return windows @ w.reshape(-1, 24, 8)


def rank(k):
    s = np.linalg.svd(k.reshape(8, -1), compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p.clip(1e-20))).sum()))


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def rand(*s):
        return rng.standard_normal(s).astype("f")

    r = rand(8, 8) * 0.5
    k = rand(8, 24, 8) / 24**0.5
    if kind == "aligned":
        k[2:] = rotate(
            k[np.arange(6) % 2], rng.uniform(-2, 2, (6, 4)).astype("f")
        ) + 0.01 * rand(6, 24, 8)
    x = rand(512, 12, 8)
    y = forward(x, "full", 2, [r, k])
    for m in ["full", "two", "four", "gain", "mirror"]:
        start = time.perf_counter()
        parts = [r, *fit(m, k)]
        elapsed = time.perf_counter() - start
        b = pack(m, 2, parts)
        state = load(b)
        np.testing.assert_allclose(
            forward(x, *state), forward(x, m, 2, parts), atol=1e-5
        )
        times = []
        for _ in range(39):
            start = time.perf_counter()
            out = forward(x, *state)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(((out - y) ** 2).sum() / (y * y).sum()),
            effective=rank(bank(m, state[2][1:])),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=elapsed,
            eval_s=statistics.median(times[8:]),
            examples=512,
            mac_per_example=64 + 8 * 192 + 10 * 192,
            assembly_mac=8 * 192 * dict(two=2, four=4).get(m, 0),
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
