import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def swap(x):
    return x.reshape(*x.shape[:-1], 8, 2)[..., ::-1].reshape(x.shape)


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


def forward(x, m, ids, p):
    if m == "full":
        return x @ p[0][:, :16] + p[0][:, 16:]
    if m == "residual":
        return x + swap(x) * p[0]
    y = x * p[0] + p[1]
    if m == "always":
        return y + swap(x) * p[2]
    if ids:
        if m == "rank":
            y[ids] += (x[ids] @ p[2]) @ p[3]
        else:
            y[ids] += swap(x[ids]) * p[2]
    return y


def fit(x, y, v, z):
    one = np.ones_like(x)

    def solve(a, b):
        return np.linalg.lstsq(a, b, rcond=None)[0]

    full = np.stack([solve(np.c_[a, np.ones(len(a))], b) for a, b in zip(x, y)]).astype(
        "f"
    )

    def regress(features):
        return np.stack(
            [
                [solve(a, b) for a, b in zip(row, target.T)]
                for row, target in zip(np.stack(features, -1).transpose(0, 2, 1, 3), y)
            ]
        )

    d = regress([x, one])
    pair = regress([x, one, swap(x)])

    def err(p):
        return ((p - z) ** 2).sum((1, 2)) / (z * z).sum((1, 2))

    def parts(c):
        return [c[:, None, :, i] for i in range(c.shape[-1])]

    gain = err(forward(v, "film", [], parts(d))) - err(
        forward(v, "always", [], parts(pair))
    )
    ids = [int(i) for i in (-gain).argsort()[:8] if gain[i] > 0.005]
    chosen = d.copy()
    chosen[ids] = pair[ids, :, :2]
    diff = full[ids, :16] - np.eye(16, dtype="f") * d[ids, None, :, 0]
    u, s, r = np.linalg.svd(diff, full_matrices=False)
    residual = ((y - x) * swap(x)).sum(1, keepdims=True) / (x * x).sum(
        1, keepdims=True
    ).reshape(32, 1, 8, 2)[..., ::-1].reshape(32, 1, 16)
    return dict(
        film=([], parts(d)),
        residual=([], [residual]),
        always=([], parts(pair)),
        full=([], [full]),
        rank=(ids, parts(d) + [u[:, :, :1] * s[:, None, :1], r[:, :1]]),
        mirror=(ids, parts(chosen) + [pair[ids, None, :, 2]]),
    )


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def rand(*s):
        return rng.standard_normal(s).astype("f")

    g, b = 1 + 0.3 * rand(32, 1, 16), 0.2 * rand(32, 1, 16)
    special = rng.choice(32, 8, replace=False)
    c, w = 0.5 * rand(8, 1, 16), 0.125 * rand(8, 16, 16)

    def sample(n):
        x = rand(32, n, 16)
        y = x * g + b
        y[special] += swap(x[special]) * c if kind == "aligned" else x[special] @ w
        return x, y

    train, val = sample(128), sample(64)
    start = time.perf_counter()
    bank = fit(*train, *val)
    elapsed = time.perf_counter() - start
    x, y = sample(512)
    for m, (ids, p) in bank.items():
        blob = pack(m, ids, p)
        state = load(blob)
        np.testing.assert_allclose(forward(x, *state), forward(x, m, ids, p), atol=1e-5)
        times = []
        for _ in range(39):
            start = time.perf_counter()
            out = forward(x, *state)
            times.append(time.perf_counter() - start)
        use = 1 if m in ("full", "always", "residual") else len(ids) / 32
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(((out - y) ** 2).sum() / (y * y).sum()),
            use=use,
            hits=len(set(ids) & set(special)),
            model=len(blob),
            sha=hashlib.sha256(blob).hexdigest(),
            fit_all_s=elapsed,
            eval_s=statistics.median(times[8:]),
            examples=16384,
            mults_per_example=256
            if m == "full"
            else 16
            if m == "residual"
            else 16 + use * (32 if m == "rank" else 16),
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
