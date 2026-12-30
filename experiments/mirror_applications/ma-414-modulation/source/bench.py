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


def grid(offset):
    a = (np.arange(16) + offset) * np.pi / 8
    return np.stack([np.cos(a), np.sin(a)], 1)


def design(q, m):
    a, b = q.T
    cols = [np.ones(len(q)), a, b]
    if m in ("quad", "angle2"):
        cols.extend([a * a, b * b, a * b])
    return np.stack(cols, 1)


def pair(z):
    return np.concatenate([np.cos(z), np.sin(z)], 1)


def fit(m, y):
    if m == "nearest":
        return y
    if m in ("mirror", "angle2"):
        y = np.arctan2(y[:, 8:], y[:, :8])
    return np.linalg.lstsq(design(grid(0), m), y, rcond=1e-10)[0]


def apply(x, c):
    u, v = x[:, :, 0], x[:, :, 1]
    a, b = c[:, None, :8], c[:, None, 8:]
    return np.stack([a * u - b * v, b * u + a * v], -1)


def forward(q, x, m, _, p):
    if m == "nearest":
        c = p[0][(q @ grid(0).T).argmax(1)]
    else:
        c = design(q, m).astype("f") @ p[0]
        if m in ("mirror", "angle2"):
            c = pair(c)
    return apply(x, c)


def run(seed, kind):
    rng = np.random.default_rng(seed)
    coef = rng.uniform(-1, 1, (3, 8))
    coef[0] *= 0.3
    drift = rng.normal(0, 0.8, 8)
    obs = pair(design(grid(0), "linear") @ coef) + rng.normal(0, 0.01, (16, 16))
    x = rng.normal(size=(256, 8, 2)).astype("f")
    for m in ["nearest", "linear", "quad", "angle2", "mirror"]:
        start = time.perf_counter()
        a = fit(m, obs)
        elapsed = time.perf_counter() - start
        blob = pack(m, 16, [a])
        state = load(blob)
        assert np.array_equal(state[2][0], a.astype("f"))
        errors = {}
        for key, r in [("interpolation", 1), ("outside", 1.6), ("error", 0.4)]:
            q = grid(0.5) * r
            y = apply(
                x,
                pair(
                    design(q, "linear") @ coef
                    + ((r * r - 1) * drift if kind == "stress" else 0)
                ),
            )
            pred = forward(q, x, *state)
            errors[key] = float(((y - pred) ** 2).sum() / (y * y).sum())
        times = []
        for _ in range(39):
            start = time.perf_counter()
            forward(q, x, *state)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            **errors,
            model=len(blob),
            sha=hashlib.sha256(blob).hexdigest(),
            fit_s=elapsed,
            eval_s=statistics.median(times[8:]),
            examples=4096,
            coordinate_dim=2,
            assembly_mac=16 * (32 if m == "nearest" else a.size),
            mults_per_example=32,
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
