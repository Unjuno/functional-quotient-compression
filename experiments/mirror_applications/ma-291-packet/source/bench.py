import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def write(m, x):
    if m == "mirror":
        a = x * np.pi / 8
        return np.stack([np.cos(a).sum(1), np.sin(a).sum(1)], 1).astype("f")
    if m == "mean":
        return np.stack([x.sum(1), np.full(len(x), 8)], 1).astype("f")
    if m == "hist":
        return (x[:, :, None] == np.arange(16)).sum(1, dtype="i4")
    return np.empty((len(x), 0), "f")


def decode(m, a, seed):
    n = len(a)
    p = np.zeros((n, 16))
    if m == "random":
        p.fill(1 / 16)
    else:
        if m == "mirror":
            c = np.arctan2(a[:, 1], a[:, 0]) * 8 / np.pi
        elif m == "mean":
            c = a[:, 0] / a[:, 1]
        elif m == "hist":
            c = a.argmax(1)
        else:
            c = np.zeros(n)
        for d in [-1, 1]:
            p[np.arange(n), (np.rint(c).astype(int) + d) % 16] = 0.5
    p = 0.99 * p + 0.01 / 16
    branch = (p.cumsum(1) < np.random.default_rng(seed).random((n, 1))).sum(1)
    return p, (branch[:, None] + np.arange(4) * 2) % 16


def dump(m, a, seed):
    return (
        json.dumps([m, seed, a.shape, a.dtype.str, 16, 4, 2, 0.01]).encode().ljust(128)
        + a.tobytes()
    )


def replay(b):
    m, seed, shape, dt, *_ = json.loads(b[:128])
    return decode(m, np.frombuffer(b, dt, offset=128).reshape(shape), seed)


def run(seed, kind):
    g = np.random.default_rng(seed)
    n = 4096
    c = g.integers(16, size=(n, 1))
    offset = (
        g.integers(2, size=(n, 8)) * 8 if kind == "stress" else np.zeros((n, 8), int)
    )
    x = (c + offset + np.rint(g.normal(size=(n, 8))).astype(int)) % 16
    support = (c + ([-1, 1, 7, 9] if kind == "stress" else [-1, 1])) % 16
    for m in ["static", "random", "mean", "hist", "mirror"]:
        a = write(m, x)
        b = dump(m, a, seed + 10000)
        p, path = decode(m, a, seed + 10000)
        for old, new in zip((p, path), replay(b)):
            np.testing.assert_equal(old, new)
        times = []
        for _ in range(24):
            start = time.perf_counter()
            decode(m, write(m, x), seed + 10000)
            times.append(time.perf_counter() - start)
        wall = statistics.median(times[3:])
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=float(-np.log(np.take_along_axis(p, support, 1)).mean()),
            valid=float((path[:, :1] == support).any(1).mean()),
            model=len(b),
            state=len(a[:1].tobytes()),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            eval_s=wall,
            examples=n,
            tokens_s=4 * n / wall,
            observations_per_plan=8,
            path_candidates=16,
            write_trig_calls_per_plan=16 if m == "mirror" else 0,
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
