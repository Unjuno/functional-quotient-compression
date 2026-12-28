from pathlib import Path
from statistics import mean
from time import perf_counter as clock
import numpy as np, json, csv, sys, hashlib

parents = np.array(
    [
        [0, 1, 2, 3, 4, 5, 6],
        [0] * 7,
        [0, 0, 1, 1, 2, 2, 3],
        [0, 1, 2, 3, 3, 3, 3],
        [0, 0, 0, 0, 1, 1, 1],
        [0, 0, 0, 3, 4, 5, 6],
    ],
    dtype="u1",
)


def lap(p):
    a = np.zeros((len(p), 8, 8))
    a[np.arange(len(p))[:, None], np.arange(1, 8), p] = 1
    a += a.transpose(0, 2, 1).copy()
    return a - np.eye(8) * a.sum(2)[:, :, None]


def features(q, v, u, L):
    return np.stack([q, v, q @ L, v @ L, u], -1)


def body(rng, p, m, g):
    mass = rng.uniform(*m, (len(p), 8))
    gain = rng.uniform(*g, mass.shape)
    w = np.stack([-2 / mass, -0.3 / mass, 4 / mass, 0.2 / mass, gain / mass], -1)
    return w, mass


def calibrate(rng, p, w):
    X = features(*rng.normal(size=(3, len(p), 64, 8)), lap(p)).swapaxes(1, 2)
    y = (X * w[:, :, None, :]).sum(-1) + rng.normal(0, 0.05, X.shape[:-1])
    return (np.linalg.pinv(X) @ y[..., None])[..., 0]


def fit(m, src, w):
    s = src.reshape(-1, 5)
    mu = s.mean(0)
    if m == "full":
        return [w]
    if m == "mean":
        return [mu]
    if m == "embed":
        c = (s - mu)[:, [0, 4]]
        return [mu, np.linalg.lstsq(c, s - mu, rcond=None)[0], (w - mu)[:, :, [0, 4]]]
    v = np.linalg.svd(s - mu, full_matrices=False)[2][: int(m[-1])]
    return [mu, v, (w - mu) @ v.T]


def codec(m, p, x):
    a = [p] + [v.astype("<f4") for v in x]
    header = json.dumps([m, 0.04, [v.shape for v in a]]).encode()
    assert len(header) <= 128
    b = header.ljust(128) + b"".join(v.tobytes() for v in a)
    mode, dt, shapes = json.loads(b[:128])
    i = 128
    out = []
    for k, s in enumerate(shapes):
        v = np.frombuffer(b, "<f4" if k else "u1", np.prod(s), i).reshape(s)
        out.append(v)
        i += v.nbytes
    assert i == len(b) and all(np.array_equal(u, v) for u, v in zip(a, out))
    p, *z = out
    w = z[0] if len(z) == 1 else z[0] + z[2] @ z[1]
    return lap(p), w, len(b), hashlib.sha256(b).hexdigest()


def rollout(L, w, q, v, U):
    if w.ndim == 3:
        w = w[:, None]
    states = []
    for u in U:
        v = v + 0.04 * (features(q, v, u, L) * w).sum(-1)
        q = q + 0.04 * v
        states.append(np.stack([q, v], -1))
    return np.array(states)


def energy(x, L, mass):
    q, v = (x[:, :, :64, :, 0], x[:, :, :64, :, 1])
    return (0.5 * mass[:, None] * v * v + q * q - 2 * q * (q @ L)).sum(-1)


def run(seed, fresh):
    rng = np.random.default_rng(seed)
    source = np.tile(parents[:3], (8, 1))
    sw, _ = body(rng, source, (0.8, 1.2), (0.8, 1.2))
    src = calibrate(rng, source, sw)
    p = parents[3:5] if fresh else parents[5:]
    true, mass = body(
        rng, p, (1.3, 1.6) if fresh else (0.9, 1.1), (0.5, 0.7) if fresh else (0.9, 1.1)
    )
    calib = calibrate(rng, p, true)
    q, v = rng.normal(size=(2, len(p), 128, 8))
    u = rng.normal(size=(100, len(p), 128, 8))
    u[:, :, :64] = 0
    L = lap(p)
    ref = rollout(L, true, q, v, u)
    e = energy(ref, L, mass)
    for m in ["mean", "pca1", "pca2", "pca3", "embed", "full"]:
        start = clock()
        x = fit(m, src, calib)
        build = clock() - start
        start = clock()
        l, w, size, h = codec(m, p, x)
        cold = clock() - start
        start = clock()
        y = rollout(l, w, q, v, u)
        wall = clock() - start
        error = (y - ref) ** 2
        drift = abs(energy(y, L, mass) / e - 1)
        yield dict(
            seed=seed,
            method=m,
            mse=error.mean(),
            free=error[:, :, :64].mean(),
            driven=error[:, :, 64:].mean(),
            energy=drift.mean(),
            last_energy=drift[-1].mean(),
            bytes=size,
            state_bytes=q[0, 0].nbytes * 2,
            build_s=build,
            cold_s=cold,
            rollout_s=wall,
            step_s=wall / (100 * 128 * len(p)),
            macs_step=168,
            updates=0,
            calibration_transitions=64 * (24 + len(p)),
            targets=len(p),
            rollouts=128 * len(p),
            sha256=h,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = [
        r
        for s in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]
        for r in run(s, mode == "fresh")
    ]
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in sorted(set(r["method"] for r in rows)):
        print(
            m,
            *[
                mean(r[k] for r in rows if r["method"] == m)
                for k in ["mse", "energy", "bytes", "step_s"]
            ],
        )
