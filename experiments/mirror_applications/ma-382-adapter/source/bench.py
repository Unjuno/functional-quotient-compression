import numpy as np, json, time, csv, statistics, sys, hashlib
from scipy.optimize import nnls
from pathlib import Path


def pack(m, parts):
    h = json.dumps([m, [p.shape for p in parts]]).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(p.astype("<f4").tobytes() for p in parts)


def load(b):
    m, shapes = json.loads(b[:128])
    parts = []
    i = 128
    for s in shapes:
        p = np.frombuffer(b, "<f4", int(np.prod(s)), i).reshape(s)
        parts.append(p)
        i += p.nbytes
    assert i == len(b)
    return m, parts


def decode(m, p):
    if m == "compiled":
        return p[0]
    if m == "mirror":
        u, v, z, c = p
        return (u * (c @ z)[:, None, :]) @ v.T
    a, b, c = p
    if m == "factor":
        return (c @ a.reshape(8, -1)).reshape(16, 16, 4) @ (
            c @ b.reshape(8, -1)
        ).reshape(16, 4, 16)
    return (c @ (a @ b).reshape(8, -1)).reshape(16, 16, 16)


def fit(x, y, w, positive=False):
    design = (x[:, None] @ w).reshape(16, 8, -1).transpose(0, 2, 1).astype(float)

    def solve(a, b):
        if positive:
            return nnls(a, b, maxiter=500)[0]
        return np.linalg.lstsq(a, b, rcond=1e-6)[0]

    return np.stack(
        [solve(a, b.flatten().astype(float)) for a, b in zip(design, y)]
    ).astype("f")


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def frames():
        return np.linalg.qr(rng.normal(size=(8, 16, 4)))[0].astype("f")

    l, r = frames(), frames()
    if kind == "aligned":
        l[:] = l[0].copy()
        r[:] = r[0].copy()
    sign = rng.choice([-1, 1], (8, 1, 4)).astype("f")
    a = l * sign * rng.normal(size=(8, 1, 4)).astype("f")
    b = (r * sign).transpose(0, 2, 1)
    w = a @ b
    u, v = np.linalg.qr(a[0])[0], b[0].T
    z = np.diagonal(u.T @ w @ v, axis1=1, axis2=2).copy()
    approx = (u * z[:, None, :]) @ v.T
    coeff = np.stack(
        [rng.permutation([1, 1, -1, -1, 0, 0, 0, 0]) for _ in range(16)]
    ).astype("f")
    target = (coeff @ w.reshape(8, -1)).reshape(16, 16, 16)
    x = rng.normal(size=(16, 8, 16)).astype("f")
    query = rng.normal(size=(16, 256, 16)).astype("f")
    y = query @ target
    for m in ["full", "positive", "factor", "compiled", "mirror"]:
        start = time.perf_counter()
        c = fit(x, x @ target, approx if m == "mirror" else w, m == "positive")
        parts = [u, v, z, c] if m == "mirror" else [a, b, c]
        if m == "compiled":
            parts = [decode("full", parts)]
        prep = time.perf_counter() - start
        payload = pack(m, parts)
        state = load(payload)
        weights = decode(*state)
        np.testing.assert_allclose(weights, decode(m, parts), rtol=1e-5, atol=1e-5)
        times = []
        for _ in range(39):
            start = time.perf_counter()
            out = query @ decode(*state)
            times.append(time.perf_counter() - start)
        ref = c @ (approx if m == "mirror" else w).reshape(8, -1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(((out - y) ** 2).sum() / (y * y).sum()),
            interference=float(
                np.linalg.norm(weights.reshape(16, -1) - ref) / np.linalg.norm(ref)
            ),
            model=len(payload),
            sha=hashlib.sha256(payload).hexdigest(),
            fit_s=prep,
            eval_s=statistics.median(times[8:]),
            examples=4096,
            mac_per_example=256,
            assembly_mac=dict(
                mirror=16 * 8 * 4 + 16 * 256 * 4,
                factor=2 * 16 * 8 * 64 + 16 * 256 * 4,
                compiled=0,
            ).get(m, 8 * 256 * 4 + 16 * 8 * 256),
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
