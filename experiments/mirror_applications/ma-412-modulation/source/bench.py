import numpy as np, json, statistics, hashlib, time, sys, csv
from pathlib import Path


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


def signs(seed):
    return (
        2 * np.random.default_rng(seed).integers(2, size=(16, 1, 32), dtype=np.int8) - 1
    ).astype("f")


def forward(x, meta, p):
    m, seed = meta
    z = (x @ p[0]) * signs(seed)
    if m == "bare":
        return z
    if m == "diag":
        return z * (1 + p[1])
    if m == "dense":
        return z + z @ p[1]
    if m == "rank":
        return z + (z @ p[1]) @ p[2]
    i, j = p[1].transpose(2, 0, 1)
    a = np.arange(16)[:, None]
    z[a, :, j] += z[a, :, i] * p[2][:, :, None]
    return z


def compact(d):
    idx = []
    for mat in d:
        used = set()
        pairs = []
        for k in np.argsort(-abs(mat).flatten()):
            i, j = divmod(int(k), 32)
            if i == j or i in used or j in used:
                continue
            used.update([i, j])
            pairs.append([i, j])
            if len(pairs) == 4:
                break
        idx.append(pairs)
    idx = np.array(idx, dtype="u1")
    i, j = idx.transpose(2, 0, 1)
    return [idx, d[np.arange(16)[:, None], i, j].clip(-1, 1)]


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def rand(*shape):
        return rng.standard_normal(shape).astype("f")

    w = rand(32, 32) / 32**0.5
    d = np.zeros((16, 32, 32), "f")
    for a in d:
        i, j = rng.permutation(32)[:8].reshape(2, 4)
        a[i, j] = rng.uniform(0.4, 0.9, 4) * rng.choice([-1, 1], 4)
    stress = rand(16, 32, 32) * 0.05
    if kind == "stress":
        d = stress
    train = rand(16, 256, 32)
    test = rand(16, 512, 32)
    z = forward(train, ["bare", 412], [w])
    y = forward(test, ["dense", 412], [w, d])
    start = time.perf_counter()
    fit = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(z, z @ d)])
    u, s, v = np.linalg.svd(fit, full_matrices=False)
    diag = (z * (z @ d)).sum(1, keepdims=True) / (z * z).sum(1, keepdims=True)
    modes = dict(
        bare=[],
        diag=[diag],
        rank=[u[:, :, :1] * s[:, None, :1], v[:, :1]],
        dense=[fit],
        mirror=compact(fit),
    )
    elapsed = time.perf_counter() - start
    for m, extra in modes.items():
        b = pack([m, 412], [w, *extra])
        state = load(b)
        np.testing.assert_allclose(
            forward(test, *state), forward(test, [m, 412], [w, *extra]), atol=1e-5
        )
        times = []
        for _ in range(39):
            start = time.perf_counter()
            out = forward(test, *state)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(((out - y) ** 2).sum() / (y * y).sum()),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            fit_all_s=elapsed,
            eval_s=statistics.median(times[8:]),
            examples=8192,
            mults_per_example=1056
            + dict(bare=0, diag=32, rank=64, dense=1024, mirror=4)[m],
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
