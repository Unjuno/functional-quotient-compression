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


def norm(x):
    z = x - x.mean(-1, keepdims=True)
    return z / np.sqrt((z * z).mean(-1, keepdims=True) + 1e-5)


def neighbor(x, m):
    return np.roll(x, 2, -1) if m == "wrong" else swap(x)


def forward(x, m, ids, p):
    z = norm(x)
    if m == "dense":
        return z @ p[0][:, :16] + p[0][:, 16:]
    c = p[0] if len(p) == 1 else p[0] @ p[1]
    y = z * (1 + c[:, None, :16]) + c[:, None, 16:32]
    if c.shape[1] == 48:
        y += neighbor(z, m) * c[:, None, 32:]
    return y


def fit(m, x, y):
    z = norm(x)

    def solve(a, b):
        return np.linalg.lstsq(a, b, rcond=None)[0]

    if m == "dense":
        return [
            np.stack(
                [solve(np.c_[a, np.ones(len(a))], b) for a, b in zip(z, y)]
            ).astype("f")
        ]
    feats = [z, np.ones_like(z)]
    if m not in ("affine", "low"):
        feats.append(neighbor(z, m))
    design = np.stack(feats, -1).transpose(0, 2, 1, 3)
    c = (
        np.stack(
            [
                [solve(a, b) for a, b in zip(row, target.T)]
                for row, target in zip(design, y - z)
            ]
        )
        .transpose(0, 2, 1)
        .reshape(32, -1)
    )
    if m in ("affine", "pair"):
        return [c]
    u, s, v = np.linalg.svd(c, full_matrices=False)
    return [u[:, :4] * s[:4], v[:4]]


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def rand(*s):
        return rng.standard_normal(s).astype("f")

    c = rand(32, 4) @ rand(4, 48) * 0.125 + 0.01 * rand(32, 48)
    other = rand(32, 48) * 0.25
    if kind == "stress":
        c = other

    def sample(n):
        x = rand(32, n, 16)
        return x, forward(x, "pair", [], [c])

    train = sample(128)
    x, y = sample(512)
    for m in ["affine", "low", "pair", "wrong", "dense", "mirror"]:
        start = time.perf_counter()
        p = fit(m, *train)
        elapsed = time.perf_counter() - start
        b = pack(m, [], p)
        state = load(b)
        np.testing.assert_allclose(forward(x, *state), forward(x, m, [], p), atol=1e-5)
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
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=elapsed,
            eval_s=statistics.median(times[8:]),
            tokens=16384,
            mults_per_token=256
            if m == "dense"
            else 16
            if m in ("affine", "low")
            else 32,
            assembly_mac=32 * 4 * p[-1].shape[1] if len(p) == 2 else 0,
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
