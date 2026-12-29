import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64

idx = np.arange(64)[:, None]


def export(m, p, w):
    cond = w[:, (x[None, :] - x[:, None]) % 16]
    shift = w.argmax(1).astype("u1")
    base = w[idx, (x + shift[:, None]) % 16].mean(0)
    a = dict(
        ar=[p, cond],
        ptp=[p, w],
        explicit=[p, w, w],
        mtp=[p, w, (p[:, :, None] * cond).sum(1)],
        pooled=[p, w, w.mean(0)],
        mirror=[p, w, base, shift],
    )[m]
    return json.dumps([m, 64, 16, [(v.dtype.str, v.shape) for v in a]]).encode().ljust(
        128
    ) + b"".join(v.tobytes() for v in a)


def load(b):
    m, h, v, meta = json.loads(b[:128])
    assert (h, v) == (64, 16)
    a = []
    i = 128
    for typ, s in meta:
        z = np.frombuffer(b, typ, np.prod(s), i).reshape(s)
        a.append(z)
        i += z.nbytes
    assert i == len(b)
    return m, a


def norm(p):
    p = p.astype(float)
    return p / p.sum(-1, keepdims=True)


def proposal(m, a):
    if m == "mirror":
        return norm(a[2][(x - a[3][:, None]) % 16])
    return norm(np.broadcast_to(a[2], (64, 16)))


def sample(p, g):
    s = p.cumsum(1)
    return (s <= g.random((len(p), 1)) * s[:, -1:]).sum(1)


def draw(m, a, g):
    y = sample(norm(a[0])[ctx], g)
    if m == "ar":
        return y, sample(norm(a[1])[ctx, y], g), None
    p = norm(a[1])[ctx]
    if m == "ptp":
        return y, (y + sample(p, g)) % 16, None
    q = proposal(m, a)[ctx]
    if m == "mtp":
        q = np.take_along_axis(q, (x + y[:, None]) % 16, 1)
    d = sample(q, g)
    i = np.arange(len(y))
    accept = g.random(len(y)) * q[i, d] < p[i, d]
    reject = ~accept
    if reject.any():
        d[reject] = sample(np.maximum(p[reject] - q[reject], 0), g)
    return y, (y + d) % 16, accept.mean()


def score(m, a, p, w):
    target = norm(w)[:, None, :]
    mass = norm(p)
    if m == "ar":
        out = norm(a[1])[:, x[:, None], (x[:, None] + x) % 16]
        rate = None
    elif m == "ptp":
        out = norm(a[1])[:, None, :]
        rate = None
    else:
        q = proposal(m, a)
        q = q[:, (x[:, None] + x) % 16] if m == "mtp" else q[:, None, :]
        keep = np.minimum(norm(a[1])[:, None, :], q)
        rate = (mass * keep.sum(-1)).sum(1).mean()
        residual = np.maximum(norm(a[1])[:, None, :] - q, 0)
        out = keep + residual
    np.testing.assert_allclose(out, np.broadcast_to(target, out.shape), atol=1e-12)
    return rate, -(mass[:, :, None] * target * np.log(mass[:, :, None] * out)).sum(
        (1, 2)
    ).mean()


def run(seed, kind):
    g = np.random.default_rng(seed)
    p = softmax(g.normal(size=(64, 16)), 1).astype("<f4")
    w = softmax(g.normal(size=(64, 16)) * 1.5, 1).astype("<f4")
    if kind == "aligned":
        w = w[0, (x - g.integers(16, size=(64, 1))) % 16]
    for m in ["ar", "ptp", "explicit", "mtp", "pooled", "mirror"]:
        b = export(m, p, w)
        args = load(b)
        rate, nll = score(*args, p, w)
        np.testing.assert_equal(
            draw(*args, np.random.default_rng(seed)),
            draw(*load(bytes(bytearray(b))), np.random.default_rng(seed)),
        )
        start = time.perf_counter()
        rates = [draw(*args, g)[2] for _ in range(30)]
        wall = time.perf_counter() - start
        observed = np.mean(rates) if rate is not None else None
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=nll,
            valid=1,
            acceptance=rate,
            observed=observed,
            model=len(b),
            eval_s=wall,
            tokens_s=30 * 8192 / wall,
            cdf_comparisons_pair=32 if rate is None else 32 + 16 * (1 - observed),
            updates=0,
            sha=hashlib.sha256(b).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for s in json.load(open("PROTOCOL.json"))[stage]["worlds_or_seeds"]
        for k in ["aligned", "private"]
        for r in run(s, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r["mode"], r["acceptance"], r["model"])
