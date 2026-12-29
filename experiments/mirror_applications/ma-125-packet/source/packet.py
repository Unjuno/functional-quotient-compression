import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64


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


idx = np.arange(64)[:, None]


def teacher(seed, kind):
    g = np.random.default_rng(seed)
    weights = np.sort(softmax(g.normal(size=(64, 16)), 1), 1)[:, ::-1].astype("<f4")

    def order():
        shift = g.integers(1, 16)
        rows = []
        for _ in range(64):
            a = g.permutation(x)
            if kind == "aligned":
                k = np.where(a == (a[0] + shift) % 16)[0][0]
                a[1], a[k] = a[k], a[1]
            rows.append(a)
        return np.array(rows)

    u, v = order(), order()
    p = np.empty_like(weights)
    p[idx, u] = weights
    t = np.empty_like(p, dtype="u1")
    t[idx, u] = v
    return p, t


def top(p, t):
    y = np.argsort(-p, axis=1)[:, :2]
    return np.stack([y, t[np.arange(len(t))[:, None], y]], -1).astype("u1")


def export(m, p, t):
    pairs = top(p, t)
    delta = (pairs[:, 1] - pairs[:, 0]) % 16
    values, counts = np.unique(delta, axis=0, return_counts=True)
    extras = dict(
        ar=[],
        online=[],
        single=[pairs[:, :1]],
        ptp=[pairs],
        mtp=[pairs.copy()],
        mirror=[pairs[:, :1], values[counts.argmax()]],
    )
    a = [p, t] + extras[m]
    return json.dumps([m, 64, 16, [(v.dtype.str, v.shape) for v in a]]).encode().ljust(
        128
    ) + b"".join(v.tobytes() for v in a)


def propose(m, a, c):
    if m == "online":
        return top(a[0], a[1])[c]
    if m == "ar":
        return np.empty((len(c), 0, 2), dtype="u1")
    first = a[2][c]
    if m == "mirror":
        return np.concatenate([first, (first + a[3]) % 16], 1)
    return first


def draw(m, a, g):
    p, t = a[:2]
    d = propose(m, a, ctx)
    s = p[ctx].cumsum(1, dtype=float)
    y = (s <= g.random((len(ctx), 1)) * s[:, -1:]).sum(1)
    if m == "ar":
        return y, t[ctx, y]
    u, v = d.transpose(2, 0, 1)
    ok = (u == y[:, None]) & (v == t[ctx[:, None], u])
    hit = ok.any(1)
    z = v[np.arange(len(y)), ok.argmax(1)]
    z[~hit] = t[ctx[~hit], y[~hit]]
    return y, z


def run(seed, kind):
    p, t = teacher(seed, kind)
    for m in ["ar", "mtp", "ptp", "online", "single", "mirror"]:
        b = export(m, p, t)
        args = load(b)
        d = propose(*args, idx[:, 0])
        u, v = d.transpose(2, 0, 1)
        valid = v == t[idx, u]
        prob = p.astype(float)
        prob /= prob.sum(1, keepdims=True)
        hit = (prob[idx, u] * valid).sum(1).mean()
        ref = draw("ar", [p, t], np.random.default_rng(seed))
        np.testing.assert_equal(ref, draw(*args, np.random.default_rng(seed)))
        g = np.random.default_rng(seed + 100)
        start = time.perf_counter()
        for _ in range(50):
            draw(*args, g)
        wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=-(prob * np.log(prob)).sum(1).mean(),
            hit=hit,
            valid=valid.mean() if valid.size else None,
            model=len(b),
            eval_s=wall,
            tokens_s=50 * 8192 / wall,
            cdf_comparisons=16,
            verified_pairs=d.shape[1],
            sort_width=16 if m == "online" else 0,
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
        print(r["mode"], r["valid"], r["model"])
