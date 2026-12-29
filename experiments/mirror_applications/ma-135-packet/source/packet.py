import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64

idx = np.arange(64)[:, None]


def export(m, p, w):
    cond = w[:, (x[None, :] - x[:, None]) % 16]
    r = np.arange(64) < 32
    if m == "mirror":
        r = np.argsort(np.argsort(-w.max(1))) < 32
    mode = w.argmax(1).astype("u1")
    a = dict(
        ar=[p, cond],
        mtp=[p, (p[:, :, None] * cond).sum(1)],
        ptp=[p, w],
        modal=[p, mode],
        static=[p, mode[r], w[~r]],
        mirror=[p, mode[r], w[~r], np.packbits(r)],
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


def sample(p, g):
    s = p.cumsum(1)
    return (s <= g.random((len(p), 1)) * s[:, -1:]).sum(1)


def mask(m, a):
    return np.arange(64) < 32 if m == "static" else np.unpackbits(a[3]).astype(bool)


def law(m, a):
    if m == "ar":
        c = norm(a[1])
    elif m == "mtp":
        c = norm(a[1])[:, None, :]
    else:
        if m == "ptp":
            w = norm(a[1])
        elif m == "modal":
            w = np.eye(16)[a[1]]
        else:
            r = mask(m, a)
            w = np.empty((64, 16))
            w[r] = np.eye(16)[a[1]]
            w[~r] = norm(a[2])
        c = w[:, (x[None, :] - x[:, None]) % 16]
    return norm(a[0])[:, :, None] * c


def draw(m, a, g):
    y = sample(norm(a[0])[ctx], g)
    if m == "ar":
        return y, sample(norm(a[1])[ctx, y], g)
    if m == "mtp":
        return y, sample(norm(a[1])[ctx], g)
    if m == "ptp":
        d = sample(norm(a[1])[ctx], g)
    elif m == "modal":
        d = a[1][ctx]
    else:
        r = mask(m, a)
        rank = np.where(r, r.cumsum(), (~r).cumsum()) - 1
        fast = r[ctx]
        ix = rank[ctx]
        d = np.empty(len(y), dtype=int)
        d[fast] = a[1][ix[fast]]
        d[~fast] = sample(norm(a[2])[ix[~fast]], g)
    return y, (y + d) % 16


def run(seed, kind):
    g = np.random.default_rng(seed)
    p = softmax(g.normal(size=(64, 16)), 1).astype("<f4")
    w = softmax(g.normal(size=(64, 16)), 1).astype("<f4")
    if kind == "aligned":
        i = g.permutation(64)[:32]
        j = w[i].argmax(1)
        w[i] *= (0.005 / (1 - w[i, j]))[:, None]
        w[i, j] = 0.995
    target = law("ptp", [p, w])
    for m in ["ar", "mtp", "ptp", "modal", "static", "mirror"]:
        b = export(m, p, w)
        args = load(b)
        j = law(*args)
        nll = -(target * np.log(j * (1 - 1e-8) + 1e-8 / 256)).sum((1, 2)).mean()
        np.testing.assert_equal(
            draw(*args, np.random.default_rng(seed)),
            draw(*load(bytes(bytearray(b))), np.random.default_rng(seed)),
        )
        start = time.perf_counter()
        for _ in range(30):
            draw(*args, g)
        wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=nll,
            tv=abs(j - target).sum() / 128,
            valid=1,
            model=len(b),
            eval_s=wall,
            tokens_s=30 * 8192 / wall,
            comparisons_pair=dict(modal=16, mirror=24, static=24).get(m, 32),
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
        print(r["mode"], r["tv"], r["model"])
