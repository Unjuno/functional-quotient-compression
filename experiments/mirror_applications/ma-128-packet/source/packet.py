import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64


def export(m, p, t):
    cond = np.eye(2, dtype="<f4")[t]
    q = (p[:, :, None] * cond).sum(1)
    a = [p, cond if m == "ar" else q if m == "mtp" else t]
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


def draw(m, a, g, h):
    p, b = a
    u = g.random((len(ctx), 1))
    if m == "mirror":
        u = (u + np.arange(5)) / 5
    elif m == "repeat":
        u = np.broadcast_to(u, (len(ctx), 5))
    else:
        r = h.random((len(ctx), 5))
        r[:, 2] = u[:, 0]
        u = (r + np.arange(5)) / 5 if m == "strat" else r
    s = p[ctx].cumsum(1, dtype=float)
    y = (s[:, None, :] <= u[:, :, None] * s[:, None, -1:]).sum(-1)
    if m == "ar":
        z = b[ctx[:, None], y, 1]
    elif m == "mtp":
        z = h.random(y.shape) < b[ctx, 1, None]
    else:
        z = b[ctx[:, None], y]
    votes = z.sum(1)
    return votes >= 3, votes * (5 - votes) / 10


def teacher(seed, kind):
    g = np.random.default_rng(seed)
    truth = g.integers(2, size=64)
    correct = g.uniform(0.51, 0.9, 64)
    t = np.tile(x >= 8, (64, 1)).astype("u1")
    if kind == "private":
        t = g.permuted(t, axis=1)
    p = np.empty((64, 16), dtype="<f4")
    for ok in (True, False):
        p[(t == truth[:, None]) == ok] = (
            g.dirichlet(np.ones(8), 64) * (correct if ok else 1 - correct)[:, None]
        ).ravel()
    return p, t, truth


def run(seed, kind):
    p, t, truth = teacher(seed, kind)
    for m in ["ar", "mtp", "ptp", "repeat", "strat", "mirror"]:
        b = export(m, p, t)
        args = load(b)

        def rng():
            return np.random.default_rng(seed + 100), np.random.default_rng(seed + 200)

        np.testing.assert_equal(
            draw(*args, *rng()), draw(*load(bytes(bytearray(b))), *rng())
        )
        g, h = rng()
        start = time.perf_counter()
        results = [draw(*args, g, h) for _ in range(40)]
        wall = time.perf_counter() - start
        pred, dis = zip(*results)
        prob = p.astype(float)
        prob /= prob.sum(1, keepdims=True)
        good = prob
        if m == "mtp":
            q = args[1][1][:, 1, None]
            good = prob * np.where(t, q, 1 - q)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=-(prob * np.log(good)).sum(1).mean(),
            valid=good.sum(1).mean(),
            accuracy=np.mean(np.array(pred) == truth[ctx]),
            disagreement=float(np.mean(dis)),
            model=len(b),
            eval_s=wall,
            tokens_s=40 * 40960 / wall,
            votes_s=40 * 4096 / wall,
            comparisons_vote=80 + 5 * (m == "mtp"),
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
        print(r["mode"], r["accuracy"], r["model"])
