import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64


def conditional(w, o):
    return np.einsum("cb,ybz->cyz", w, np.eye(16, dtype="<f4")[(x[:, None] + o) % 16])


def export(m, p, w, o):
    c = conditional(w, o)
    i, j = np.unravel_index(np.argmax(((w[:, None] - w) ** 2).sum(-1)), (64, 64))
    e = w[[i, j]]
    d = e[1] - e[0]
    a = np.clip((w - e[0]) @ d / max(float(d @ d), 1e-20), 0, 1)[:, None]
    a = dict(
        ar=[p, c],
        mtp=[p, (p[:, :, None] * c).sum(1)],
        ptp=[p, o, w],
        pooled=[p, o, w.mean(0, keepdims=True)],
        hard=[p, o, e, (a[:, 0] > 0.5).astype("u1")],
        mirror=[p, o, e, a],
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


def weights(m, a):
    if m == "hard":
        return a[2][a[3]]
    if m == "mirror":
        return (1 - a[3]) * a[2][0] + a[3] * a[2][1]
    return np.broadcast_to(a[2], (64, 4))


def law(m, a):
    c = (
        a[1]
        if m == "ar"
        else a[1][:, None, :]
        if m == "mtp"
        else conditional(weights(m, a), a[1])
    )
    j = a[0][:, :, None].astype(float) * c
    return j / j.sum((1, 2), keepdims=True)


def draw(m, a, g):
    def sample(p):
        s = p.cumsum(1, dtype=float)
        return (s <= g.random((len(p), 1)) * s[:, -1:]).sum(1)

    y = sample(a[0][ctx])
    b = a[1]
    if m == "ar":
        z = sample(b[ctx, y])
    elif m == "mtp":
        z = sample(b[ctx])
    else:
        z = (y + b[sample(weights(m, a)[ctx])]) % 16
    return y, z


def run(seed, kind):
    g = np.random.default_rng(seed)
    p = softmax(g.normal(size=(64, 16)), 1).astype("<f4")
    o = g.permutation(x)[:4].astype("u1")
    e = g.dirichlet(np.ones(4), 2)
    a = g.random((64, 1))
    a[:2, 0] = [0, 1]
    w = (
        (1 - a) * e[0] + a * e[1] if kind == "aligned" else g.dirichlet(np.ones(4), 64)
    ).astype("<f4")
    target = law("ptp", [p, o, w])
    for m in ["ar", "mtp", "ptp", "pooled", "hard", "mirror"]:
        b = export(m, p, w, o)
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
            valid=(j * (target > 0)).sum() / 64,
            tv=abs(j - target).sum() / 128,
            model=len(b),
            eval_s=wall,
            tokens_s=30 * 8192 / wall,
            comparisons_pair=32 if m in ("ar", "mtp") else 20,
            branch_draws_pair=int(m not in ("ar", "mtp")),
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
