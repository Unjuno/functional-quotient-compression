import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64


def export(m, w, t):
    marg = np.einsum("ck,kpv->cpv", w, np.eye(16, dtype="<f4")[t])
    suffix = np.zeros((16, 3), dtype="u1")
    suffix[t[:, 0]] = t[:, 1:]
    factors = np.stack([w[:, 2:].sum(1), w[:, 1::2].sum(1)], 1)
    a = dict(
        ar=[marg[:, 0], suffix],
        mtp=[marg],
        ptp=[w, t],
        branch=[factors, t],
        packet=[w, t[:, 0], (t[0, 1:] - t[0, 0]) % 16],
        mirror=[factors, t[:, 0], (t[0, 1:] - t[0, 0]) % 16],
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


def patterns(m, a):
    if m in ("ptp", "branch"):
        return a[1]
    return (a[1][:, None] + np.r_[np.uint8(0), a[2]]) % 16


def norm(p):
    p = p.astype(float)
    return p / p.sum(-1, keepdims=True)


def weights(m, a):
    if m not in ("branch", "mirror"):
        return a[0]
    b = a[0].astype(float)
    f = np.stack([1 - b, b], -1)
    return (f[:, 0, :, None] * f[:, 1, None, :]).reshape(64, 4)


def mass(m, a, t):
    p = norm(weights(m, a))
    if m == "mtp":
        return p[:, np.arange(4), t].prod(-1)
    if m == "ar":
        return p[:, t[:, 0]] * (a[1][t[:, 0]] == t[:, 1:]).all(1)
    return p @ (patterns(m, a)[:, None, :] == t).all(-1)


def draw(m, a, g):
    s = weights(m, a)[ctx].cumsum(-1, dtype=float)
    y = (s <= g.random(s.shape[:-1] + (1,)) * s[..., -1:]).sum(-1)
    if m == "mtp":
        return y
    if m == "ar":
        return np.column_stack([y, a[1][y]])
    return patterns(m, a)[y]


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = softmax(g.normal(size=(64, 4)), 1).astype("<f4")
    if kind == "aligned":
        f = softmax(g.normal(size=(64, 2, 2)), 2)
        w = (f[:, 0, :, None] * f[:, 1, None, :]).reshape(64, 4).astype("<f4")
    t = (
        (g.permutation(x)[:4, None] + np.r_[0, g.permutation(x[1:])[:3]]) % 16
        if kind == "aligned"
        else np.stack([g.permutation(x)[:4] for _ in range(4)], 1)
    ).astype("u1")
    target = norm(w)
    for m in ["ar", "mtp", "ptp", "branch", "packet", "mirror"]:
        b = export(m, w, t)
        args = load(b)
        j = mass(*args, t)
        nll = -(target * np.log(j * (1 - 1e-8) + 1e-8 / 16**4)).sum(1).mean()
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
            valid=j.sum(1).mean(),
            tv=1 - np.minimum(j, target).sum(1).mean(),
            model=len(b),
            eval_s=wall,
            tokens_s=30 * 16384 / wall,
            comparisons_packet=dict(ar=16, mtp=64).get(m, 4),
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
