import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64


def bank(w):
    def dist(c):
        return ((w[:, None] - np.asarray(c)) ** 2).sum(-1)

    c = [w[0]]
    for _ in range(3):
        c.append(w[dist(c).min(1).argmax()])
    c = np.stack(c)
    for _ in range(20):
        ids = dist(c).argmin(1)
        for j in range(4):
            if np.any(ids == j):
                c[j] = w[ids == j].mean(0)
    return c, dist(c).argmin(1).astype("u1")


def export(m, w, t):
    marg = np.einsum("ck,kpv->cpv", w, np.eye(16, dtype="<f4")[t])
    suffix = np.zeros((16, 3), dtype="u1")
    suffix[t[:, 0]] = t[:, 1:]
    shift = w.argmax(1).astype("u1")
    aligned = w[np.arange(64)[:, None], (np.arange(4) + shift[:, None]) % 4]
    a = dict(
        ar=[marg[:, 0], suffix],
        mtp=[marg],
        ptp=[w, t],
        hard=[t, *bank(w)],
        single=[t, aligned.mean(0), shift],
        mirror=[t, *bank(aligned), shift],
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


def decode(m, a):
    if m in ("ar", "mtp", "ptp"):
        return a
    if m == "hard":
        return [a[1][a[2]], a[0]]
    w = a[1][a[2]] if m == "mirror" else np.broadcast_to(a[1], (64, 4))
    return [w[np.arange(64)[:, None], (np.arange(4) - a[-1][:, None]) % 4], a[0]]


def norm(p):
    p = p.astype(float)
    return p / p.sum(-1, keepdims=True)


def mass(m, a, t):
    a = decode(m, a)
    p = norm(a[0])
    if m == "mtp":
        return p[:, np.arange(4), t].prod(-1)
    if m == "ar":
        return p[:, t[:, 0]] * (a[1][t[:, 0]] == t[:, 1:]).all(1)
    return p @ (a[1][:, None, :] == t).all(-1)


def draw(m, a, g):
    a = decode(m, a)
    s = a[0][ctx].cumsum(-1, dtype=float)
    y = (s <= g.random(s.shape[:-1] + (1,)) * s[..., -1:]).sum(-1)
    if m == "mtp":
        return y
    if m == "ar":
        return np.column_stack([y, a[1][y]])
    return a[1][y]


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = softmax(g.normal(size=(64, 4)), 1).astype("<f4")
    if kind == "aligned":
        w = np.stack(
            [np.roll(row, j) for row in w[:4] for j in range(4) for _ in range(4)]
        )
        g.shuffle(w)
    t = np.stack([g.permutation(x)[:4] for _ in range(4)], 1).astype("u1")
    target = norm(w)
    for m in ["ar", "mtp", "ptp", "single", "hard", "mirror"]:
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
