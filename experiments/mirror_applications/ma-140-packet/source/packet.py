import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64


def export(m, w, t):
    marg = np.einsum("ck,kpv->cpv", w, np.eye(16, dtype="<f4")[t])
    suffix = np.zeros((16, 3), dtype="u1")
    suffix[t[:, 0]] = t[:, 1:]
    ids = np.argsort(-w, axis=1)[:, :4].astype("u1")
    anchor = ids[:, :1]
    delta = (ids[0, 1:] - ids[0, 0]) % 16
    shared = np.argsort(-w.mean(0))[:4].astype("u1")
    choose = lambda ix: w[np.arange(64)[:, None], ix]
    a = dict(
        ar=[marg[:, 0], suffix],
        mtp=[marg],
        ptp=[w, t],
        packed=[choose(ids), t, ids[:, ::2] + 16 * ids[:, 1::2]],
        common=[choose(shared), t, shared],
        mirror=[choose((anchor + np.r_[np.uint8(0), delta]) % 16), t, anchor, delta],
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


def indices(m, a):
    if m == "packed":
        return np.stack([a[2] % 16, a[2] // 16], -1).reshape(64, 4)
    if m == "common":
        return np.broadcast_to(a[2], (64, 4))
    return (a[2] + np.r_[np.uint8(0), a[3]]) % 16


def norm(p):
    p = p.astype(float)
    return p / p.sum(-1, keepdims=True)


def mass(m, a, t):
    p = norm(a[0])
    if m == "mtp":
        return p[:, np.arange(4), t].prod(-1)
    if m == "ar":
        return p[:, t[:, 0]] * (a[1][t[:, 0]] == t[:, 1:]).all(1)
    if m == "ptp":
        return p
    j = np.zeros((64, 16))
    j[np.arange(64)[:, None], indices(m, a)] = p
    return j


def draw(m, a, g):
    s = a[0][ctx].cumsum(-1, dtype=float)
    y = (s <= g.random(s.shape[:-1] + (1,)) * s[..., -1:]).sum(-1)
    if m == "mtp":
        return y
    if m == "ar":
        return np.column_stack([y, a[1][y]])
    return a[1][y if m == "ptp" else indices(m, a)[ctx, y]]


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = np.sort(softmax(g.normal(size=(64, 16)), 1), axis=1)[:, ::-1].astype("<f4")
    shifts = g.permutation(x[1:])[:3]
    for row in w:
        order = g.permutation(x)
        if kind == "aligned":
            for i, d in enumerate(shifts, 1):
                k = np.where(order == (order[0] + d) % 16)[0][0]
                order[i], order[k] = order[k], order[i]
        row[order] = row.copy()
    t = np.stack([g.permutation(x) for _ in range(4)], 1).astype("u1")
    target = norm(w)
    for m in ["ar", "mtp", "ptp", "packed", "common", "mirror"]:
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
            retained=(target * (j > 0)).sum(1).mean(),
            valid=j.sum(1).mean(),
            tv=1 - np.minimum(j, target).sum(1).mean(),
            model=len(b),
            eval_s=wall,
            tokens_s=30 * 16384 / wall,
            comparisons_packet=dict(ar=16, mtp=64, ptp=16).get(m, 4),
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
