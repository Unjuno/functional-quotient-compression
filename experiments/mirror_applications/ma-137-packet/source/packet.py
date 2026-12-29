import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(1024) % 64


def mask(exit):
    return np.column_stack([np.zeros(64, bool), exit, exit])


def export(m, p):
    transitions = p[:, 1:, :][:, :, (x[None, :] - x[:, None]) % 16]
    marg = p.copy()
    for i in range(3):
        marg[:, i + 1] = np.einsum("ci,cij->cj", marg[:, i], transitions[:, i])
    if m == "ar":
        a = [p[:, 0], transitions]
    elif m == "mtp":
        a = [marg]
    elif m == "ptp":
        a = [p]
    else:
        exit = (
            (p[:, 2:].max(-1) > 0.99).all(1)
            if m == "mirror"
            else np.arange(64) < (32 if m == "static" else 64)
        )
        r = mask(exit)
        a = [p[:, 0], p[:, 1:].argmax(-1)[r].astype("u1"), p[:, 1:][~r]]
        if m == "mirror":
            a.append(np.packbits(exit))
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


def route(m, a):
    return mask(
        np.unpackbits(a[3]).astype(bool)
        if m == "mirror"
        else np.arange(64) < (32 if m == "static" else 64)
    )


def sample(p, g):
    s = p.cumsum(-1, dtype=float)
    return (s <= g.random(s.shape[:-1] + (1,)) * s[..., -1:]).sum(-1)


def draw(m, a, g):
    if m == "ar":
        out = [sample(a[0][ctx], g)]
        for i in range(3):
            out.append(sample(a[1][ctx, i, out[-1]], g))
        return np.stack(out, 1)
    if m == "mtp":
        return sample(a[0][ctx], g)
    if m == "ptp":
        d = sample(a[0][ctx], g)
    else:
        r = route(m, a)
        d = np.empty((16, 64, 4), int)
        d[:, :, 0] = sample(a[0][ctx], g).reshape(16, 64)
        d[:, :, 1:][:, r] = a[1]
        d[:, :, 1:][:, ~r] = sample(np.broadcast_to(a[2], (16, *a[2].shape)), g)
        d = d.reshape(-1, 4)
    return d.cumsum(1) % 16


paths = np.indices((16,) * 4).reshape(4, -1)
inc = np.diff(paths, axis=0, prepend=0) % 16


def joint(p, z):
    return np.prod(
        (p.astype(float) / p.sum(-1, dtype=float, keepdims=True))[
            np.arange(4)[:, None], z
        ],
        0,
    )


def score(m, a, p):
    if m not in ("ar", "mtp", "ptp"):
        r = route(m, a)
        q = np.empty_like(p)
        q[:, 0] = a[0]
        q[:, 1:][r] = np.eye(16)[a[1]]
        q[:, 1:][~r] = a[2]
    rows = []
    for i in range(64):
        t = joint(p[i], inc)
        if m == "ar":
            j = a[0][i, paths[0]].astype(float)
            for k in range(3):
                j *= a[1][i, k, paths[k], paths[k + 1]]
            j /= j.sum()
        elif m == "mtp":
            j = joint(a[0][i], paths)
        else:
            j = joint(a[0][i] if m == "ptp" else q[i], inc)
        rows.append(
            [
                -(t * np.log(j * (1 - 1e-8) + 1e-8 / 65536)).sum(),
                abs(t - j).sum() / 2,
                j[t > 0].sum(),
            ]
        )
    return np.mean(rows, 0)


def run(seed, kind):
    g = np.random.default_rng(seed)
    p = softmax(g.normal(size=(64, 4, 16)), -1).astype("<f4")
    if kind == "aligned":
        i = g.permutation(64)[:32]
        for k in (2, 3):
            j = p[i, k].argmax(1)
            p[i, k] *= (0.005 / (1 - p[i, k, j]))[:, None]
            p[i, k, j] = 0.995
    for m in ["ar", "mtp", "ptp", "static", "always", "mirror"]:
        b = export(m, p)
        args = load(b)
        nll, tv, valid = score(*args, p)
        np.testing.assert_equal(
            draw(*args, np.random.default_rng(seed)),
            draw(*load(bytes(bytearray(b))), np.random.default_rng(seed)),
        )
        start = time.perf_counter()
        for _ in range(20):
            draw(*args, g)
        wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=nll,
            tv=tv,
            valid=valid,
            model=len(b),
            eval_s=wall,
            tokens_s=20 * 4096 / wall,
            comparisons_packet=64
            if m in ("ar", "mtp", "ptp")
            else 16 * (1 + len(args[1][2]) / 64),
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
