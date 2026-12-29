import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64


def export(m, p, t):
    cond = np.broadcast_to(np.eye(16, dtype="<f4")[t].mean(0), (64, 16, 16))
    j = p[:, :, None] * cond
    shift = np.array([np.bincount((t[1].astype(int) - t[0]) % 16).argmax()], dtype="u1")
    a = dict(
        ar=[p, cond],
        mtp=[p, j.sum(1)],
        ptp=[p, np.tile(t, (64, 1, 1))],
        two=[p, t],
        one=[p, t[0]],
        mirror=[p, t[0], shift],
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


def law(m, a):
    p = a[0]
    b = a[1]
    if m == "ar":
        c = b
    elif m == "mtp":
        c = b[:, None, :]
    elif m == "ptp":
        c = np.eye(16)[b].mean(1)
    elif m == "one":
        c = np.eye(16)[b]
    else:
        table = b if m == "two" else np.stack([b, (b + a[2]) % 16])
        c = np.eye(16)[table].mean(0)
    return p[:, :, None] * c


def draw(m, a, g):
    def sample(p):
        s = p.cumsum(1, dtype=float)
        return (s < g.random((len(p), 1)) * s[:, -1:]).sum(1)

    y = sample(a[0][ctx])
    b = a[1]
    if m == "ar":
        z = sample(b[ctx, y])
    elif m == "mtp":
        z = sample(b[ctx])
    elif m == "one":
        z = b[y]
    else:
        branch = g.integers(2, size=len(y))
        if m == "two":
            z = b[branch, y]
        elif m == "ptp":
            z = b[ctx, branch, y]
        else:
            z = (b[y] + branch * a[2]) % 16
    return y, z


def run(seed, kind):
    g = np.random.default_rng(seed)
    p = softmax(g.normal(size=(64, 16)), 1).astype("<f4")
    first = g.permutation(x)
    second = (first + g.integers(1, 16)) % 16
    if kind == "private":
        second = g.permutation(x)
        while np.any(first == second):
            second = g.permutation(x)
    t = np.stack([first, second]).astype("u1")
    for m in ["ar", "mtp", "ptp", "one", "two", "mirror"]:
        b = export(m, p, t)
        args = load(b)
        j = law(*args).astype(float)
        j /= j.sum((1, 2), keepdims=True)
        good = j[:, x, t]
        nll = (
            -(p[:, None, :].astype(float) * np.log(good * (1 - 1e-8) + 1e-8 / 256))
            .sum(-1)
            .mean()
        )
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
            valid=good.sum((1, 2)).mean(),
            model=len(b),
            eval_s=wall,
            tokens_s=30 * 8192 / wall,
            comparisons_pair=dict(ar=32, mtp=32, two=16, one=16, mirror=16, ptp=16)[m],
            branch_draws_pair=int(m in ("ptp", "two", "mirror")),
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
