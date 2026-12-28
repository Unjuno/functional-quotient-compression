import sys, json, hashlib, time, csv
from pathlib import Path
import torch as t
import numpy as np
from sklearn.datasets import load_digits

sys.path.insert(0, "../ma-756-control/source")
from control import conditions, init, pack, restore

t.set_num_threads(1)
MODES = "gains linear cart plain state bank mirror".split()


def new(m):
    if m in ("gains", "bank"):
        return init(m)
    a, b, c = init("mirror")
    if m == "cart":
        return [a, b, c.repeat(4, 1, 1)]
    return [a, b, c] if m == "state" else [a, b, c, t.zeros_like(c)]


def predict(m, w, p, x, c, i, s):
    a, b, d, e = w
    h = x @ a + b
    if m == "base":
        return h.relu() @ d + e
    l, r, *g = p
    z = c @ l
    if m == "gains":
        z = z * g[0][:, None]
    elif m == "linear":
        z = z * (g[0] + s * g[1])[:, None].repeat(1, 1, 2)
    elif m != "bank":
        v = g[0][i] if m == "cart" else g[0] if m == "state" else g[0] + s * g[1]
        theta = v[:, None] * (1 if m == "plain" else h[None, :, :4])
        u, v = z.chunk(2, -1)
        z = t.cat(
            [u * theta.cos() - v * theta.sin(), v * theta.cos() + u * theta.sin()], 2
        )
    return (h + z @ r).relu() @ d + e


def train(seed, x, w=None, m="base"):
    t.manual_seed(seed)
    if m == "base":
        w = [t.randn(64, 64) * 0.1, t.zeros(64), t.randn(64, 64) * 0.1, t.zeros(64)]
    p = [] if m == "base" else new(m)
    opt = t.optim.Adam([a.requires_grad_() for a in (p or w)], lr=0.005)
    t.manual_seed(seed + 123)
    for j in range(400):
        i = j % 4
        s = 0.2 * (i + 1)
        y = x[t.randint(len(x), (64,))]
        z = predict(m, w, p, y + s * t.randn_like(y), conditions(y), i, s)
        if m != "base":
            z = z[t.arange(4) != i]
        opt.zero_grad()
        (z - y).square().mean().backward()
        opt.step()
    return [v.detach() for v in (p or w)]


def main(stage):
    dev = stage == "development"
    rows = []
    x = t.tensor(load_digits().data, dtype=t.float32) / 16
    y = x[1200:1400] if dev else x[1400:]
    c = conditions(y)
    for seed in [757] if dev else [75701, 75702, 75703]:
        start = time.perf_counter()
        w = train(seed, x[:1200])
        base_s = time.perf_counter() - start
        t.manual_seed(seed + 42)
        eps = t.randn(4, *y.shape)
        for m in MODES:
            start = time.perf_counter()
            p = train(seed + 1, x[:1200], w, m)
            adapt = time.perf_counter() - start
            b = pack(m, w, p)
            args = restore(b)
            for shift in (0, 0.1):
                for i in range(4):
                    s = 0.2 * (i + 1) + shift
                    q = y + s * eps[i]
                    z = predict(*args, q, c, i, s)
                    t.testing.assert_close(
                        z, predict(m, w, p, q, c, i, s), atol=0, rtol=0
                    )
                    start = time.perf_counter()
                    for _ in range(10):
                        predict(*args, q, c, i, s)
                    us = (time.perf_counter() - start) * 1e6 / (10 * len(y) * 4)
                    err = (z - y).square().mean((1, 2))
                    moment = (
                        (z[i].mean(0) - y.mean(0)) ** 2 + (z[i].std(0) - y.std(0)) ** 2
                    ).mean()
                    rows.append(
                        dict(
                            seed=seed,
                            mode=m,
                            shift=shift,
                            held=i,
                            bytes=len(b),
                            steps=800,
                            train=1200,
                            test=len(y),
                            mac_four=24576,
                            base_s=base_s,
                            fit_s=adapt,
                            us=us,
                            mse=float(err[i]),
                            seen=float(err[t.arange(4) != i].mean()),
                            condition=float(
                                (conditions(z[i])[i] - c[i]).square().mean()
                            ),
                            moment=float(moment),
                            sha256=hashlib.sha256(b).hexdigest(),
                        )
                    )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in MODES:
        print(
            m,
            *[
                np.mean(
                    [
                        [
                            r[k]
                            for k in (
                                "bytes",
                                "us",
                                "mse",
                                "seen",
                                "condition",
                                "moment",
                            )
                        ]
                        for r in rows
                        if r["mode"] == m and r["shift"] == s
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for s in [0, 0.1]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
