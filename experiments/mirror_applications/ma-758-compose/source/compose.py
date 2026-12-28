import sys, time, json, csv, hashlib, itertools
from pathlib import Path
import numpy as np
import torch as t
from sklearn.datasets import load_digits

sys.path.insert(0, "../ma-756-control/source")
from control import train, init, pack, restore, conditions

MODES = "bank gains fused mean native concat mirror".split()
PAIRS = list(itertools.combinations(range(4), 2))
SETS = [(i,) for i in range(4)] + PAIRS


def new(m):
    if m in ("bank", "gains"):
        return init(m)
    a, b, _ = init("gains")
    if m == "concat":
        return [t.randn(256, 8) * 0.1, b]
    return [a, b] + ([t.ones(4, 64)] if m in ("native", "mirror") else [])


def inject(m, p, c, j):
    a, b, *rest = p
    k = len(j)
    v = c[list(j)]
    if m == "bank":
        return ((v @ a[list(j)]) @ b[list(j)]).mean(0)
    if m == "concat":
        z = t.zeros_like(c)
        z[list(j)] = v
        return z.transpose(0, 1).flatten(1) @ a @ b / k
    if m in ("gains", "fused"):
        z = (v @ a) * rest[0][list(j), None]
        return z.mean(0) @ b if m == "fused" else (z @ b).mean(0)
    if m == "mean":
        u = v.mean(0)
    else:
        g = rest[0][list(j)]
        if m == "mirror":
            g = g / g.abs().sum(0).clamp_min(1e-6)
        else:
            g = g / k
        u = (v * g[:, None]).sum(0)
    return u @ a @ b


def predict(m, w, p, x, c, j):
    a, b, d, e = w
    return (x @ a + b + inject(m, p, c, j)).relu() @ d + e


def fit(m, w, x, seed):
    t.manual_seed(seed)
    p = new(m)
    opt = t.optim.Adam([a.requires_grad_() for a in p], lr=0.005)
    t.manual_seed(seed + 123)
    for i in range(400):
        y = x[t.randint(len(x), (64,))]
        z = predict(m, w, p, y + 0.6 * t.randn_like(y), conditions(y), SETS[i % 10])
        opt.zero_grad()
        (z - y).square().mean().backward()
        opt.step()
    return [a.detach() for a in p]


def main(stage):
    dev = stage == "development"
    rows = []
    x = t.tensor(load_digits().data, dtype=t.float32) / 16
    y = x[1200:1400] if dev else x[1400:]
    c = conditions(y)
    for seed in [758] if dev else [75801, 75802, 75803]:
        start = time.perf_counter()
        w = train(seed, x[:1200])
        base_s = time.perf_counter() - start
        t.manual_seed(seed + 42)
        q = y + 0.6 * t.randn_like(y)
        for m in MODES:
            if m != "fused":
                start = time.perf_counter()
                p = fit(m, w, x[:1200], seed + 1)
                fit_s = time.perf_counter() - start
            b = pack(m, w, p)
            args = restore(b)
            for j in PAIRS + [(0, 1, 2, 3)]:
                z = predict(*args, q, c, j)
                t.testing.assert_close(z, predict(m, w, p, q, c, j), atol=0, rtol=0)
                if m == "fused":
                    t.testing.assert_close(
                        z, predict("gains", w, p, q, c, j), atol=1e-5, rtol=1e-5
                    )
                start = time.perf_counter()
                for _ in range(15):
                    predict(*args, q, c, j)
                us = (time.perf_counter() - start) * 1e6 / (15 * len(y))
                k = len(j)
                mac = dict(
                    bank=1024 * k, gains=1024 * k, fused=512 * (k + 1), concat=2560
                ).get(m, 1024)
                rows.append(
                    dict(
                        seed=seed,
                        mode=m,
                        controls=str(j),
                        count=k,
                        bytes=len(b),
                        train=1200,
                        test=len(y),
                        steps=800,
                        mac=8192 + mac,
                        adapter_mac=mac,
                        code_mul=dict(
                            mirror=64 * k, native=64 * k, gains=8 * k, fused=8 * k
                        ).get(m, 0),
                        base_s=base_s,
                        fit_s=fit_s,
                        us=us,
                        mse=float((z - y).square().mean()),
                        condition=float(
                            (conditions(z)[list(j)] - c[list(j)]).square().mean()
                        ),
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
                        [r[k] for k in ("bytes", "us", "mse", "condition")]
                        for r in rows
                        if r["mode"] == m and r["count"] == n
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for n in [2, 4]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
