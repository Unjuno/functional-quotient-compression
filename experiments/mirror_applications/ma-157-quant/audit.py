"""Exploratory departures from exact scaling."""

from quant import *

rows = []
for seed in range(157101, 157106):
    g = np.random.default_rng(seed)
    base = g.normal(size=(64, 64))
    private = g.normal(size=(4, 64, 64))
    private[0] = 0
    x = g.normal(size=(512, 64)).astype("f")
    for f in [0, 0.0025, 0.005, 0.01, 0.05, 0.1]:
        w = np.broadcast_to(base, (4, 64, 64)).copy()
        w[1:] *= (1 - f) ** 0.5
        w = ((w + private * f**0.5) * np.array([1, 0.5, 1.5, 2])[:, None, None]).astype(
            "f"
        )
        y = x @ w
        for m in ["full", "mirror"]:
            b = export(m, w)
            z = x @ decode(*load(b))
            err = ((z - y) ** 2).sum((1, 2)) / (y * y).sum((1, 2))
            rows.append(
                dict(
                    seed=seed, variance=f, mode=m, nmse=err.mean(), other=err[1:].mean()
                )
            )
with open("AUDIT.csv", "w") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
for f in sorted(set(r["variance"] for r in rows)):
    print(
        f,
        [
            float(
                np.mean(
                    [r["nmse"] for r in rows if r["mode"] == m and r["variance"] == f]
                )
            )
            for m in ["full", "mirror"]
        ],
    )
