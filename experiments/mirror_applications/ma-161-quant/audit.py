"""Additional seeds, nested perturbations of the shared high bits."""

from quant import *

rows = []
for seed in range(161101, 161106):
    g = np.random.default_rng(seed)
    c = g.integers(16, size=(4, 64, 64))
    base = c % 4 + 4 * (c[0] // 4)
    delta = g.integers(1, 4, c.shape)
    order = g.permutation(3 * 4096) + 4096
    jitter = g.uniform(-0.4, 0.4, c.shape)
    x = g.normal(size=(512, 64)).astype("f")
    for frac in (0, 0.001, 0.0025, 0.005, 0.01, 0.05, 0.1):
        codes = base.copy()
        ix = order[: round(frac * len(order))]
        codes.flat[ix] = (codes.flat[ix] + 4 * delta.flat[ix]) % 16
        w = (codes - 7.5 + jitter).astype("f")
        y = x @ w
        for m in ("full", "low", "mirror"):
            z = x @ decode(*load(export(m, w)))
            error = ((z - y) ** 2).sum((1, 2)) / (y * y).sum((1, 2))
            rows.append(
                dict(seed=seed, frac=frac, count=len(ix), mode=m, nmse=error.mean())
            )
with open("AUDIT.csv", "w") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
for f in sorted(set(r["frac"] for r in rows)):
    print(
        f,
        [
            float(
                np.mean([r["nmse"] for r in rows if r["mode"] == m and r["frac"] == f])
            )
            for m in ("full", "low", "mirror")
        ],
    )
