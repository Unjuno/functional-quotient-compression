"""Additional paired seeds, isolate row range inflation on unchanged entries."""

from quant import *

rows = []
for seed in range(165101, 165106):
    g = np.random.default_rng(seed)
    base = g.normal(size=(64, 64)).astype("f")
    ix = np.stack([g.permutation(4096)[:64] for _ in range(3)])
    z = g.normal(size=(3, 64))
    x = g.normal(size=(512, 64)).astype("f")
    changed = np.zeros((3, 4096), bool)
    np.put_along_axis(changed, ix, True, 1)
    for sd in [1, 2, 4]:
        w = np.tile(base, (4, 1, 1))
        np.put_along_axis(w[1:].reshape(3, -1), ix, sd * z, 1)
        y = x @ w
        for m in ["full", "mirror"]:
            args = load(export(m, w))
            v = decode(*args)
            rows.append(
                dict(
                    seed=seed,
                    sd=sd,
                    mode=m,
                    unchanged_mse=np.mean(((w - v)[1:].reshape(3, -1)[~changed]) ** 2),
                    nmse=np.mean(((x @ v - y) ** 2).sum((1, 2)) / (y * y).sum((1, 2))),
                )
            )
with open("AUDIT.csv", "w") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
for sd in [1, 2, 4]:
    for m in ["full", "mirror"]:
        print(
            sd,
            m,
            np.mean(
                [
                    [r["unchanged_mse"], r["nmse"]]
                    for r in rows
                    if r["sd"] == sd and r["mode"] == m
                ],
                0,
            ),
        )
