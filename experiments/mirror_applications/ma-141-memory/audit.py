"""Post-hoc role-specific variation sweep on independent seeds."""

from memory import *

rows = []
for seed in range(141101, 141106):
    g = np.random.default_rng(seed)
    base = g.normal(size=(1, 128, 64)).astype("f")
    theta = g.uniform(-np.pi, np.pi, (4, 32)).astype("f")
    theta[0] = 0
    shared = rotate(base, theta)
    private = g.normal(size=shared.shape).astype("f")
    ids = np.tile(np.arange(128), 4)
    noise = g.normal(0, 1.5, (4, 512, 64)).astype("f")
    for f in [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1]:
        keys = (shared * (1 - f) ** 0.5 + private * f**0.5).astype("f")
        q = keys[:, ids] + noise
        for m in ["full", "mirror"]:
            result = retrieve(*load(export(m, keys, g)), q) == ids
            rows.append(
                dict(
                    seed=seed,
                    private_variance=f,
                    mode=m,
                    recall=result.mean(),
                    other_roles=result[1:].mean(),
                )
            )
with open("AUDIT.csv", "w") as out:
    w = csv.DictWriter(out, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for f in sorted(set(r["private_variance"] for r in rows)):
    print(
        f,
        [
            round(
                np.mean(
                    [
                        r["other_roles"]
                        for r in rows
                        if r["private_variance"] == f and r["mode"] == m
                    ]
                ),
                4,
            )
            for m in ["full", "mirror"]
        ],
    )
