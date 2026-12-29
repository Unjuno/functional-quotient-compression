"""Additional latent sign-sharing sensitivity sweep."""

from memory import *

rows = []
for seed in range(152101, 152106):
    g = np.random.default_rng(seed)
    shared = g.normal(size=(128, 64)) * g.choice([-1, 1], (4, 1, 64))
    private = g.normal(size=shared.shape)
    ids = np.tile(np.arange(128), 4)
    noise = g.normal(0, 1.5, (4, 512, 64)).astype("f")
    for f in [0, 0.01, 0.025, 0.05, 0.1, 0.2]:
        k = (shared * (1 - f) ** 0.5 + private * f**0.5).astype("f")
        q = k[:, ids] + noise
        for m in ["full", "ind4", "int8", "mirror"]:
            b = export(m, k, g)
            correct = retrieve(*load(b), q) == ids
            rows.append(
                dict(
                    seed=seed,
                    private_variance=f,
                    mode=m,
                    model=len(b),
                    recall=correct.mean(),
                    other=correct[1:].mean(),
                )
            )
with open("AUDIT.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for f in sorted(set(r["private_variance"] for r in rows)):
    print(
        f,
        [
            float(
                round(
                    np.mean(
                        [
                            r["other"]
                            for r in rows
                            if r["private_variance"] == f and r["mode"] == m
                        ]
                    ),
                    4,
                )
            )
            for m in ["full", "ind4", "int8", "mirror"]
        ],
    )
