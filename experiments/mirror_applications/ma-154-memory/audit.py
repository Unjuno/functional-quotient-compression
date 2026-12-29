"""Secondary paired noise placement diagnostic on new seeds."""

from memory import *

rows = []
for seed in range(154101, 154111):
    g = np.random.default_rng(seed)
    k = g.normal(size=(128, 64)).astype("<f4")
    w = np.linalg.qr(g.normal(size=(4, 64, 64)))[0]
    w[1:] = w[0] * g.choice([-1, 1], (3, 1, 64)) * g.uniform(0.25, 1.75, (3, 1, 64))
    w = w.astype("f")
    ids = np.tile(np.arange(128), 4)
    e = g.normal(0, 1.5, (4, 512, 64)).astype("f")
    inv = np.linalg.inv(w)
    for placement, q in [
        ("after", k[ids] @ inv + e),
        ("before", (k[ids] + e) @ inv),
        ("clean", k[ids] @ inv),
    ]:
        for m in ["full", "diag", "mirror"]:
            args = load(export(m, k, w, g))
            y = retrieve(*args, q)
            rows.append(
                dict(
                    seed=seed, placement=placement, mode=m, recall=(y[1:] == ids).mean()
                )
            )
with open("AUDIT.csv", "w") as f:
    out = csv.DictWriter(f, fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
for p in ["after", "before", "clean"]:
    print(
        p,
        [
            float(
                np.mean(
                    [
                        r["recall"]
                        for r in rows
                        if r["mode"] == m and r["placement"] == p
                    ]
                )
            )
            for m in ["full", "diag", "mirror"]
        ],
    )
