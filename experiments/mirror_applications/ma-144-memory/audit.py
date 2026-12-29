"""Post-hoc private row budget sweep on additional seeds."""

from memory import *

rows = []
for seed in range(144101, 144106):
    g = np.random.default_rng(seed)
    k = g.normal(size=(4, 128, 64)).astype("<f4")
    changed = np.zeros((4, 128), bool)
    for d in range(1, 4):
        k[d] = k[0][:, g.permutation(64)] * g.choice([-1, 1], 64)
        changed[d, g.permutation(128)[:32]] = True
        k[d, changed[d]] = g.normal(size=(32, 64))
    ids = np.tile(np.arange(128), 4)
    q = k[:, ids] + g.normal(0, 1.5, (4, 512, 64)).astype("f")
    base = load(export("mirror", k, g))[1]
    order = np.argsort(((align(k, *base[1:]) - base[0]) ** 2).sum(-1)[1:], axis=1)[
        :, ::-1
    ]
    for budget in [0, 8, 16, 24, 28, 31, 32, 40]:
        ix = order[:, :budget].astype("u1")
        a = base + [ix, k[np.arange(1, 4)[:, None], ix]]
        b = json.dumps(
            ["hybrid", 128, 64, [(v.dtype.str, v.shape) for v in a]]
        ).encode().ljust(128) + b"".join(v.tobytes() for v in a)
        correct = retrieve(*load(b), q) == ids
        rows.append(
            dict(
                seed=seed,
                budget=budget,
                model=len(b),
                overall=correct.mean(),
                changed=correct[changed[:, ids]].mean(),
            )
        )
with open("AUDIT.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for n in sorted(set(r["budget"] for r in rows)):
    print(
        n,
        np.mean(
            [
                [r["model"], r["overall"], r["changed"]]
                for r in rows
                if r["budget"] == n
            ],
            axis=0,
        ),
    )
