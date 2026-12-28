"""Post hoc sparse residual sweep. Preserve the frozen selection and gate."""

import focus as f
import numpy as np

fit = f.fit
x, c = f.load(True)


def variant(m, a):
    if m != "view":
        return fit(m, a)
    r = fit("radial", a)[0]
    d = a - r[:, f.bins]
    ids = np.argsort(abs(d), axis=1)[:, -count:]
    if random:
        rng = np.random.default_rng(34)
        ids = np.stack([rng.choice(a.shape[1], count, replace=False) for _ in a])
    ids = ids.astype("<u2")
    return [r, ids, np.take_along_axis(d, ids, axis=1)]


f.fit = variant
print("points,random,bytes,l2,psnr")
for count, random in [
    (8, False),
    (32, False),
    (64, True),
    (64, False),
    (128, False),
    (256, False),
]:
    rows = [
        next(r for r in f.run(s, x, c) if r["method"] == "view")
        for s in [113401, 113402, 113403]
    ]
    print(
        count,
        random,
        rows[0]["bytes"],
        rows[0]["l2"],
        np.mean([r["psnr"] for r in rows]),
        sep=",",
    )
