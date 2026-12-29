"""Post-hoc denoising ablation using identical singleton angle estimates."""

from bench import *

for seed in range(293101, 293104):
    g = np.random.default_rng(seed)

    def rand(*shape):
        return g.normal(size=shape).astype("f")

    w = np.linalg.qr(rand(16, 16))[0]
    a = 0.45 * rand(6, 8)
    t = rot(w, a) + 0.02 * rand(6, 16, 16)
    b = dump("mirror", w, t)
    clean = rot(w, np.frombuffer(b, "<f4", offset=1152).reshape(6, 8))
    truth = rot(w, a[i] + sign[:, None] * a[j])
    print(
        seed,
        {
            m: float(
                ((load(dump(m, w, clean))() - truth) ** 2).sum() / (truth**2).sum()
            )
            for m in ["sum", "product", "mirror"]
        },
    )
