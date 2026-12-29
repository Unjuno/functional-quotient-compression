"""Post-hoc 4-bit dense centroids, no cyclic prior."""

from bench import np, json


def audit(seed):
    g = np.random.default_rng(seed)

    def rand(*s):
        return g.normal(size=s).astype("f")

    a = rand(4, 32)
    c = 0.08 * rand(16, 32) + np.stack(
        [np.roll(a[i // 4], 8 * (i % 4)) for i in range(16)]
    )
    t = c + rand(16, 128, 32).mean(1)
    x = (c[:, None] + rand(16, 256, 32)).reshape(-1, 32)
    s = abs(t).max(1, keepdims=True) / 7
    q = (np.rint(t / s) + 7).astype("u1")
    b = (
        json.dumps(["int4", 16, 32]).encode().ljust(128)
        + s.tobytes()
        + (q[:, ::2] + 16 * q[:, 1::2]).tobytes()
    )
    p = np.frombuffer(b, "u1", offset=192)
    r = (
        np.stack([p % 16, p // 16], 1).reshape(16, 32).astype("f") - 7
    ) * np.frombuffer(b, "<f4", offset=128, count=16)[:, None]
    assert np.array_equal(r, (q.astype("f") - 7) * s)
    print(
        seed,
        len(b),
        ((2 * x @ r.T - (r * r).sum(1)).argmax(1) == np.arange(len(x)) // 256).mean(),
    )


for seed in range(300011, 300014):
    audit(seed)
