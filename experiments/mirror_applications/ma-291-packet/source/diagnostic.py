from bench import *

for seed in (291011, 291012, 291013):
    g = np.random.default_rng(seed)
    c = g.integers(16, size=(4096, 1))
    x = (c + np.rint(g.normal(size=(4096, 8))).astype(int)) % 16
    support = (c + [-1, 1]) % 16
    wrap = np.ptp(x, axis=1) > 8
    losses = {}
    for m in ["mean", "mirror"]:
        p, _ = decode(m, write(m, x), seed + 10000)
        losses[m] = -np.log(np.take_along_axis(p, support, 1)).mean(1)
    diff = losses["mean"] - losses["mirror"]
    print(seed, wrap.sum(), diff[wrap].mean(), diff[~wrap].mean())
