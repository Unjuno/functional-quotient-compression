"""Post-hoc randomized order latency check, matched exact kernels."""

from conv import t, orbit, load, export, time, np

t.manual_seed(224101)
w = orbit(t.randn(16, 8, 3, 3))[t.randint(4, (4, 16)), t.arange(16)]
x = t.randn(16, 8, 32, 32)
methods = ["full", "mirror", "cache"]
fs = [load(export(m, w))[0] for m in methods]
for f in fs:
    t.testing.assert_close(f(x), fs[0](x), rtol=0, atol=0)
g = np.random.default_rng(224101)
times = np.zeros((55, 3))
for j in range(len(times)):
    for i in g.permutation(3):
        start = time.perf_counter()
        fs[i](x)
        times[j, i] = time.perf_counter() - start
print(methods, "milliseconds, quartiles after five warmup rounds")
print(np.percentile(times[5:] * 1000, [25, 50, 75], axis=0))
