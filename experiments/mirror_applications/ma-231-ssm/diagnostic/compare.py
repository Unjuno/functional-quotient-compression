import bench as b
from bench import np, ct, time, tempfile, subprocess, json

one = b.apply
with tempfile.TemporaryDirectory() as tmp:
    lib = tmp + "/two.so"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            "diagnostic/split.c",
            "-o",
            lib,
        ],
        check=True,
    )
    two = ct.CDLL(lib).apply
    two.argtypes = one.argtypes
    two.restype = None
rows = []
for seed in range(230111, 230114):
    g = np.random.default_rng(seed)
    x = g.normal(size=(8, 64, 128)).astype("f")
    w = (g.normal(size=(128, 128)) / 128**0.5).astype("f")
    a = g.uniform(-1, 1, (8, 1, 64)).astype("f")
    f, _ = b.load(b.export("fused", w, a), 64)
    times = np.zeros((110, 2))
    b.apply = one
    y = f(x).copy()
    b.apply = two
    np.testing.assert_allclose(y, f(x), atol=2e-6)
    for j in range(len(times)):
        for k in g.permutation(2):
            b.apply = (one, two)[k]
            start = time.perf_counter_ns()
            f(x)
            times[j, k] = time.perf_counter_ns() - start
    rows.append(dict(seed=seed, median_us=(np.median(times[10:], 0) / 1000).tolist()))
print(rows)
open("diagnostic/results.json", "w").write(json.dumps(rows, indent=2))
