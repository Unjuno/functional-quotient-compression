from bank import generate, compress, reload, forward, np, Path, csv
import unittest


class Test(unittest.TestCase):
    def test_rows(self):
        rows = list(csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()))
        assert len(rows) == 24
        for r in rows:
            times = np.load("runs/{seed}-{method}-{trace}.npy".format(**r))
            assert len(times) == 240
            self.assertAlmostEqual(np.percentile(times, 95) * 1e6, float(r["p95_us"]))
            self.assertAlmostEqual(3840 / times.sum(), float(r["eps"]))

    def test_replay(self):
        rows = list(csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()))
        for seed in (110001, 110002, 110003):
            bank, g, traces = generate(seed)
            assert len(set(g)) == 16
            for m in ("independent", "global", "cluster", "view"):
                b, size, h, _ = reload(compress(bank, g, m), m)
                for name, (ids, x) in traces.items():
                    (r,) = [
                        a
                        for a in rows
                        if (a["seed"], a["method"], a["trace"]) == (str(seed), m, name)
                    ]
                    assert h == r["sha256"] and size == int(r["bytes"])
                    i = ids[16:].reshape(-1)
                    z = x[16:].reshape(-1, 64, 1)
                    ref = forward(bank, "independent", i, z)
                    err = np.linalg.norm(forward(b, m, i, z) - ref) / np.linalg.norm(
                        ref - bank["base"] @ z
                    )
                    self.assertAlmostEqual(float(err), float(r["rmse"]), places=5)

    def test_diagonal(self):
        b, g, _ = generate(3)
        a = compress(b, g, "cluster")
        v = compress(b, g, "view")
        np.testing.assert_allclose(a["core"].diagonal(axis1=1, axis2=2), v["core"])
