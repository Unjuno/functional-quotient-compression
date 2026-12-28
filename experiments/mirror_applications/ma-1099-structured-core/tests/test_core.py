from core import rotate, delta, pack, load, decision, t, Path, csv, json
import unittest


class Codec(unittest.TestCase):
    def test_rotation(self):
        x = t.randn(10, 8, 8)
        for k in (4, 12):
            a = t.randn(10, k)
            y = rotate(x, a)
            t.testing.assert_close(y.mT @ y, x.mT @ x)
            t.testing.assert_close(rotate(x, 0 * a), x)

    def test_codec(self):
        b = [t.randn(64, 64) for _ in range(6)]
        for m, p in [
            ("g24", [t.randn(64, 8), t.randn(8, 64), t.randn(10, 32)]),
            ("vera", [t.randn(10, 72)]),
        ]:
            bb, d = load(pack(m, 31, b, p))
            self.assertTrue(t.equal(d, delta(m, p, 31)))
            self.assertTrue(all(t.equal(x, y) for x, y in zip(b, bb)))


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = json.loads(Path("runs/fresh.json").read_text())

    def test_table(self):
        assert len(self.a) == 30
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in self.a]

    def test_cost(self):
        for seed in (109901, 109902, 109903):
            b = {r["method"]: r["bytes"] for r in self.a if r["seed"] == seed}
            assert len(b) == 10 and b["out"] == b["in"]
            assert b["dense"] - b["g24"] == 2560 and b["g24"] - b["g8"] == 1280

    def test_metrics(self):
        for r in self.a:
            self.assertAlmostEqual(sum(json.loads(r["tasks"])[6:]) / 4, r["accuracy"])
            assert r["cold_s"] > 0 and r["warm_s"] > 0
        assert decision([dict(r, accuracy=0.5) for r in self.a]) == "NOT ESTABLISHED"
