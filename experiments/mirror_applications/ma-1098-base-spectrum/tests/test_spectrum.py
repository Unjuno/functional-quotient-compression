import unittest, json, csv
from pathlib import Path
from spectrum import pack, load, decode, extract, t, decision


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(Path("runs/fresh.json").read_text())

    def test_csv(self):
        assert len(self.rows) == 21
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in self.rows]

    def test_scores(self):
        for r in self.rows:
            for k in ("accuracy", "nll"):
                self.assertAlmostEqual(sum(json.loads(r["task_" + k])[6:]) / 4, r[k])
            assert (
                r["cold_s"] > 0 and r["warm_s"] > 0 and r["train"] + r["test"] == 1797
            )

    def test_payload(self):
        for seed in (109801, 109802, 109803):
            a = {r["method"]: r["bytes"] for r in self.rows if r["seed"] == seed}
            assert len(a) == 7
            for m in ("rank1", "diag", "random", "core"):
                assert a[m] == a["base"] + 5120

    def test_load(self):
        t.manual_seed(7)
        b = [t.randn(64, 64) for _ in range(6)]
        for m in ("core", "random", "diag"):
            c = t.randn(10, 64) if m == "diag" else t.randn(10, 8, 8)
            blob = pack(m, 9, b, [c])
            assert t.equal(load(blob)[1], decode(m, extract(m, b, 9) + [c]))
            with self.assertRaises(AssertionError):
                load(blob + b"!")

    def test_floor(self):
        assert decision([dict(r, accuracy=0.7) for r in self.rows]) == "NOT ESTABLISHED"
