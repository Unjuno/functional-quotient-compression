import json, csv, unittest
from pathlib import Path
from audit import decision, verdict, decode, canon, t


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = json.loads(Path("runs/fresh.json").read_text())

    def test_seeds(self):
        self.assertEqual([a["seed"] for a in self.a], [109601, 109602, 109603])
        self.assertEqual(len({a["base_hash"] for a in self.a}), 3)

    def test_table(self):
        self.assertEqual(
            list(csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())),
            [{k: str(v) for k, v in r.items()} for a in self.a for r in a["rows"]],
        )
        for a in self.a:
            assert len(a["rows"]) == 8
            for r in a["rows"]:
                self.assertAlmostEqual(
                    sum(json.loads(r["tasks"])[6:]) / 4, r["balanced"]
                )
                assert r["wall_s"] > 0 and r["train"] + r["test"] == 1797

    def test_gauge(self):
        for a in self.a:
            assert a["drift"] < 1e-7 and not a["changed"]
            for r, s in zip(a["rows"], a["gauged"]):
                assert r["tasks"] == s["tasks"] and r["bytes"] == s["bytes"]
        assert verdict(self.a, "rows") == verdict(self.a, "gauged")

    def test_gates(self):
        assert decision([dict(self.a[0], changed=1)]) == "NOT ESTABLISHED"
        assert decision([dict(self.a[0], drift=0.001)]) == "NOT ESTABLISHED"

    def test_core(self):
        t.manual_seed(77)
        x = t.randn(64, 64)
        u, s, v = canon(x, 8)
        c = t.randn(10, 8)
        t.testing.assert_close(
            decode("view", [u, v, c]), decode("dense", [u, v, t.diag_embed(c)])
        )
