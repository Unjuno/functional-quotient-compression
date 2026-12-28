from online import *
import unittest


class Test(unittest.TestCase):
    def test_residual(self):
        t.manual_seed(42)
        u = t.linalg.qr(t.randn(64, 4)).Q
        p = [t.randn(1, 64, 4), t.randn(1, 4, 64)]
        a = [
            (delta(step(m, [], p, u)) - delta(p)).norm()
            for m in ("shared", "private1", "private2")
        ]
        assert a[0] > a[1] > a[2]

    def test_retention(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        for seed in [110501, 110502, 110503]:
            for m in methods:
                b = [r for r in a if r["seed"] == seed and r["method"] == m]
                assert sorted(r["digit"] for r in b) == list(range(10))
                assert [r["step"] for r in b] == list(range(1, 11))
                if m in ["native", "rank1", "rank2"]:
                    assert all(r["flips"] == 0 for r in b)

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 240
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        assert decision([dict(r, accuracy=0.1) for r in a]) == "NOT ESTABLISHED"
