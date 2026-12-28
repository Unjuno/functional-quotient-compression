from domain import *
import unittest


class Model(unittest.TestCase):
    def test_mask(self):
        e, r, y, _, _ = dataset(False)
        for seed in [1116, 111601, 111602, 111603]:
            reg, h, s = split(e, y, seed)
            assert not (h & s).any() and s.any(1).all()
            assert not ((y & ~h[:, reg, None]) & h[:, reg, None]).any()

    def test_head(self):
        e = t.randn(5, 16)
        r = t.randn(3, 8)
        d = t.randn(4, 8)
        reg = t.tensor([1, 0, 3, 0, 2])
        a = scores("phase", [e, r, d], reg)
        for i in range(5):
            t.testing.assert_close(a[:, i], scores("native", [e, r + d[reg[i]]])[:, i])


class Audit(unittest.TestCase):
    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 18 and {r["seed"] for r in a} == {111601, 111602, 111603}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert r["train"] + r["test"] == 1592
            self.assertAlmostEqual((r["head"] + r["tail"]) / 2, r["mrr"], places=6)
            if r["method"] == "view":
                assert r["bytes"] == 4704 + 14 + 128 + 10 * r["seen"]
