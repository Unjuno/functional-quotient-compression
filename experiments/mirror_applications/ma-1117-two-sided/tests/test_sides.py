from sides import *
import unittest


class Model(unittest.TestCase):
    def test_mask(self):
        e, r, y, _, _ = dataset(False)
        for seed in [1117, 111701, 111702, 111703]:
            g, h = hold(e, y, seed)
            assert t.equal(h, h.mT) and (y & ~h).any((1, 2)).all()
            assert not ((y & h).mT & (y & ~h)).any()

    def test_score(self):
        t.manual_seed(7)
        e = t.randn(5, 16)
        r = t.randn(3, 8)
        b = t.randn(8, 32)
        w = t.randn(2, 4, 16)
        g = t.tensor([0, 2, 1, 3, 0])
        s = scores("view", [e, r, b, w, g])
        z = F.normalize(e)
        for i in range(5):
            for j in range(5):
                left, right = (r @ b).chunk(2, 1)
                t.testing.assert_close(
                    s[:, i, j],
                    3
                    - (left * z[i] * (1 + w[0, g[i]]) - right * z[j] * (1 + w[1, g[j]]))
                    .abs()
                    .sum(1),
                )


class Audit(unittest.TestCase):
    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 21 and {r["seed"] for r in a} == {111701, 111702, 111703}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: "" if v is None else str(v) for k, v in r.items()} for r in a]
        for r in a:
            keys = ["one", "one_many", "many_one", "many"]
            assert sum(r[k + "_n"] for k in keys) == 2 * r["test"]
            assert r["train"] + r["test"] == 1592
            self.assertAlmostEqual(
                sum((r[k] or 0) * r[k + "_n"] for k in keys) / (2 * r["test"]),
                r["mrr"],
                places=6,
            )
