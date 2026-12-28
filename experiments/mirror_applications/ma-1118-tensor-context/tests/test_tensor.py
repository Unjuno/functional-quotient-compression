from tensor import *
import unittest


class Model(unittest.TestCase):
    def test_lift(self):
        r = t.randn(7, 2)
        w = t.randn(4, 2)
        c = lift("view", r, w)
        t.testing.assert_close(c.norm(dim=-1), r.norm(dim=-1)[:, None].expand(-1, 4))
        e = t.randn(5, 16)
        core = t.randn(4, 256)
        g = t.tensor([0, 1, 3, 0, 2])
        s = scores("view", [e, r, core, w, g])
        for i in range(5):
            t.testing.assert_close(
                s[:, i],
                score("tucker", e, c[:, g[i]], [core])[:, i],
                atol=1e-4,
                rtol=1e-4,
            )

    def test_mask(self):
        a = hold(list(range(14)), ["foo", "relfoo1", "relfoo2", "bar"], 1118)
        assert t.equal(a, a.mT) and t.equal(a[0], a[2])


class Audit(unittest.TestCase):
    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 18 and {r["seed"] for r in a} == {111801, 111802, 111803}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert r["train"] + r["test"] == 1592
            self.assertAlmostEqual((r["head"] + r["tail"]) / 2, r["mrr"], places=6)
            if r["method"] == "view":
                assert r["bytes"] == 2944 + 14 + 32 + 440 + 4096
