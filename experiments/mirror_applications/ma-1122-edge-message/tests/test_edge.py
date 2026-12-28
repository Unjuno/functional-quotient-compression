from edge import *
import unittest


class Model(unittest.TestCase):
    def test_mask(self):
        e, r, y, _, _ = dataset(False)
        for seed in [1122, 112201, 112202, 112203]:
            mask, edges = split(y, seed)
            assert mask.sum() == 55 * 36 and t.equal(mask, mask.mT)
            assert not mask[tuple(edges.long().T)].any()
            assert len(edges) == int((y & ~mask).sum())

    def test_rotation(self):
        x = t.randn(10, 16)
        a = t.randn(10, 4)
        t.testing.assert_close(x.norm(dim=1), transform("view", x, a).norm(dim=1))
        t.testing.assert_close(transform("view", x, a * 0), transform("gain", x, a * 0))


class Audit(unittest.TestCase):
    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 18 and {r["seed"] for r in a} == {112201, 112202, 112203}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert r["train"] + r["test"] == 1592
            assert r["edges"] == (0 if r["method"] == "none" else r["train"])
            self.assertAlmostEqual((r["head"] + r["tail"]) / 2, r["mrr"], places=6)
            assert r["bytes"] == 3968 + r["relation_bytes"] + r["graph_bytes"]
