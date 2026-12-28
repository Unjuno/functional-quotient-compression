from kg import *
import unittest


class Model(unittest.TestCase):
    def test_rank(self):
        x = t.tensor([[[0.0, 2.0, 3.0], [0.0, 2.0, 0.0], [0.0, 4.0, 0.0]]])
        y = t.zeros_like(x, dtype=t.bool)
        y[0, 0, 1] = True
        f = y.clone()
        f[0, 0, 2] = True
        assert ranks(x, y, f)[1].tolist() == [1.0, 2.5]

    def test_isolation(self):
        t.manual_seed(1)
        r = t.randn(12, 32)
        a = compress(r, 4, 2)
        r[1::2] *= 10
        assert t.equal(a[0], compress(r, 4, 2)[0])

    def test_pair(self):
        e = t.randn(4, 16)
        r = t.randn(6, 32)
        a, b = r[2].chunk(2)
        z = F.normalize(e)
        t.testing.assert_close(
            score("pair", e, r, [])[2, 1, 3], 3 - (z[1] * a - z[3] * b).abs().sum()
        )


class Audit(unittest.TestCase):
    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 84 and {r["seed"] for r in a} == {112301, 112302, 112303}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: "" if v is None else str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert (
                r["train"] == 1592 and r["test"] == 201 and r["hits1"] <= r["mrr"] <= 1
            )
            assert r["bytes"] == r["relation_bytes"] + 2944
            assert r["drift"] < 1e-5

    def test_filter(self):
        e, r, y, test, known = dataset(True)
        assert len(e) == 14 and len(r) == 55 and int(known.sum()) == 1992
        assert not (y & test).any()
