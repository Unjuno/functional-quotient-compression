from federated import *
import unittest


class Test(unittest.TestCase):
    def test_aggregation(self):
        t.manual_seed(1)
        p = [[t.randn(64, k), t.randn(k, 64)] for k in ranks]
        a = aggregate(p)
        for m, (u, v) in a.items():
            blob = pack(m, list(range(6)), [], u, v)
            assert all(t.equal(d, decode(u, x)) for d, x in zip(read(blob)[1], v))

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 18 and {r["seed"] for r in a} == {110701, 110702, 110703}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert sum(json.loads(r["client_bytes"])) - 6 * 67080 == r["downlink"]
            self.assertAlmostEqual(sum(json.loads(r["client_nll"])) / 6, r["nll"])

    def test_gauge(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert all(r["drift"] < 1e-7 and r["flips"] == 0 for r in a)
