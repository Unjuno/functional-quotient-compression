from gauges import *
import unittest


class Test(unittest.TestCase):
    def test_grid(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 480 and {r["seed"] for r in a} == {111501, 111502, 111503}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        assert decision(a) == "PROMISING"
        assert decision([dict(r, rank_wrong=1) for r in a]) == "FAIL"

    def test_codec(self):
        for dt in [np.float32, np.float64]:
            x = np.ones((8, 32, 4), dtype=dt)
            d, n, _, _ = codec("native", (x, x.transpose(0, 2, 1)))
            assert n == 256 + 2 * x.nbytes and np.all(d == 4)

    def test_identity(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        for r in a:
            if not r["condition"] and r["dtype"] == "float64":
                assert r["rank_wrong"] == 0
                if r["method"] == "native":
                    assert r["error"] == 0
            assert r["eligible"] == (r["error"] <= 0.25 and r["method"] != "native")
