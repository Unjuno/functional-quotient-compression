from route import *
import unittest


class Test(unittest.TestCase):
    def test_gl(self):
        t.manual_seed(8)
        a = [t.randn(10, 64, 2), t.randn(10, 2, 64)]
        b = gauge(a)
        t.testing.assert_close(a[0] @ a[1], b[0] @ b[1])
        assert t.equal(route("canonical", a, b), t.arange(10))

    def test_codec(self):
        p = [t.randn(10, 64, 2), t.randn(10, 2, 64), t.randperm(10).byte(), t.randn(10)]
        b = [t.ones(3)] * 6
        blob = pack("canonical", b, p)
        assert t.equal(read(blob)[1], decode("canonical", p))
        assert len(blob) == len(pack("native", b, p[:2])) + 90

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 15 and {r["seed"] for r in a} == {110801, 110802, 110803}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: "" if v is None else str(v) for k, v in r.items()} for r in a]
        for r in a:
            self.assertAlmostEqual(sum(json.loads(r["task_nll"])) / 10, r["nll"])
            assert r["source_n"] + r["query_n"] + r["test"] == 1797
