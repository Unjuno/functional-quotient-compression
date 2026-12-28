from mix import *
import unittest


class Test(unittest.TestCase):
    def test_cancel(self):
        u = t.eye(64)[:, :2]
        c = t.ones(10, 2, 64)
        c[1::2] *= 2
        assert mix("view", [u, c]).count_nonzero() == 0
        assert mix("shared", [u, c]).count_nonzero() > 0
        c[1::2] *= -1
        t.testing.assert_close(mix("view", [u, c]), mix("shared", [u, c]))

    def test_gauge(self):
        t.manual_seed(7)
        l = t.randn(10, 64, 2)
        r = t.randn(10, 2, 64)
        g = t.tensor([[1.0, 2.0], [0.0, 3.0]])
        t.testing.assert_close(project(l @ r), project((l @ g) @ t.linalg.solve(g, r)))

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 18 and {r["seed"] for r in a} == {110601, 110602, 110603}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert r["drift"] < 1e-7
            self.assertAlmostEqual(sum(json.loads(r["pairs"])) / 25, r["nll"])
            if r["method"] == "logits":
                assert r["flips"] == 0
        assert decision([dict(r, accuracy=0.1) for r in a]) == "NOT ESTABLISHED"
