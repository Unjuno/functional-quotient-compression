from channel import *
import unittest


class Test(unittest.TestCase):
    def test_trace(self):
        t.manual_seed(1121)
        for m in ["shared", "native", "uniform"]:
            e = F.normalize(t.randn(6, 8))
            z = t.randn(3, 4)
            xs = [e] + matrices(
                m, 4, t.randn(*((3, 4, 8, 8) if m == "native" else (4, 8, 8))), z
            )
            w = (
                xs[1]
                if m == "native"
                else xs[1]
                * (
                    (xs[2] if m == "shared" else t.full((3, 4), 0.25)).sqrt()[
                        :, :, None, None
                    ]
                )
            )
            y = w @ e[0]
            rho = y.mT @ y
            t.testing.assert_close(rho.diagonal(dim1=-2, dim2=-1).sum(1), t.ones(3))
            assert t.linalg.eigvalsh(rho).min() > -1e-6
            t.testing.assert_close(
                evaluate(m, xs, 3)[:, 0], 10 * (e @ rho * e).sum(-1) - 2
            )

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 24 and {r["seed"] for r in a} == {112101, 112102, 112103}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: "" if v is None else str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert (r["complete"] or 0) < 1e-5
            n = r["high_queries"]
            self.assertAlmostEqual(
                (r["high"] * n + r["low"] * (402 - n)) / 402, r["mrr"], places=6
            )

    def test_gate(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert decision([dict(r, complete=0.001) for r in a]) == "NOT ESTABLISHED"
