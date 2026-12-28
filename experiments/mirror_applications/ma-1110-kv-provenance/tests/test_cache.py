from cache import *
import unittest


class Test(unittest.TestCase):
    def test_reference(self):
        model, ids, queries = world(1110)
        for i in range(4):
            token = queries[i, 0]
            expected = pre(model, np.append(ids, token), i)[1][-1, -1] @ model["head"]
            for m in ["native", "hybrid"]:
                np.testing.assert_allclose(
                    forward(model, build(model, ids, m), m, i, token),
                    expected,
                    atol=1e-10,
                )

    def test_identity(self):
        model, ids, _ = world(1110)
        model["f"][:, 0] = 0
        for m in ["latent", "view"]:
            for i in range(4):
                np.testing.assert_allclose(
                    forward(model, build(model, ids, m), m, i, 7),
                    forward(model, build(model, ids, "native"), "native", i, 7),
                    atol=1e-10,
                )


class Audit(unittest.TestCase):
    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 15 and {r["seed"] for r in a} == {111001, 111002, 111003}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            self.assertAlmostEqual(
                np.percentile(json.loads(r["times"]), 95) * 1e6, r["p95_us"]
            )
            assert r["bytes"] == r["cache"] + r["model"]
            assert r["exact"] == (r["error"] <= 1e-9)

    def test_fresh(self):
        for seed in [111001, 111002, 111003]:
            model, ids, queries = world(seed)
            states = {
                m: build(model, ids, m) for m in ["native", "hybrid", "view", "latent"]
            }
            assert states["hybrid"]["shared"].shape == (1, 2, 128, 32)
            for j, (token, _) in enumerate(queries):
                y = {m: forward(model, s, m, j % 4, token) for m, s in states.items()}
                np.testing.assert_allclose(y["view"], y["latent"], atol=1e-10, rtol=0)
                np.testing.assert_allclose(y["hybrid"], y["native"], atol=1e-10, rtol=0)
