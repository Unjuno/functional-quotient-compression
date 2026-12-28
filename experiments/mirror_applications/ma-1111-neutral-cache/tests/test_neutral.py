from neutral import *
import unittest


class Audit(unittest.TestCase):
    def test_replay(self):
        for seed in (111101, 111102, 111103):
            model, ids, _ = world(seed)
            state = prepare(model, ids, "replay")
            assert set(state) == {"shared", "ids", "method"}
            for i in range(4):
                np.testing.assert_allclose(
                    replay(model, state, i),
                    pre(model, ids, i)[1][1],
                    atol=1e-10,
                    rtol=0,
                )

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 30
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            self.assertAlmostEqual(
                np.percentile(json.loads(r["times"]), 95) * 1e6, r["p95_us"]
            )
            assert r["bytes"] == r["cache"] + r["model"]

    def test_endpoints(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        for r in a:
            if r["method"] in ["hybrid", "full", "replay", "r32"]:
                assert r["error"] <= 1e-9
        assert decision(a) == "FAIL"
