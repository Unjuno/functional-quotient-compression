from alias import *
import unittest


class Test(unittest.TestCase):
    def test_buffers(self):
        model, ids, _ = world(1112)
        for m in ["copy", "alias"]:
            state = codec(build_bank(model, ids, m))[0]
            handles = fork(state)
            for i in range(1, 4):
                assert np.shares_memory(handles[0], handles[i]) == (m == "alias")
                assert not np.shares_memory(state["p0"], state["p" + str(i)])

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 36
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            self.assertAlmostEqual(
                np.percentile(json.loads(r["times"]), 95) * 1e6, r["p95_us"]
            )

    def test_provenance(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        for seed in (111201, 111202, 111203):
            for n in (128, 512):
                b = {
                    r["method"]: r for r in a if r["seed"] == seed and r["length"] == n
                }
                assert len({r["token_hash"] for r in b.values()}) == 1
                assert b["copy"]["resident"] - b["alias"]["resident"] == 3 * n * 512
                assert all(r["error"] < 1e-9 for m, r in b.items() if m != "late")
