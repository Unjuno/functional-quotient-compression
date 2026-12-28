from front import *
import unittest


class Audit(unittest.TestCase):
    def test_tt(self):
        t.manual_seed(4)
        p = [t.randn(3, 64, 4), t.randn(3, 4, 64)]
        for m in ("dense", "tt"):
            t.testing.assert_close(decode(m, encode(m, 16, p)), p[0] @ p[1])

    def test_grid(self):
        rows = json.loads(Path("runs/fresh.json").read_text())
        assert len(rows) == 684 and len(frontier(rows)) == 228
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in rows]
        for r in rows:
            self.assertAlmostEqual(mean(json.loads(r["task_nll"])), r["nll"])
            if r["method"] == "private":
                k, n = r["k"], r["count"]
                assert r["bytes"] == 67464 + 8 * (128 * k + n * k + 128 * n)

    def test_gates(self):
        rows = json.loads(Path("runs/fresh.json").read_text())
        assert decision([dict(r, accuracy=0.1) for r in rows]) == "NOT ESTABLISHED"
        assert all(r["eligible"] for r in frontier(rows) if r["method"] == "native")
