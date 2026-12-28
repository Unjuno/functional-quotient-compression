from merge import t, decode, read, pack, Path, json, csv, decision
import unittest


class Test(unittest.TestCase):
    def test_mean(self):
        t.manual_seed(1)
        for m in ["ctm8", "view"]:
            p = [
                t.randn(64, 8),
                t.randn(8, 64),
                t.randn(10, 8) if m == "view" else t.randn(10, 8, 8),
            ]
            t.testing.assert_close(
                decode(m, p)[:5].mean(0), decode(m, p[:2] + [p[2][:5].mean(0)])
            )

    def test_codec(self):
        b = [t.randn(64, 64)] * 6
        p = [t.randn(10, 64, 2), t.randn(10, 2, 64)]
        blob = pack("independent", 0, b, p, "retrieve")
        assert t.equal(read(blob)[1], decode("independent", p))
        assert len(blob) == 384 + 8 * sum(x.numel() for x in b + p)

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 39 and {r["seed"] for r in a} == {110101, 110102, 110103}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            z = json.loads(r["task_nll"])
            assert len(z) == (10 if r["mode"] == "retrieve" else 1)
            self.assertAlmostEqual(sum(z) / len(z), r["nll"])
            assert r["warm_s"] > 0 and r["cold_s"] > 0
        assert decision([dict(r, accuracy=0) for r in a]) == "NOT ESTABLISHED"
