from vector import t, sparse, decode, Path, json, csv
import unittest


class Codec(unittest.TestCase):
    def test_selector(self):
        t.manual_seed(12)
        bank = t.randn(32, 16)
        logits = t.randn(10, 16, 32)
        p = sparse([bank, logits])
        mask = logits >= logits.sort(-1).values[..., -2, None]
        ref = logits.masked_fill(~mask, -t.inf).softmax(-1) @ bank
        t.testing.assert_close((bank[p[1].long()] * p[2][..., None]).sum(-2), ref)
        assert p[1].dtype == t.uint8
        for m in ["gain", "view"]:
            t.testing.assert_close(
                decode(m, p + [t.zeros(10, 16)], 12), decode("vb", p, 12)
            )


class Results(unittest.TestCase):
    def test_cost(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        for r in a:
            if r["vectors"]:
                assert (
                    r["bytes"]
                    == 67464
                    + sum(r[k] for k in ["vectors", "indices", "weights", "extra"])
                    and 2 <= r["used"] <= 32
                )

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 18 and {r["seed"] for r in a} == {110301, 110302, 110303}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            self.assertAlmostEqual(sum(json.loads(r["task_nll"])) / 10, r["nll"])
