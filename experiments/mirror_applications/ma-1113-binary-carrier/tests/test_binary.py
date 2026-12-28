from binary import *
import unittest


class Test(unittest.TestCase):
    def test_codec(self):
        x = np.random.default_rng(42).normal(size=(10, 4, 64)).astype(np.float32)
        for m, n in dict(
            native=10240, int4=1440, binary=480, shared=197, view=232
        ).items():
            blob, ref = encode(m, x)
            assert len(blob) == n
            np.testing.assert_array_equal(unpack(m, blob), ref)

    def test_unmerged(self):
        t.manual_seed(5)
        b = [t.randn(*s) for s in [(64, 64), (64,), (64, 64), (64,), (1, 64), (1,)]]
        x = t.randn(17, 64)
        p = t.randn(10, 4, 64)
        t.testing.assert_close(unmerged(b, x, p), pred(b, x, p[:, :2].mT @ p[:, 2:]))

    def test_table(self):
        a = json.loads(Path("runs/fresh.json").read_text())
        assert len(a) == 15 and {r["seed"] for r in a} == {111301, 111302, 111303}
        assert list(
            csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines())
        ) == [{k: str(v) for k, v in r.items()} for r in a]
        for r in a:
            assert r["bytes"] == 33796 + r["adapter"]
            self.assertAlmostEqual(
                sum(json.loads(r["task_nll"])) / 10, r["nll"], places=5
            )
