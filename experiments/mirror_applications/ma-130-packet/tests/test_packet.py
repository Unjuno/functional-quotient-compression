from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_aligned(self):
        r = list(run(130000, "aligned"))
        self.assertGreater(r[-1]["acceptance"], 0.99999)

    def test_rates(self):
        for r in list(run(130000, "private"))[2:]:
            self.assertAlmostEqual(r["acceptance"], r["observed"], delta=0.01)

    def test_residual(self):
        p = np.ones((64, 16), "f") / 16
        w = p.copy()
        w[:] = 0
        w[:, 7] = 1
        y, z, rate = draw("pooled", [p, w, np.eye(16)[2]], np.random.default_rng(2))
        self.assertEqual(rate, 0)
        np.testing.assert_equal(z, (y + 7) % 16)
