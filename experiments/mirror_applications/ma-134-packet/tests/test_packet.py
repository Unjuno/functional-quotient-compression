from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_private(self):
        for r in list(run(134000, "private"))[2:]:
            self.assertLess(r["tv"], 1e-7)
            self.assertAlmostEqual(r["acceptance"], r["observed"], delta=0.01)

    def test_repair(self):
        p = np.ones((64, 16), "f") / 16
        w = p.copy()
        w[:] = 0
        w[:, 7] = 0.7
        w[:, 9] = 0.3
        for m in ["mirror", "full", "fresh"]:
            y, z, _ = draw(m, [p, w], np.random.default_rng(7))
            self.assertEqual(set((z - y) % 16), {7, 9})
            self.assertAlmostEqual(np.mean((z - y) % 16 == 7), 0.7, delta=0.03)

    def test_quantile(self):
        self.assertEqual(quantile(np.array([[0, 0.5, 0.5]]), np.array([0.5]))[0], 2)
