from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_aligned(self):
        r = list(run(135000, "aligned"))
        self.assertAlmostEqual(r[-1]["tv"], 0.0025, places=6)
        self.assertLess(r[0]["tv"], 1e-7)

    def test_private(self):
        self.assertGreater(list(run(135000, "private"))[-1]["tv"], 0.1)

    def test_route(self):
        p = np.ones((64, 16), "f") / 16
        w = p.copy()
        w[1::2] = np.eye(16)[5]
        args = load(export("mirror", p, w))
        y, z = draw(*args, np.random.default_rng(5))
        self.assertTrue(np.all((z - y)[1::2] % 16 == 5))
