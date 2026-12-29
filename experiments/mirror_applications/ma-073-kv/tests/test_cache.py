import unittest
from cache import *


class Check(unittest.TestCase):
    def test_factor(self):
        v = np.ones((4, 16, 4), "f")
        u, h = factor(v, 1)
        np.testing.assert_allclose(u @ h, v, atol=1e-6)

    def test_replay(self):
        x = np.ones((4, 8), "f")
        np.testing.assert_equal(unpack(pack([x]))[0], x)

    def test_equivalence(self):
        a = list(world(p["development"]["worlds_or_seeds"][0], "aligned"))
        self.assertLess(a[-1]["max_abs_vs_joint"], 1e-5)
