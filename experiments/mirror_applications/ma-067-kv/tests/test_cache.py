import unittest
from cache import *


class Check(unittest.TestCase):
    def test_turn(self):
        x = np.arange(4)
        np.testing.assert_equal(turn(turn(x)), -x)

    def test_replay(self):
        x = np.ones((4, 8), "f")
        np.testing.assert_equal(unpack(pack([x]))[0], x)

    def test_equivalence(self):
        a = list(world(p["development"]["worlds_or_seeds"][0], "aligned"))
        self.assertLess(a[-1]["max_abs_vs_gated"], 1e-5)
