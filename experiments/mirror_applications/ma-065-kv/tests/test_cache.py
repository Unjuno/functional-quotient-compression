import unittest
from cache import *


class Check(unittest.TestCase):
    def test_orthogonal(self):
        r = rot(np.arange(4))
        np.testing.assert_allclose(
            r @ r.transpose(0, 2, 1), np.tile(np.eye(4), (4, 1, 1)), atol=1e-6
        )

    def test_replay(self):
        x = np.ones((4, 8), "f")
        np.testing.assert_equal(unpack(pack([x]))[0], x)

    def test_equivalence(self):
        a = list(world(p["development"]["worlds_or_seeds"][0], "aligned"))
        self.assertLess(a[-1]["max_abs_vs_segmented"], 1e-5)
