from views import *
import unittest


class Check(unittest.TestCase):
    def test_replay(self):
        x = np.ones((128, 16), "f")
        np.testing.assert_equal(unpack(pack("tied", x))[1], x)

    def test_inverse(self):
        x = np.random.default_rng(2).normal(size=(4, 32, 16))
        a = np.ones((4, 1, 8))
        np.testing.assert_allclose(rotate(rotate(x, a), -a), x, atol=1e-10)

    def test_cancel(self):
        r = list(world(109000, "identity"))
        self.assertLess(r[0]["excess"], 1e-7)
        self.assertLess(r[-1]["max_abs_vs_rotated"], 1e-5)
