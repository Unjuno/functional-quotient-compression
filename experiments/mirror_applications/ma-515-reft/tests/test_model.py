from bench import *
import unittest


class Test(unittest.TestCase):
    z = np.random.default_rng(1).normal(size=(64, 16)).astype("f")

    def test_exact(self):
        np.testing.assert_array_equal(load(pack("full", self.z)), self.z)

    def test_scalar(self):
        self.assertLess(
            abs(load(pack("scalar4", self.z)).numpy() - self.z).max(),
            np.ptp(self.z) / 29,
        )

    def test_vq(self):
        z = np.tile(self.z[:16], (4, 1))
        np.testing.assert_allclose(load(pack("mirror", z)), z)
