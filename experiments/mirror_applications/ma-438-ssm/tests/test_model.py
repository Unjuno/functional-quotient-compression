from bench import *
import unittest


class Test(unittest.TestCase):
    def test_bands(self):
        np.testing.assert_array_equal(np.bincount(groups("mirror")), [8] * 4)

    def test_zero(self):
        np.testing.assert_array_equal(
            basis(np.ones(32), np.ones(32), 1), np.ones((1, 32))
        )

    def test_private(self):
        a = np.arange(32) / 100
        z = np.ones((8, 32))
        p = np.tile(a, (8, 1))
        np.testing.assert_allclose(
            decode(pack("full", [16], [a, a, z])),
            decode(pack("independent", [16], [p, p, z])),
        )
