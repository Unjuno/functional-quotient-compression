from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_unit(self):
        np.testing.assert_allclose(abs(code("fourier", 8, 1)), 1)

    def test_storage(self):
        w = np.ones((8, 8, 8, 4), "f")
        self.assertLess(len(dump("mean", w, 0)), len(dump("fourier", w, 0)))

    def test_recovery(self):
        w = np.random.default_rng(0).normal(size=(8, 1, 8, 4)).astype("f").repeat(8, 1)
        x = np.ones((8, 2, 64), "f")
        np.testing.assert_allclose(
            load(dump("fourier", w, 0))(x),
            load(dump("independent", w, 0))(x),
            atol=2e-5,
        )
