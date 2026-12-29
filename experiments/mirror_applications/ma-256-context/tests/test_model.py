from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_unit(self):
        np.testing.assert_allclose(abs(code("fourier", 8, 1)), 1)

    def test_alias(self):
        a = code("fourier", 16, 0)
        np.testing.assert_allclose(a[0], a[8], atol=1e-6)

    def test_separation(self):
        w = np.tile(np.eye(16, dtype="f"), (8, 8, 1))
        x = np.ones((8, 2, 128), dtype="f")
        np.testing.assert_allclose(load(dump("fourier", w, 0))(x), x @ w, atol=1e-5)
