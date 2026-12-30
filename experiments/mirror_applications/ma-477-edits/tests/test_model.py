from bench import *
import unittest


class Test(unittest.TestCase):
    g = np.random.default_rng(1)
    x = unit(g.normal(size=(256, 64)))
    v = g.normal(size=(256, 16)).astype("f")

    def test_value(self):
        np.testing.assert_array_equal(load(pack("mirror", self.x, self.v))[1], self.v)

    def test_cos(self):
        q, i = queries(self.g, self.x, 64, 0.78)
        np.testing.assert_allclose((q * self.x[i]).sum(1), 0.78, atol=1e-6)

    def test_full(self):
        np.testing.assert_array_equal(
            search(pack("full", self.x, self.v), self.x)[0], np.arange(256)
        )
