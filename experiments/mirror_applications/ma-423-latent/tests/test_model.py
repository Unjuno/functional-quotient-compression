from bench import *
import unittest


class Test(unittest.TestCase):
    x = np.random.default_rng(1).normal(size=(32, 8))
    y = np.random.default_rng(2).normal(size=(32, 48))

    def test_nearest(self):
        np.testing.assert_allclose(
            decode(pack("nearest", [], [self.x, self.y]), self.x), self.y
        )

    def test_linear(self):
        e, d = fit("mirror", self.x, self.y)
        np.testing.assert_allclose(
            e @ d, fit("direct", self.x, self.y)[0] @ d.T @ d, atol=1e-10
        )

    def test_oracle(self):
        d = fit("oracle", self.x, self.y)[0]
        np.testing.assert_allclose(d @ d.T, np.eye(4), atol=1e-10)
