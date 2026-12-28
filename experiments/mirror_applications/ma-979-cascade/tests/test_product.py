import unittest
import product as p
import numpy as np


class Test(unittest.TestCase):
    def setUp(self):
        a, c = np.random.default_rng(979).normal(size=(2, 8, 8))
        self.x = np.stack(np.broadcast_arrays(a[:, None], c[None]), 2)

    def test_composition(self):
        x = self.x
        np.testing.assert_allclose(
            p.matrix(x), p.matrix(x[:, :, 1:]) @ p.matrix(x[:, :, :1]), atol=1e-12
        )

    def test_factor(self):
        np.testing.assert_equal(
            p.decode(p.pack("native", self.x)), p.decode(p.pack("mirror", self.x))
        )

    def test_energy(self):
        np.testing.assert_allclose((abs(p.matrix(self.x)) ** 2).sum(-1), 1)
