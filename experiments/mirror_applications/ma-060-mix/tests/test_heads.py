import unittest
from heads import *


class Check(unittest.TestCase):
    def test_inverse(self):
        g = np.random.default_rng(1)
        y = g.normal(size=(4, len(S), 16, 4))
        a = g.normal(size=(4, 8))
        np.testing.assert_allclose(rotate(rotate(y, a), -a), y, atol=1e-8)

    def test_shapes(self):
        self.assertEqual(
            len(list(world(P["development"]["worlds_or_seeds"][0], "aligned"))), 5
        )

    def test_empty(self):
        x = np.zeros((1, 8, 16))
        self.assertEqual(
            forward(np.ones((4, 3, 16, 4)), np.ones((4, 4, 16)), x).sum(), 0
        )

    def test_recovery(self):
        g = np.random.default_rng(60001)
        y = rotate(
            np.repeat(g.normal(size=(1, 3, 16, 4)), 4, 0), g.uniform(-1, 1, (4, 8))
        )
        a, t = fit("mirror", y)
        np.testing.assert_allclose(rotate(np.repeat(a, 4, 0), t), y, atol=1e-7)
