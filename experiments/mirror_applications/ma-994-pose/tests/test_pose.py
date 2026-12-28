import unittest
import pose as p
import numpy as np


class Test(unittest.TestCase):
    def test_period(self):
        np.testing.assert_allclose(p.harmonics(0, 8), p.harmonics(360, 8), atol=1e-12)

    def test_delay(self):
        x = np.zeros((2, 256))
        x[:, 64] = 1
        np.testing.assert_equal(p.shift(x, np.array([2, -1])).argmax(1), [66, 63])

    def test_anchors(self):
        x = np.random.default_rng(994).normal(size=(36, 2, 256))
        a = p.decode(p.pack("aligned", x))
        np.testing.assert_allclose(p.update(*a, 20), x[2], atol=1e-5)
