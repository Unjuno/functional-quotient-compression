import unittest
import numpy as np
from quant import export, decode, load, forward


class Check(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(8)
        self.w = g.normal(size=(4, 2, 64, 64)).astype("f")
        self.r = np.eye(64, 4, dtype="f")
        self.x = np.eye(4, 64, dtype="f")

    def b(self, m):
        return export(m, self.w, self.r)

    def y(self, m):
        return forward(self.x, *decode(*load(self.b(m))))

    def test_gate(self):
        np.testing.assert_equal(self.y("gate"), self.y("mirror"))

    def test_size(self):
        self.assertEqual(len(self.b("mirror")), 5920)

    def test_shared(self):
        self.w[1:] = self.w[0]
        np.testing.assert_equal(self.y("full"), self.y("mirror"))
