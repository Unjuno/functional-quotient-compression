import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_split(self):
        _, g, s = data()
        self.assertTrue((g[s[0]] == 0).all())

    def test_pack(self):
        x, g, _ = data()
        b, c = quant(x, g == 0)
        self.assertEqual(len(c), 2 * len(x))
        self.assertEqual(unpack(b, c).shape, x.shape)

    def test_held(self):
        _, g, s = data()
        for k in [1, 2]:
            self.assertTrue((g[s[k][:, -1]] == k).all())
