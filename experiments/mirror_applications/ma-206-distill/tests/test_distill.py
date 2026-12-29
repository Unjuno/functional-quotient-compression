import unittest
from distill import *


class Test(unittest.TestCase):
    def test_kl(self):
        p = t.rand(4, 10, 8).softmax(-1)
        self.assertEqual(metrics(p, p)["member"], 0)
        self.assertEqual(metrics(p, p)["ece"], 0)

    def test_bytes(self):
        for m in ("gain", "mirror"):
            self.assertEqual(len(export(m, init(m, 7))), 1728)

    def test_identity(self):
        x = t.randn(1, 10, 8)
        t.testing.assert_close(rotate(x, t.zeros(4, 1, 4)), x.expand(4, -1, -1))
