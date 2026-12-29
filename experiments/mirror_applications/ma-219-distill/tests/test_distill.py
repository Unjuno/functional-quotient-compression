import unittest
from distill import *


class Test(unittest.TestCase):
    def test_kl(self):
        self.assertEqual(auc(t.arange(4), t.tensor([False, False, True, True])), 1)
        p = t.rand(4, 10, 8).softmax(-1)
        self.assertEqual(metrics(p, p)["member"], 0)
        self.assertEqual(metrics(p, p)["ece"], 0)

    def test_bytes(self):
        a = init("maskedmirror", 5)
        x = t.randn(32, 16)
        p = forward("maskedmirror", a, x).softmax(-1)
        t.testing.assert_close(adaptive(a, x, "two")[0][0], p[:2].mean(0))
        self.assertEqual(adaptive(a, x, "js")[1], 16)
        t.testing.assert_close(mask(t.ones(1, 16)).sum(0), t.full((1, 16), 3.0))
        self.assertEqual(len(export("maskedmirror", init("maskedmirror", 7))), 1728)
        for m in ("gain", "mirror"):
            self.assertEqual(len(export(m, init(m, 7))), 1728)

    def test_identity(self):
        x = t.randn(1, 10, 8)
        t.testing.assert_close(rotate(x, t.zeros(4, 1, 4)), x.expand(4, -1, -1))
