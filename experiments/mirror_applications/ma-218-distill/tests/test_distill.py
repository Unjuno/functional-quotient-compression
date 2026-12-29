import unittest
from distill import *


class Test(unittest.TestCase):
    def test_kl(self):
        z = t.randn(1, 8, 8)
        t.testing.assert_close(
            calibrate(z, [t.zeros(1, 1, 1), t.zeros(4, 1, 4)]).mean(0), z.softmax(-1)[0]
        )
        self.assertEqual(auc(t.arange(4), t.tensor([False, False, True, True])), 1)
        p = t.rand(4, 10, 8).softmax(-1)
        self.assertEqual(metrics(p, p)["member"], 0)
        self.assertEqual(metrics(p, p)["ece"], 0)

    def test_bytes(self):
        for m in ("gain", "mirror"):
            self.assertEqual(len(export(m, init(m, 7))), 1728)

    def test_identity(self):
        x = t.randn(1, 10, 8)
        t.testing.assert_close(rotate(x, t.zeros(4, 1, 4)), x.expand(4, -1, -1))
