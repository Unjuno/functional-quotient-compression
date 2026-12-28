from osi import *
import unittest


class Test(unittest.TestCase):
    def test_holdout(self):
        self.assertFalse((train[:, None] == test).all(2).any())
        for col in test.T:
            self.assertTrue((col.unique(return_counts=True)[1] == 3).all())

    def test_constant(self):
        w = [t.rand(16, 7), t.rand(16), t.rand(2, 16), t.rand(2), t.rand(24, 34)]
        self.assertEqual(len(codec("constant", w)[0]), 4)

    def test_svd(self):
        w = t.randn(16, 2) @ t.randn(2, 7)
        _, a, b = compress("rank2", [w])
        t.testing.assert_close(a @ b, w[:, 4:], atol=1e-5, rtol=1e-5)

    def test_delay(self):
        v, h, d, p, r = init(9)
        new, _ = step(v, h, t.ones_like(d), p * 0, 0, test, r)
        self.assertTrue(t.equal(v, new))
