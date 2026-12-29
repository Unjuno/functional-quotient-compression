from bench import *
import unittest


class Test(unittest.TestCase):
    def test_holdout(self):
        ids = t.cartesian_prod(*[t.arange(4)] * 3)
        self.assertEqual(int((ids.sum(1) % 4 == 0).sum()), 16)

    def test_norm(self):
        x = t.randn(3, 2, 4, 8)
        t.testing.assert_close(x.norm(dim=-1), apply(x, t.randn(3, 4)).norm(dim=-1))

    def test_omit(self):
        ids = t.tensor([[1, 2, 0], [1, 2, 3]])
        a, b = codes("time", t.randn(2, 4, 4), ids)
        t.testing.assert_close(a, b)
