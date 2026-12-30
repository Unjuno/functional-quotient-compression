from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m, t.zeros(2, 16, 16)).dump()) for m in ["mirror", "private"]],
            [2208, 2304],
        )

    def test_same(self):
        f = Model("mirror", t.randn(2, 16, 16))
        f.z.data.fill_(0.05)
        x, j = t.randn(4, 16, 16), t.arange(4)
        t.testing.assert_close(f(x, j), f(x, j, True))

    def test_norm(self):
        x = t.randn(4, 16, 16)
        t.testing.assert_close(
            x.norm(dim=-1), rotate(x, t.randn(4, 16, 8)).norm(dim=-1)
        )
