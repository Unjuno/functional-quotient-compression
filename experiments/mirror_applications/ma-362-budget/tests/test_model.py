from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "private"]], [4416, 7296]
        )

    def test_nested(self):
        f = Model("mirror")
        x = t.randn(3, 6, 8)
        y = f(x, 0)
        with t.no_grad():
            f.blocks[0].a[:, 8:] += 1
        t.testing.assert_close(y, f(x, 0))

    def test_causal(self):
        f = Model("mirror")
        x = t.randn(3, 6, 8)
        y = f(x, 2)
        x[:, 3:] = 0
        t.testing.assert_close(y[:, :3], f(x, 2)[:, :3])
