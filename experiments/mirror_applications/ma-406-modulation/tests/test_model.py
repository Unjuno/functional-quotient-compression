from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "input", "private"]],
            [1024, 1024, 3200],
        )

    def test_norm(self):
        t.testing.assert_close(Model("mirror").weights().norm(dim=1), t.ones(4, 24))

    def test_causal(self):
        x = t.randn(4, 6, 8)
        j = t.arange(4)
        f = Model("mirror")
        y = f(x, j)
        x[:, 3:] = 0
        t.testing.assert_close(y[:, :3], f(x, j)[:, :3])
