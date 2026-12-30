from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["adapter", "mirror"]], [1728] * 2
        )

    def test_causal(self):
        x = t.randn(4, 6, 8)
        f = Model("mirror")
        y = f(x)
        x[:, 3:] = 0
        t.testing.assert_close(y[:, :3], f(x)[:, :3])

    def test_uniform(self):
        f = Model("mirror")
        x = t.randn(3, 6, 8)
        with t.no_grad():
            f.r.zero_()
        t.testing.assert_close(f(x), f(x, True))
