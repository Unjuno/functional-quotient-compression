from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "private"]], [24976, 46208]
        )

    def test_code(self):
        a = Model("mirror", [1, 3, 5, 7])
        t.testing.assert_close(load(a.dump()).code, a.code)

    def test_nested(self):
        f = Model("mirror")
        x = t.randn(32, 32)
        y = f(x, 0)
        with t.no_grad():
            f.a[0][:, 16:] += 1
        t.testing.assert_close(y, f(x, 0))
