from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "gain", "eq"]], [352, 352, 896]
        )

    def test_rotation(self):
        x = t.randn(8, 6, 8)
        for m in ["eq", "mirror", "free"]:
            f = Model(m)
            t.testing.assert_close(f(rot(x, 0.4)), rot(f(x), 0.4))

    def test_roles(self):
        f = Model("mirror")
        x = t.randn(3, 6, 8)
        with t.no_grad():
            f.a[0, 0] = 1
        self.assertFalse(t.equal(f(x)[:, 0], f(x)[:, 1]))
