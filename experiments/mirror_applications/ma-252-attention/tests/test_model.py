from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_symmetry(self):
        x = t.randn(3, 8, 12)
        for m in ["qk", "tied", "gain"]:
            s = Model(m)(x)[1]
            t.testing.assert_close(s, s.mT)

    def test_direction(self):
        f = Model("mirror")
        with t.no_grad():
            f.a.fill_(1)
        s = f(t.randn(3, 8, 12))[1]
        self.assertGreater((s - s.mT).norm(), 1)

    def test_bytes(self):
        self.assertEqual(len(Model("gain").dump()), len(Model("mirror").dump()))
