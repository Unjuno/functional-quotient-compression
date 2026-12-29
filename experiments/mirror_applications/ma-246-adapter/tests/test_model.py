from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(len(Model("gain").dump()), len(Model("mirror").dump()))

    def test_identity(self):
        x = t.randn(16, 1, 16)
        t.manual_seed(1)
        a = Model("mirror")
        t.manual_seed(1)
        b = Model("tied")
        self.assertTrue(t.equal(a(x)[0], b(x)[0]))

    def test_generator(self):
        f = Model("hyper")
        self.assertEqual(f(t.randn(16, 3, 16)).shape, (16, 3, 16))
        self.assertEqual(len(f.dump()), 128 + 4 * (32 + 24 + 1152))
