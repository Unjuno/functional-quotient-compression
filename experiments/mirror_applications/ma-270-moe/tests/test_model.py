from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "ia3", "full"]],
            [3008, 3008, 9536],
        )

    def test_tied(self):
        f = Model("tied")
        x = t.randn(32, 12)
        self.assertTrue(t.equal(f(x)[0], f(x, 2)[0]))

    def test_identity(self):
        t.manual_seed(1)
        a = Model("mirror")
        t.manual_seed(1)
        b = Model("ia3")
        x = t.randn(32, 12)
        self.assertTrue(t.equal(a(x)[0], b(x)[0]))
