from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "gain", "full"]],
            [1408, 1408, 4224],
        )

    def test_shuffle(self):
        f = Model("tied")
        with t.no_grad():
            f.w.copy_(t.eye(4))
        x = t.randn(4, 1, 16, 16)
        t.testing.assert_close(
            f.mix(x, 0), x.unflatten(-1, (4, 4)).transpose(-1, -2).flatten(-2)
        )

    def test_identity(self):
        x = t.randn(4, 1, 16, 16)
        t.manual_seed(1)
        a = Model("mirror")
        t.manual_seed(1)
        b = Model("tied")
        t.testing.assert_close(a(x), b(x))
