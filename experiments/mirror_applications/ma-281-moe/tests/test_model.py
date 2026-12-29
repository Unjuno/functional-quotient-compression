from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "gain", "kron", "full"]],
            [768, 768, 1408, 8576],
        )

    def test_kron(self):
        f = Model("kron")
        t.testing.assert_close(f.weights()[0, 1], t.kron(f.l[0, 1], f.b[0, 1]))

    def test_tied(self):
        f = Model("tied")
        x = t.randn(32, 16)
        self.assertTrue(t.equal(f(x)[0], f(x, 2)[0]))
