from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "split", "independent"]],
            [448, 512, 1024],
        )

    def test_kron(self):
        f = Model("split")
        u, v = f.b
        t.testing.assert_close(
            f()[1, 2], sum(t.kron(f.s[k], t.outer(u[k, 1], v[k, 2])) for k in range(2))
        )

    def test_mask(self):
        self.assertEqual(len(i), 12)
        self.assertFalse((i == j).any())
