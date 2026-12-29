from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "gain", "independent"]],
            [384, 384, 704],
        )

    def test_kron(self):
        f = Model("independent")
        t.testing.assert_close(f()[1], t.kron(f.s[0], f.b[0, 1]))

    def test_rotation(self):
        f = Model("mirror")
        with t.no_grad():
            f.a[:, 2:].normal_()
        t.testing.assert_close(
            f().norm(dim=(1, 2)), (f.b.norm() * f.s.norm()).expand(8)
        )
