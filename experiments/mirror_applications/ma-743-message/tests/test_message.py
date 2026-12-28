from message import *
import unittest


class Checks(unittest.TestCase):
    def test_norm(self):
        z = t.randn(4, 5, 16)
        t.testing.assert_close(
            transform("mirror", z, t.randn(4, 8)).norm(dim=2), z.norm(dim=2)
        )

    def test_side(self):
        z = t.randn(4, 5, 16)
        self.assertTrue((transform("mirror", z, t.zeros(4, 8))[:, :, ::2] >= 0).all())

    def test_idempotent(self):
        c = t.randn(4, 8)
        a = transform("mirror", t.randn(4, 5, 16), c)
        t.testing.assert_close(a, transform("mirror", a, c))
