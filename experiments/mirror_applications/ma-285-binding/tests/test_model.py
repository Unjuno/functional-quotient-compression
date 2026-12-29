from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_norm(self):
        x = t.randn(8, 10, 16)
        t.testing.assert_close(
            transform(x, "four", t.randn(8, 32)).norm(dim=-1), x.norm(dim=-1)
        )

    def test_cycle(self):
        x = t.randn(8, 10, 16)
        a = t.zeros(8, 16)
        a[:, 1] = 1
        t.testing.assert_close(transform(x, "circ", a), x + x.roll(-1, -1))

    def test_size(self):
        self.assertEqual(len(dump("mirror", t.eye(16), t.zeros(8, 32))), 2176)
