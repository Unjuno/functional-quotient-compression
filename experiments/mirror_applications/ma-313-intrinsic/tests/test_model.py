from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            len(dump("mirror", t.zeros(4, 16, 16), t.zeros(16, 8), 0)), 4736
        )

    def test_factor(self):
        a = t.randn(16, 8)
        t.testing.assert_close(coords("mirror", a)[2, 3], a[2] * a[15])

    def test_drop(self):
        w = t.randn(4, 16, 16)
        c = t.zeros(12, 4, 8)
        c[:, 2] = 1
        x = t.randn(12, 1, 16)
        t.testing.assert_close(
            forward(x, w, basis(1), c, 2), forward(x, w, basis(1), c * 0)
        )
