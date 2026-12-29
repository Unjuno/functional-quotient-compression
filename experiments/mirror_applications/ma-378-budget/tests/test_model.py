from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        self.p = [t.randn(32, 112), t.randn(112, 16), t.randn(32, 4), t.randn(4, 16)]
        self.b = pack("mirror", [3], self.p)

    def test_size(self):
        self.assertEqual(len(self.b), 22400)

    def test_shared(self):
        x = t.randn(8, 32)
        t.testing.assert_close(forward(x, 0, *load(self.b)), child(x, *self.p[:2], 16))

    def test_slot(self):
        x = t.randn(8, 32)
        t.testing.assert_close(
            forward(x, 3, *load(self.b)),
            child(x, *self.p[:2], 64) + x @ self.p[2] @ self.p[3],
        )
