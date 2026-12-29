from bench import *
import unittest


class Test(unittest.TestCase):
    def test_reconstruction(self):
        w = t.randn(8, 4) @ t.randn(4, 256)
        a, v, z = compress(w)
        t.testing.assert_close(a + z @ v, w, atol=1e-5, rtol=1e-5)

    def test_size(self):
        self.assertEqual(
            len(pack("mirror", t.zeros(16, 8), compress(t.randn(8, 256)))), 5888
        )

    def test_equivalence(self):
        x, r, p = t.randn(20, 16), t.randn(16, 8), compress(t.randn(8, 256))
        t.testing.assert_close(forward(x, "mirror", r, p), forward(x, "output", r, p))
