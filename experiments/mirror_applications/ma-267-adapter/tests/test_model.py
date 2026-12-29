from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_svd(self):
        w = t.randn(2, 16, 4) @ t.randn(2, 4, 16)
        t.testing.assert_close(prod(svd(w, 4)), w, atol=1e-5, rtol=1e-5)

    def test_identity(self):
        w = t.randn(2, 16, 16)
        self.assertTrue(t.equal(view(w, t.zeros(2, 8), "mirror"), w))

    def test_bytes(self):
        self.assertEqual(
            len(dump("mirror", 1, t.ones(8, 20), t.arange(2), t.zeros(2, 8))), 834
        )
