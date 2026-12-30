from bench import *
import unittest


class Test(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(np.linalg.matrix_rank(basis(256, 64)[::2]), 64)

    def test_bytes(self):
        self.assertEqual(len(pack("mirror", [32, 4], [np.ones((32, 8, 4))])), 4224)

    def test_swap(self):
        b = pack("mirror", [32, 4], [np.arange(1024).reshape(32, 8, 4)])
        np.testing.assert_array_equal(decode(b, True)[:, :32], decode(b)[:, 32:64])
