import unittest
import private as p
import numpy as np


class Test(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((32, 64))
        self.x[:, :8] = np.arange(32)[:, None] / 8
        for i in range(32):
            self.x[i, 8 + 4 * (i % 8) : 12 + 4 * (i % 8)] = 1

    def test_exact(self):
        np.testing.assert_equal(
            p.decode(p.pack("full", self.x)), p.decode(p.pack("four", self.x))
        )

    def test_union(self):
        q = p.decode(p.pack("four", self.x))
        self.assertEqual(int((q != q[:1]).any(0).sum()), 40)

    def test_bytes(self):
        self.assertEqual(len(p.pack("four", self.x)), 96 + 128 + 8 + 512 + 128 + 256)
