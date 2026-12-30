import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_nibbles(self):
        b = torch.zeros(2, 16, 13)
        b[:, 15] = 1
        y, n = codec("shared", [b], 2, torch.full((3, 13), 2.0), [1, 2])
        self.assertEqual(n, 5)
        self.assertEqual(y.min(), 2)

    def test_private(self):
        self.assertEqual(fit(rand(64, 13)).shape, (2, 16, 13))

    def test_rank(self):
        self.assertEqual(
            params("rank2", [None, rand(6, 2), rand(2, 13)], 0)[1].shape, (13,)
        )
