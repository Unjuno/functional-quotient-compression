import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_sparse(self):
        t = torch.zeros(64, 65, dtype=torch.long)
        t[-1, -1] = 3
        self.assertTrue(torch.equal(t, decode(encode("mirror", t))))

    def test_dense(self):
        t = torch.randint(4, (64, 65))
        for m in ("packed", "zlib", "mirror"):
            self.assertTrue(torch.equal(t, decode(encode(m, t))))

    def test_length(self):
        self.assertEqual(len(bits(torch.ones(64, 65))), 1040)
