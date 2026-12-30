import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_float(self):
        b, c = rand(8, 64), rand(1024, 8)
        torch.testing.assert_close(decode("float", pack(b, c)).flatten(1), c @ b)

    def test_bytes(self):
        raw, n = encode("mirror", rand(8, 64), rand(1024, 8), None)
        self.assertEqual(len(raw) - n, 2176)

    def test_clip(self):
        raw, n = encode("two", torch.ones(8, 64), torch.full((1024, 8), 7.0), None)
        self.assertEqual(decode("two", raw).max(), 24)
