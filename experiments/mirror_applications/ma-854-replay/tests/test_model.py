import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_roundtrip(self):
        h = rand(16, 32, 32)
        self.assertTrue(torch.equal(h, restore("full", pack(h))))

    def test_replay(self):
        k, v = rand(4, 16, 32), rand(4, 16, 32)
        self.assertTrue(
            torch.equal(
                update(torch.zeros(16, 32, 32), k, v), restore("kv", pack(k, v))
            )
        )

    def test_cost(self):
        self.assertEqual(len(pack(rand(16, 32, 4), rand(4, 32))), 8832)
