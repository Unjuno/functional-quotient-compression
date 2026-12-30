import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_block(self):
        h = torch.eye(4).repeat(64, 4, 1, 1).flatten(1)
        x = rand(64, 5, 16)
        torch.testing.assert_close(read("block", h, x, 1), x)

    def test_size(self):
        self.assertEqual(init("delta").numel(), 16 * init("mirror").numel())

    def test_diag(self):
        x = rand(8, 64, 16)
        z = rand(64, 4, 16)
        torch.testing.assert_close(
            read("diag", update("diag", init("diag"), x, x), z, 8), z
        )
