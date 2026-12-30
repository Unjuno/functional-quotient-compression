import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_copy(self):
        x, y, c = data(4, 2)
        torch.testing.assert_close(track("copy", None, y, c), y)

    def test_equivalence(self):
        x, y, c = data(12, 3)
        torch.testing.assert_close(
            track("lookup", torch.tensor([2.0, -1.0]), y, c),
            track("mirror", torch.tensor([2.0, -3.0]), y, c),
        )

    def test_bounds(self):
        x, y, c = data(16, 4)
        self.assertLessEqual(track("mlp", rand(17), y, c).abs().max(), y.abs().max())
