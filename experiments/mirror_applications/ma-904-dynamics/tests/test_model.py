import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_split(self):
        self.assertEqual((~seen).sum(), 72)

    def test_rotate(self):
        f = rand(24, 2)
        p = [torch.ones(12), torch.arange(80), torch.zeros(80, 2)]
        torch.testing.assert_close(
            pred("mirror", [f.flip(1), *p])[:, :, :2],
            pred("mirror", [f, *p])[:, :, :2].flip(2),
        )

    def test_contact(self):
        y = simulate(torch.ones(12), torch.ones(24, 2), False, (i == 0) & (j == 0))
        self.assertGreater(y[:, :, 3].sum(), 0)
