import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_nfe(self):
        for m, n in [("heun", 4), ("mirror", 4), ("teacher", 32), ("adaptive", 4)]:
            calls = []

            def f(z):
                calls.append(1)
                return z[:, :64]

            solve(f, rand(5, 64), m, [torch.zeros(64, 4), torch.zeros(1, 4)])
            self.assertEqual(len(calls), n)

    def test_fd(self):
        x = rand(128, 64)
        self.assertAlmostEqual(distance(x, x), 0, places=6)

    def test_header(self):
        p = list(net().requires_grad_(False).parameters()) + [
            torch.zeros(64, 4),
            torch.zeros(1, 4),
        ]
        self.assertEqual(len(load(pack(*p))), 8)
