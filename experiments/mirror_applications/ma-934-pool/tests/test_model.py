import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_wire(self):
        x = rand(4, 16)
        self.assertTrue(torch.equal(x, wire(x)))

    def test_mlp(self):
        t = model(65)
        x = rand(4, 16)
        torch.testing.assert_close(t.transformer.h[0].mlp(x), mlp(x, weights(t)))

    def test_bridge(self):
        x = rand(64, 16)
        a, b = bridge(x, x, torch.nn.Identity(), torch.nn.Identity())
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
