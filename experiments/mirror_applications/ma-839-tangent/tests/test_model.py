import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_split(self):
        self.assertEqual((~seen).sum(), 24)

    def test_derivative(self):
        torch.manual_seed(1)
        x = rand(12, 3, 8).double()
        w = rand(1, 6, 8, 8).double()
        d = rand(12, 6, 8, 8).double() * 1e-6
        torch.testing.assert_close(linear(x, w, d), net(x, w + d), atol=1e-9, rtol=0)

    def test_control(self):
        r = {t["mode"]: t for t in run(839000, "aligned")}
        self.assertEqual(r["random"]["model"], r["mirror"]["model"])
        self.assertEqual(r["full"]["output"], 0)
