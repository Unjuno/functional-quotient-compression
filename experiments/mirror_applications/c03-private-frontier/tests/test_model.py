import unittest
from run import *


class Tests(unittest.TestCase):
    def test_split(self):
        d = torch.randn(8640, 7)
        torch.manual_seed(1)
        w, x, y = tasks(d)
        d.view(12, 720, 7)[:, 528:] += 5
        torch.manual_seed(1)
        b, u, v = tasks(d)
        self.assertTrue(
            torch.equal(w, b)
            and torch.equal(x[:, 0], u[:, 0])
            and not torch.equal(y, v)
        )

    def test_cost(self):
        x = torch.randn(84, 96, 24)
        q = {m: len(encode(m, p)) for m, p, _ in models(x, x)}
        self.assertLess(q["4+1"], q["0+2"])

    def test_reconstruct(self):
        x = torch.randn(84, 96, 24)
        q = {m: p for m, p, _ in models(x, x)}
        torch.testing.assert_close(decode("full", q["full"]), x)
