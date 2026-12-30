import unittest
from run import *


class Tests(unittest.TestCase):
    def test_split(self):
        d = torch.randn(8640, 7)
        torch.manual_seed(1)
        w, _, x, y = tasks(d)
        d.view(12, 720, 7)[:, 528:] += 5
        torch.manual_seed(1)
        b, _, u, v = tasks(d)
        self.assertTrue(
            torch.equal(w, b)
            and torch.equal(x[:, :4], u[:, :4])
            and torch.equal(y[:, :4], v[:, :4])
            and not torch.equal(y, v)
        )

    def test_select(self):
        a = torch.randn(4, 8, 2)
        x = torch.randn(4, 5, 8)
        self.assertTrue((select(a, a, x, x @ (a * 1.25)) == 0.25).all())

    def test_full(self):
        a = torch.randn(84, 96, 24)
        q = dict(models(a, a, a, torch.randn(84, 4, 96), torch.randn(84, 4, 24)))
        torch.testing.assert_close(decode("dense_one", q["dense_one"]), a)
