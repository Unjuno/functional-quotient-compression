import unittest
import cross as c
import torch as t


class Tests(unittest.TestCase):
    def test_norm(self):
        p = [t.randn(d) for d in c.shapes["mirror"]]
        t.testing.assert_close(
            c.bank("mirror", p).view(32, 8, 2).norm(dim=2),
            p[0].norm(dim=2).expand(32, 8),
        )

    def test_action(self):
        x = t.randn(32, 4, 4)
        self.assertTrue(t.equal(c.steer(x)[:, 1].view_as(x).rot90(-1, (1, 2)), x))

    def test_payload(self):
        for m, s in c.shapes.items():
            p = [t.randn(d) for d in s]
            b, n, q = c.reload(m, p)
            self.assertEqual(len(b), 96 + 4 * sum(a.numel() for a in p))
            self.assertTrue(t.equal(c.bank(n, q), c.bank(m, p)))
