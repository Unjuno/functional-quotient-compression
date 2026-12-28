import unittest
import latent as l
import torch as t


class Tests(unittest.TestCase):
    def test_even(self):
        x = t.randn(8, 12, 8)
        r = x.clone()
        r[:, :, 0] *= -1
        p = l.init("even")
        self.assertTrue(t.equal(l.model("even", p, x)[0], l.model("even", p, r)[0]))

    def test_ece(self):
        self.assertEqual(float(l.ece(t.tensor([0.0, 1.0]), t.tensor([0.0, 1.0]))), 0)

    def test_payload(self):
        for m in l.modes:
            p = l.init(m)
            b, n, q = l.pack(m, p)
            self.assertEqual(len(b), 64 + 4 * sum(v.numel() for v in p))
            self.assertEqual(n, m)
            for a, c in zip(p, q):
                self.assertTrue(t.equal(a, c))
