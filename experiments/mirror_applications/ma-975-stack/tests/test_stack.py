import unittest
import torch as t
import stack as s


class Test(unittest.TestCase):
    def test_energy(self):
        x = t.randn(5, 8, 8)
        z = s.scores(x, t.randn(2, 8, 8), t.randn(16, 64))
        t.testing.assert_close(z.exp().sum(-1), x.square().sum((1, 2)).expand(16, 5))

    def test_byte(self):
        p = t.randn(16, 64)
        for m, n in [("four", 16), ("byte", 256)]:
            f, q = s.decode(s.pack(m, t.zeros(2, 8, 8), p))
            self.assertLessEqual(
                float(t.exp(1j * (p - q)).angle().abs().max()), t.pi / n + 1e-6
            )

    def test_native(self):
        p = t.randn(16, 64)
        self.assertTrue(t.equal(s.decode(s.pack("native", t.zeros(2, 8, 8), p))[1], p))
