import unittest
import policy as p
import torch as t


class Test(unittest.TestCase):
    def test_reflect(self):
        a = t.randn(64)
        w = t.randn(2)
        x = t.randn(64, 9, 2)
        u = p.axis(a)
        r = 2 * u[:, :, None] * u[:, None, :] - t.eye(2)
        t.testing.assert_close(p.predict(x, a, w), ((x + x @ r) / 2) @ w)

    def test_codes(self):
        a = t.tensor([-0.8, -0.2, 0.2, 0.8]).repeat(16)
        w = t.randn(2)
        for m in p.modes:
            b = p.pack(m, a, w)
            r, v = p.decode(b)
            self.assertTrue(t.equal(v, w))
            self.assertEqual(r.shape, a.shape)
            if m in ["mirror", "native", "oracle"]:
                t.testing.assert_close(r, a)
            if m in ["mirror", "four"]:
                self.assertEqual(len(b), 72)

    def test_uniform(self):
        for m, n in [("two", 4), ("four", 16), ("byte", 256)]:
            a = t.linspace(-1.56, 1.56, 64)
            r, _ = p.decode(p.pack(m, a, t.ones(2)))
            self.assertLess(float((a - r).abs().max()), t.pi / 2 / n + 1e-6)
