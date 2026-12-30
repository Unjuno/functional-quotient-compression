import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_exact(self):
        a, v, w, d, c, x = (
            b.rand(4, 64, 8),
            b.rand(4, 8, 64),
            b.rand(4, 12, 16),
            b.rand(4, 16, 8),
            b.rand(7, 12),
            b.rand(4, 7, 64),
        )
        y = b.evaluate(
            [a[:, None] * d[:, :, None, :], v[:, None].repeat(1, 16, 1, 1), w],
            c,
            x,
            "full",
        )
        torch.testing.assert_close(
            y, b.evaluate([a, v, w, d], c, x, "fused"), atol=1e-4, rtol=1e-5
        )

    def test_context(self):
        p = [b.rand(4, 64, 8), b.rand(4, 8, 64), b.rand(4, 12, 16), b.rand(4, 16, 8)]
        x = b.rand(4, 7, 64)
        self.assertEqual(b.evaluate(p, b.rand(7, 12), x, "top1").shape, x.shape)

    def test_roundtrip(self):
        w = b.rand(32, 12)
        torch.testing.assert_close(b.load(b.pack(w))[0], w)
