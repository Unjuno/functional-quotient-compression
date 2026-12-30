import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_recovery(self):
        t = b.rand(24, 4) @ b.rand(4, 800)
        for m in ("separate", "mirror"):
            torch.testing.assert_close(
                b.decode(b.load(b.pack(*b.encode(t, m)))), t, atol=3e-5, rtol=1e-5
            )

    def test_radius(self):
        y, r, h = b.scan(torch.zeros(24, 800), b.rand(24, 5, 8), b.rand(32, 16))
        self.assertEqual(r, 0.5)
        self.assertEqual(h, 0)

    def test_causal(self):
        t = b.rand(24, 800)
        x = b.rand(24, 4, 8)
        w = b.rand(32, 16)
        torch.testing.assert_close(b.scan(t, x, w)[0][:, :2], b.scan(t, x[:, :2], w)[0])
