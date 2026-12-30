import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_inverse(self):
        x = b.rand(64, 8, 64)
        w = b.rand(32, 32)
        torch.testing.assert_close(b.chart(b.chart(x, w), w, -1), x)

    def test_full(self):
        x = b.rand(64, 8, 64)
        w = b.rand(32, 32)
        d = b.rand(64, 64)
        y = b.steer(x, w, d)
        torch.testing.assert_close(
            b.unpack(b.encode(w, None, x, y, "full"), "full")[1], d
        )

    def test_zero(self):
        x = b.rand(64, 8, 64)
        w = b.rand(32, 32)
        self.assertEqual(
            b.unpack(b.encode(w, b.rand(4, 64), x, x, "zero"), "zero")[1].norm(), 0
        )
