import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_inverse(self):
        w = torch.linalg.qr(b.rand(2, 8, 4, 4)).Q
        x = b.rand(16, 32)
        torch.testing.assert_close(b.gs(b.gs(x, w), w, True), x)

    def test_switch(self):
        p = [
            b.rand(16, 32),
            b.rand(16, 32),
            torch.linalg.qr(b.rand(2, 8, 2, 2, 8, 4, 4)).Q,
        ]
        q = b.rand(8, 4, 32)
        torch.testing.assert_close(b.read(p, q, "mirror"), b.read(p, q, "full"))

    def test_immutable(self):
        p = [
            b.rand(16, 32),
            b.rand(16, 32),
            torch.linalg.qr(b.rand(2, 8, 2, 2, 8, 4, 4)).Q,
        ]
        k = p[0].clone()
        b.read(p, b.rand(8, 4, 32), "mirror")
        torch.testing.assert_close(k, p[0])
