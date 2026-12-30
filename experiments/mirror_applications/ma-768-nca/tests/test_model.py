import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_joint(self):
        g = b.rand(128, 16)
        d = torch.linalg.qr(b.rand(128, 16)).Q.T
        torch.testing.assert_close(
            b.decode(b.load(b.encode(g, d, "solve")), "solve"), g, atol=3e-5, rtol=1e-5
        )

    def test_fixed(self):
        g = b.rand(4, 16)
        x = g.tanh()[:, None, None].expand(4, 8, 8, 16)
        torch.testing.assert_close(b.evolve(x, g), x)

    def test_sign(self):
        torch.testing.assert_close(b.signs(4).square(), torch.ones(4, 128))
