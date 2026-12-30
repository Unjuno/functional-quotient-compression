import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_identity(self):
        s = torch.linspace(-1, 1, 4)
        torch.testing.assert_close(b.coeff(s, s, "mirror"), torch.eye(4))

    def test_extrapolate(self):
        t = torch.tensor([1.5])
        s = torch.linspace(-1, 1, 4)
        torch.testing.assert_close(b.coeff(t, s, "mirror") @ s**3, t**3)

    def test_affine(self):
        t = b.rand(4)
        s = torch.linspace(-1, 1, 4)
        torch.testing.assert_close(b.coeff(t, s, "affine") @ s, t)
