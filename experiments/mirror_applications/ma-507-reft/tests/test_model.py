from bench import *
import unittest


class Test(unittest.TestCase):
    def test_identity(self):
        x = torch.randn(4, 16, 8)
        torch.testing.assert_close(rotate(x, torch.zeros(4, 3, 4)), x)

    def test_full(self):
        x = torch.randn(4, 16, 24)
        torch.testing.assert_close(
            rotate(x, torch.randn(4, 3, 12)).norm(dim=2), x.norm(dim=2)
        )

    def test_view(self):
        h = torch.randn(16, 24)
        b = torch.linalg.qr(torch.randn(24, 8))[0]
        torch.testing.assert_close(
            view("mirror", h, b, torch.randn(4, 3, 4)).norm(dim=2),
            h.norm(dim=1).expand(4, -1),
        )
