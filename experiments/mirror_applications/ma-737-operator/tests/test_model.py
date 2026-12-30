import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_knots(self):
        z = b.rand(9, 3)
        torch.testing.assert_close(b.interp(z, b.grid, "mirror"), z)

    def test_heat(self):
        t = torch.tensor([0.12, 0.21])
        torch.testing.assert_close(
            b.interp(b.response(b.grid, "aligned"), t, "log"), b.response(t, "aligned")
        )

    def test_hidden(self):
        self.assertTrue(
            torch.cdist(
                torch.linspace(0.0225, 0.0975, 16)[:, None], b.grid[:, None]
            ).min()
            > 0.001
        )
