import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_batch(self):
        w = b.rand(1, 742)
        torch.testing.assert_close(
            b.expand([w, torch.ones(5, 86)], "batch"), w.expand(5, -1)
        )

    def test_draw(self):
        p = [b.rand(1, 742), b.rand(3, 742), b.rand(742)]
        self.assertTrue(torch.equal(b.expand(p, "swag"), b.expand(p, "swag")))

    def test_split(self):
        x, y = b.data(730000, "aligned")
        z, t = b.data(730000, "stress")
        torch.testing.assert_close(y[:-1024], t[:-1024])
        torch.testing.assert_close(x[-1024:] * 2, z[-1024:])
