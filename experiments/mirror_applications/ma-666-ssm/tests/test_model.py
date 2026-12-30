import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_order(self):
        p = b.encode(b.rand(32, 64), "mirror")
        torch.testing.assert_close(
            b.generate(p, "late"), b.generate(p, "mirror"), atol=2e-5, rtol=1e-5
        )

    def test_causal(self):
        x = torch.zeros(1, 1, 8)
        x[..., 7] = 1
        self.assertLess(b.conv(x, torch.ones(1, 8))[..., :7].abs().max(), 1e-6)

    def test_size(self):
        self.assertEqual(len(b.pack(*b.encode(b.rand(32, 64), "mirror"))), 1664)
