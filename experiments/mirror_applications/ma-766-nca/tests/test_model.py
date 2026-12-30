import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_mask(self):
        y, m = b.data(2)
        z = b.rollout([b.rand(8, 24) * 0.1], y, m)
        torch.testing.assert_close(z[-1][~m], y[~m])

    def test_order(self):
        y, m = b.data(2)
        w = b.rand(8, 24)
        z = b.rollout([w], y, m)
        v = (b.features(y.masked_fill(m, 0)) * w[:, None, None, None]).sum(-1)
        torch.testing.assert_close(z[0][m], 0.5 * v[m])

    def test_width(self):
        self.assertEqual(b.data(1)[1][0].sum(), 48)
