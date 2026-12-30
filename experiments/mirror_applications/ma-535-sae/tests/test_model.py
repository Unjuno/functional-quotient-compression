import unittest, torch, bench


class Tests(unittest.TestCase):
    def test_split(self):
        a, b = bench.split()
        self.assertEqual(
            (len(a), len(b), len(torch.cat((a, b)).unique(dim=0))), (108, 36, 144)
        )

    def test_sparse(self):
        ids = bench.split()[1]
        z = bench.features(
            torch.randn(36, 8, 12),
            ids,
            [torch.randn(4, 12, 12), torch.randn(12, 24), None],
        )
        self.assertLessEqual(z.count_nonzero(2).max(), 4)

    def test_intervention(self):
        z = torch.randn(2, 5, 24)
        d = torch.randn(24, 12)
        c = torch.randn(2, 24)
        torch.testing.assert_close(
            bench.delta(z, d, c),
            (z * (1 + c[:, None])) @ d - z @ d,
            atol=1e-5,
            rtol=1e-5,
        )
