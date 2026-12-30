import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_budget(self):
        y, r, _, _ = bench.runnet(
            torch.randn(4, 16, 24), torch.randn(6, 24, 24), torch.randn(6, 24)
        )
        self.assertTrue((r.sum(-1) == 8).all())

    def test_hhi(self):
        self.assertEqual(
            bench.concentration(torch.zeros(6, 2, 16, dtype=torch.long)), 1.0
        )

    def test_size(self):
        self.assertEqual(
            len(bench.pack("mirror", torch.zeros(6, 24, 24), bench.init("mirror"))),
            128 + 4 * (3456 + 84),
        )
