import unittest, torch, bench


class Tests(unittest.TestCase):
    def test_slice(self):
        p = bench.init(24)
        i = torch.arange(0, 24, 3)
        z = torch.randn(4, 16, 8)
        torch.testing.assert_close(
            bench.decode(z, bench.prune(p, i)), (z @ p[1]).relu()[:, :, i] @ p[2][i]
        )

    def test_bytes(self):
        w = torch.randn(16, 32)
        self.assertEqual(
            len(bench.pack(bench.init(24), w)) - len(bench.pack(bench.init(8), w)), 2560
        )

    def test_cache(self):
        z = torch.randn(8, 1, 16, 8)
        torch.testing.assert_close(bench.restore(bench.cache(z)), z.half().float())
