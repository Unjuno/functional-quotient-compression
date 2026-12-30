import unittest, torch, bench


class Tests(unittest.TestCase):
    def test_bytes(self):
        s = bench.mask(torch.randn(4, 16, 16), "mirror")
        z = torch.randn(4, 128)
        r = bench.cache(z, s)
        self.assertEqual(len(r), 4 * 264)
        torch.testing.assert_close(bench.restore(r), (z.half().float(), s))

    def test_fixed(self):
        z = torch.randn(4, 16, 8)
        torch.testing.assert_close(
            bench.restore(bench.cache(z, None))[0], z.half().float()
        )

    def test_sparse(self):
        x = torch.randn(4, 16, 16)
        s = bench.mask(x, "mirror")
        a, b = torch.randn(16, 12), torch.randn(12, 32)
        z = x @ a
        z[:, :, 4:] *= s[:, :, None]
        torch.testing.assert_close(
            bench.decode(bench.encode(x, [a, b], s), [a, b], s),
            z @ b,
            atol=1e-5,
            rtol=1e-5,
        )
