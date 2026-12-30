import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_cov(self):
        h, y = torch.randn(5, 8, 4), torch.randn(5, 8, 1)
        z = bench.code("mirror", h, y)
        self.assertEqual(z.shape[-1], 14)
        torch.testing.assert_close(
            bench.unpack("mirror", z, 4), bench.posterior(h, y), atol=1e-5, rtol=1e-5
        )

    def test_prior(self):
        u, s = bench.posterior(torch.zeros(1, 8, 4), torch.zeros(1, 8, 1))
        torch.testing.assert_close(s[0], torch.eye(4))

    def test_reload(self):
        n = bench.cnp()
        d, z = bench.load(*bench.pack("cnp", n, torch.randn(2, 32)))
        torch.testing.assert_close(n[1].state_dict(), d.state_dict())
