import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.f = torch.stack([bench.unit(torch.randn(32, 12)) for _ in range(2)])

    def test_exact(self):
        k = bench.expand(self.f)
        torch.testing.assert_close(bench.route("mirror", self.f, k), torch.arange(1024))

    def test_centroid(self):
        torch.testing.assert_close(bench.factor(bench.expand(self.f)), self.f)

    def test_route(self):
        q = torch.randn(64, 24)
        torch.testing.assert_close(
            bench.route("mirror", self.f, q),
            bench.route("flat", bench.expand(self.f), q),
        )
