import unittest, torch, bench


class Tests(unittest.TestCase):
    def setUp(self):
        self.d = torch.randn(8, 8, 8)
        self.a, self.b = bench.pairs()

    def f(self, m):
        return bench.execute(
            torch.eye(8), self.a, self.b, *bench.load(bench.pack(m, self.d))
        )

    def test_sum(self):
        torch.testing.assert_close(
            self.f("mirror"), self.f("delta"), atol=1e-5, rtol=1e-5
        )

    def test_product(self):
        torch.testing.assert_close(
            self.f("product"), self.f("sequential"), atol=2e-5, rtol=2e-5
        )

    def test_pairs(self):
        self.assertEqual(len(self.a), 56)
