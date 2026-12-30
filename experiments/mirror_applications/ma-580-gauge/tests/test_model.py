import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.a, self.r, self.d = (
            torch.randn(16, 32),
            torch.randn(16, 4),
            torch.randn(32, 16),
        )

    def test_pack(self):
        rot = torch.sign(torch.randn(32)), torch.randn(16)
        a, r, g, bank = bench.load(
            bench.pack("mirror", self.a, self.r, torch.ones(4, 32), [self.d], [rot])
        )
        i, s = bench.quant(bench.rotation(*rot).T @ self.d, 4, 0)
        torch.testing.assert_close(i * s, bank[0][1])

    def test_fold(self):
        x, g = torch.randn(8, 32), torch.randn(32)
        torch.testing.assert_close((x * g) @ self.d, x @ (g[:, None] * self.d))

    def test_size(self):
        self.assertEqual(
            len(bench.pack("folded", self.a, self.r, None, [self.d] * 4, [None] * 4)),
            128 + 2304 + 4 * 321,
        )
