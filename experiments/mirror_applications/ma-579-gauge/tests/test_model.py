import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_gauge(self):
        r = bench.rotation(torch.sign(torch.randn(32)), torch.randn(16))
        x, w = torch.randn(9, 32), torch.randn(32, 16)
        torch.testing.assert_close(x @ r @ (r.T @ w), x @ w, atol=1e-5, rtol=1e-5)

    def test_pack(self):
        a, d = torch.randn(16, 32), torch.randn(32, 16)
        _, bank = bench.load(
            bench.pack("identity", a, d, None, torch.empty(0), bench.bits)
        )
        for b in bench.bits:
            i, s = bench.quant(d, b, 0)
            torch.testing.assert_close(bank[b][1], i * s)

    def test_scalar(self):
        a, d = torch.randn(16, 32), torch.randn(32, 16)
        raw = bench.pack("tiny", a, d, torch.ones(32), torch.full((4,), 0.2), [4])
        self.assertEqual(len(raw), 2504)
        torch.testing.assert_close(
            bench.load(raw)[1][4][0],
            bench.rotation(torch.ones(32), torch.full((16,), 0.2)),
        )
