import unittest, torch, bench


class Tests(unittest.TestCase):
    def test_select(self):
        y = torch.zeros(8, 1, 1)
        self.assertEqual(
            bench.select(torch.arange(8)[:, None, None], y, y).tolist(),
            [0] * 4 + [1] * 4,
        )

    def test_roundtrip(self):
        p = [torch.randn(12, 24), torch.randn(24, 12), torch.randn(8, 24)]
        s = torch.arange(8) % 2
        x = torch.randn(8, 4, 12)
        torch.testing.assert_close(
            bench.predict(x, p, s),
            bench.predict(x, *bench.load(bench.pack("mirror", p, s))),
        )

    def test_bytes(self):
        p = [torch.randn(12, 24), torch.randn(24, 12), torch.randn(8, 24)]
        self.assertEqual(
            len(bench.pack("mirror", p, torch.arange(8) % 2)), 129 + 4 * (576 + 128)
        )
