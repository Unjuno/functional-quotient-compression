import unittest, torch, bench


class Tests(unittest.TestCase):
    def test_cache(self):
        for t in [1, 4]:
            z = torch.randn(3, t, 16, 8)
            raw = bench.cache(z)
            self.assertEqual(len(raw), 3 * (8 + 256 * t))
            torch.testing.assert_close(bench.restore(raw), z.half().float())

    def test_identity(self):
        p = bench.init("mirror")
        x = torch.randn(5, 16, 16)
        q, w = torch.randn(5, 16), torch.randn(16, 32)
        z = bench.encode(x, p)
        torch.testing.assert_close(
            bench.predict(z, p, q, w), bench.predict(z, p[:2], q, w)
        )

    def test_model(self):
        p = bench.init("adapter")
        w = torch.randn(16, 32)
        torch.testing.assert_close(bench.load(bench.pack(p, w)), (p, w))
