import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_exact(self):
        x = torch.randn(8, 16)
        v = torch.randn(8, 24)
        torch.testing.assert_close(bench.predict(x, [torch.randn(16, 24), x, v]), v)

    def test_retired(self):
        w = torch.randn(16, 24)
        torch.testing.assert_close(bench.load(bench.pack(w)), [w])

    def test_stats(self):
        x = torch.randn(64, 16)
        a, b = x.chunk(2)
        torch.testing.assert_close(x.T @ x, a.T @ a + b.T @ b, atol=1e-4, rtol=1e-5)
