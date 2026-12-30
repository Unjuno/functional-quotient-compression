import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.n = bench.Net("native").eval()
        self.v = torch.randn(8, 24)

    def test_path(self):
        x = torch.arange(16)
        torch.testing.assert_close(
            bench.finish(self.n, x, bench.heads(self.n, x, x % 8)), self.n(x, x % 8, x)
        )

    def test_reload(self):
        m, n, v = bench.load(bench.pack("full", self.n, self.v))
        torch.testing.assert_close(n.state_dict(), self.n.state_dict())
        torch.testing.assert_close(v, self.v)

    def test_bytes(self):
        def size(m):
            return len(bench.pack(m, self.n, self.v))

        self.assertEqual(size("int8") - size("mirror"), 32)
