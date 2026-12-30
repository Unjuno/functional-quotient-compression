import unittest, torch, bench


class Tests(unittest.TestCase):
    def setUp(self):
        self.p = [
            torch.randn(*s) for s in [(4, 8), (8,), (8, 32), (32,), (8, 2), (2, 32)]
        ]
        self.h = torch.randn(32, 4)
        self.i = torch.arange(8)

    def test_reload(self):
        b = [torch.randn(16, 16) for _ in range(2)]
        _, args = bench.load(bench.pack("mirror", b, self.h, self.i, self.p))
        torch.testing.assert_close(args[1], self.p)
        torch.testing.assert_close(args[3], self.i)

    def test_shared(self):
        def f(m):
            return bench.generate(m, self.p, self.h, self.i)

        torch.testing.assert_close(f("small")[8:], f("mirror")[8:])

    def test_full(self):
        v = bench.generate("mirror", self.p, self.h, self.i)
        torch.testing.assert_close(v, bench.generate("full", [v], None, None))
