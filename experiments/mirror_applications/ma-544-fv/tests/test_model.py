import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_changes(self):
        for k in (2, 6):
            base, t, i = bench.build(1, k)
            self.assertTrue(((base.repeat(4, 1) != t).sum(1) == k).all())

    def test_reload(self):
        n = bench.Net("native")
        i = bench.build(2, 2)[2]
        p = [torch.randn(32, 2, 2), torch.randn(2, 24)]
        a, m, b, j = bench.load(bench.pack(n, "mirror", p, i))
        torch.testing.assert_close(p, b)
        torch.testing.assert_close(i, j)

    def test_lookup(self):
        _, t, i = bench.build(3, 2)
        x = torch.arange(16)
        a = x + 1
        torch.testing.assert_close(
            bench.replay((None, "lookup", [t], i), x, a, x), t[x, t[a, x]]
        )
