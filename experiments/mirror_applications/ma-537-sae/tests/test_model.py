import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.a = torch.randn(24, 12)
        self.x = torch.randn(8, 12)

    def test_reload(self):
        for m in bench.mac:
            p = bench.init(m, self.a)
            torch.testing.assert_close(p, bench.load(bench.pack(m, p))[1])

    def test_sparse(self):
        for m in bench.mac:
            z = bench.route(m, bench.init(m, self.a), self.x)
            self.assertTrue((z >= 0).all() and (z.count_nonzero(1) <= 3).all())

    def test_init(self):
        def f(m):
            return bench.route(m, bench.init(m, self.a), self.x)

        torch.testing.assert_close(f("mirror"), f("untied"))
