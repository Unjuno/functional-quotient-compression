import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_failure(self):
        p = bench.init("none")
        p[2] *= -2
        self.assertEqual(bench.solve("none", p, 0)[3], 100)

    def test_contraction(self):
        p = bench.init("mirror")
        p[2].zero_()
        a = bench.solve("mirror", p, 0)
        self.assertEqual(a[3], 2)
        torch.testing.assert_close(a[1], bench.solve("mirror", p, 2)[1])

    def test_reload(self):
        for m in ["none", "mirror", "persistent", "fullinit", "mlp", "independent"]:
            p = bench.init(m)
            torch.testing.assert_close(p, bench.load(bench.pack(m, p))[1])
