import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.p = bench.init("mirror")
        self.x = torch.randn(8, 16, 12)

    def test_prefix(self):
        y = bench.forward("mirror", self.p, self.x, False)
        self.p[3].zero_()
        torch.testing.assert_close(y, bench.forward("mirror", self.p, self.x, True))

    def test_private(self):
        y = bench.forward("mirror", self.p, self.x, True)
        self.p[2][0].zero_()
        torch.testing.assert_close(
            y[1:], bench.forward("mirror", self.p, self.x, True)[1:]
        )

    def test_reload(self):
        for m in ["nested", "gain", "wide", "mirror", "private", "one"]:
            p = bench.init(m)
            torch.testing.assert_close(p, bench.load(bench.pack(m, p))[1])
