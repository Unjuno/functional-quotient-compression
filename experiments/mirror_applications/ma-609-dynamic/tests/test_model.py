import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(10, 16)
        self.w = torch.randn(4, 16, 16)

    def test_drop(self):
        p = bench.init("drop")
        z = bench.forward(self.x, self.w, p, 1)
        p[1][:3].zero_()
        torch.testing.assert_close(z, bench.forward(self.x, self.w, p, 1))

    def test_identity(self):
        p = bench.init("mirror")
        torch.testing.assert_close(
            bench.forward(self.x, self.w, p, 3), bench.forward(self.x, self.w, p[:2], 3)
        )

    def test_reload(self):
        p = bench.init("mirror")
        torch.testing.assert_close(bench.load(bench.pack(self.w, p)), (self.w, p))
