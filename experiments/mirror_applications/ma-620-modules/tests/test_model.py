import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c = (
            torch.randn(16, 8),
            torch.randn(8, 16),
            torch.randn(1024, 8),
        )

    def read(self, m, n):
        return bench.load(bench.pack(m, self.a, self.b, self.c, n, 7))[2]()

    def test_inverse(self):
        for m in ["mirror", "map", "hadamard"]:
            torch.testing.assert_close(self.read(m, 1), self.c)

    def test_energy(self):
        torch.testing.assert_close(
            (self.read("mirror", 2) - self.c).square().sum(), self.c.square().sum()
        )

    def test_half(self):
        torch.testing.assert_close(self.read("half", 2), self.c.half().float())
