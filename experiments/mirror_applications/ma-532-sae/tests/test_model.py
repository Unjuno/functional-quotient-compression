import unittest, torch, bench


class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.a = torch.randn(8, 24)
        self.c = torch.eye(8).repeat(2, 1)

    def test_exact(self):
        for m in ["full", "folded", "vq"]:
            torch.testing.assert_close(
                bench.load(bench.pack(m, self.a, self.c)), self.c @ self.a
            )

    def test_size(self):
        for m, n in zip(
            ["mirror", "scalar8", "scalar2", "vq", "fold8"],
            [1000, 1032, 984, 1036, 520],
        ):
            self.assertEqual(len(bench.pack(m, self.a, self.c)), n)

    def test_levels(self):
        self.c[:, 0] = torch.arange(16) / 15
        torch.testing.assert_close(
            bench.load(bench.pack("mirror", self.a, self.c)), self.c @ self.a
        )
