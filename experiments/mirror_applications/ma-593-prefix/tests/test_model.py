import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.net = bench.GPT(bench.GPTConfig(**bench.cfg))
        self.v = torch.randn(8, 24)

    def test_inverse(self):
        for m in ["mirror", "map", "hadamard"]:
            n, f = bench.load(bench.pack(self.net, m, self.v, 8, 7))
            torch.testing.assert_close(f(), self.v)

    def test_size(self):
        def size(m):
            return len(bench.pack(self.net, m, self.v, 4, 7))

        self.assertEqual(size("mirror"), size("svd"))

    def test_interference(self):
        v = self.v.clone()
        v[4:] = 0
        _, f = bench.load(bench.pack(self.net, "mirror", v, 4, 7))
        torch.testing.assert_close(f()[:4], v[:4])
