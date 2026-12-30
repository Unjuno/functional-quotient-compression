import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_sum(self):
        p = torch.randn(4, 32)
        torch.testing.assert_close(bench.correction("mirror", p, [0, 2]), p[0] + p[2])

    def test_mean(self):
        p = torch.randn(4, 32)
        torch.testing.assert_close(
            bench.correction("mean", p, [0, 2]), (p[0] + p[2]) / 2
        )

    def test_slice(self):
        n = bench.GPT(bench.GPTConfig(**bench.cfg)).eval()
        a, v = bench.load(bench.pack(n, "mirror", torch.zeros(4, 32), (1, 3)))
        x = torch.randint(24, (8, 2))
        torch.testing.assert_close(bench.hidden(n, x, [1, 3]), bench.hidden(a, x, []))
