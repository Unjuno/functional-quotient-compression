import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.n = bench.GPT(bench.GPTConfig(**bench.cfg)).eval()

    def test_oracle(self):
        x = torch.arange(8)
        z = bench.predict(self.n, x, x, bench.generate(self.n, "oracle", []))
        torch.testing.assert_close(z, self.n(torch.stack([16 + x, x], 1))[0][:, 0])

    def test_factor(self):
        p = bench.init("mirror")
        torch.testing.assert_close(
            bench.generate(self.n, "mirror", p), torch.einsum("ir,jr,kr,rd->ijkd", *p)
        )

    def test_reload(self):
        p = bench.init("mlp")
        n, m, u = bench.load(bench.pack(self.n, "mlp", p))
        torch.testing.assert_close(p, u)
