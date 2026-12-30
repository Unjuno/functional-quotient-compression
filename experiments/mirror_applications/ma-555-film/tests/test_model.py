import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.n = bench.GPT(bench.GPTConfig(**bench.cfg)).eval()
        self.x = torch.arange(8)

    def f(self, m, p):
        return bench.forward(self.n, self.x, self.x + 16, self.x, m, p)

    def test_identity(self):
        for m in ["cue", "full", "mirror", "shift", "adapter"]:
            torch.testing.assert_close(
                self.f(m, bench.init(m)),
                self.n(torch.stack([self.x + 16, self.x], 1))[0][:, 0],
            )

    def test_factor(self):
        a, b = bench.init("mirror")
        a.normal_()
        torch.testing.assert_close(self.f("mirror", [a, b]), self.f("full", [a @ b]))

    def test_payload(self):
        a, b = bench.init("mirror")
        n, m, p = bench.load(bench.pack(self.n, "mirror", [a, b]))
        torch.testing.assert_close(p, [a, b])
