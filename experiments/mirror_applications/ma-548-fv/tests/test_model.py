import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.net = bench.GPT(bench.GPTConfig(**bench.cfg)).eval()
        self.v = torch.randn(8, 24)
        self.s = torch.arange(8) % 4

    def test_sites(self):
        for m in ["full", "int8", "mirror"]:
            n, v, s = bench.load(bench.pack(self.net, m, self.v, self.s))
            torch.testing.assert_close(s, self.s)
            torch.testing.assert_close(n.state_dict(), self.net.state_dict())

    def test_off(self):
        x = torch.arange(8)
        c = x + 16
        torch.testing.assert_close(
            bench.forward(self.net, x, c, self.v * 0, self.s),
            self.net(torch.stack([c, x], 1))[0][:, 0],
        )

    def test_bytes(self):
        def size(m):
            return len(bench.pack(self.net, m, self.v, self.s))

        self.assertEqual(size("mirror") - size("off"), 194)
