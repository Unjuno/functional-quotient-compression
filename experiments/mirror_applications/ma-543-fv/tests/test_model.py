import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_history(self):
        a = b = None
        e = torch.randn(8, 24)
        for c in torch.randint(8, (64, 4)):
            a, v = bench.step("context", a, c, c, e)
            b, w = bench.step("mirror", b, c, c, e)
            torch.testing.assert_close(v, w)

    def test_reload(self):
        net = bench.GPT(bench.GPTConfig(**bench.cfg))
        torch.testing.assert_close(
            net.state_dict(), bench.load(bench.pack(net, "mirror")).state_dict()
        )

    def test_lm(self):
        net = bench.GPT(bench.GPTConfig(**bench.cfg))
        x = torch.tensor([[16, 3]])
        torch.testing.assert_close(
            net(x)[0][:, 0], bench.logits(net, net.transformer.wte(x[:, 0]), x[:, 1])
        )
