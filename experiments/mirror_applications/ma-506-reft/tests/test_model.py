from bench import *
import unittest


class Test(unittest.TestCase):
    b = torch.linalg.qr(torch.randn(24, 8))[0]
    h = torch.randn(16, 24)

    def test_norm(self):
        torch.testing.assert_close(
            view("mirror", self.h, self.b, torch.randn(8, 8)).norm(dim=1),
            self.h.norm(dim=1),
            atol=1e-4,
            rtol=1e-4,
        )

    def test_identity(self):
        torch.testing.assert_close(
            view("free", self.h, self.b, torch.zeros(8, 8)), self.h
        )

    def test_logits(self):
        net = GPT(GPTConfig(**cfg)).eval()
        x = torch.ones((2, 8), dtype=torch.long)
        torch.testing.assert_close(
            net(x)[0][:, 0], logits(net, "base", hidden(net, x), None, None)
        )
