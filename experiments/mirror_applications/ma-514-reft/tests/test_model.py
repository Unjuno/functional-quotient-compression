from bench import *
import unittest


class Test(unittest.TestCase):
    p = [torch.randn(n, 24) for n in (24, 24, 8)]

    def test_compact(self):
        for a in subset(self.p, slice(6)):
            self.assertEqual(a.untyped_storage().nbytes(), a.numel() * 4)

    def test_zero(self):
        net = GPT(GPTConfig(**cfg)).eval()
        x = torch.ones((3, 8), dtype=torch.long)
        torch.testing.assert_close(
            pred(net, hidden(net, x), self.p[:2] + [torch.zeros(8, 24)])[0],
            net(x)[0][:, 0],
        )

    def test_atoms(self):
        self.assertEqual(subset(self.p, torch.arange(6))[2].shape, (8, 6))
