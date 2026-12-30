from bench import *
import unittest


class Test(unittest.TestCase):
    v = np.random.default_rng(1).normal(size=(32, 32)).astype("f")

    def test_replace(self):
        torch.testing.assert_close(
            load(pack("replace", self.v, 1)), load(pack("mirror", self.v, 1))
        )

    def test_budget(self):
        self.assertEqual(
            len(pack("mirror", self.v, 1)) - len(pack("rank8", self.v, 1)), 4
        )

    def test_causal(self):
        net = GPT(GPTConfig(**cfg)).eval()
        x = torch.tensor([[20, 1], [20, 2]])
        h = first(net, x)
        torch.testing.assert_close(h[0, 0], h[1, 0])
