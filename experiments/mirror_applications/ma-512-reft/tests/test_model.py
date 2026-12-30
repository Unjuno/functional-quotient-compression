from bench import *
import unittest


class Test(unittest.TestCase):
    d = torch.randn(8, 4, 24)

    def test_rank(self):
        self.assertEqual(
            torch.linalg.matrix_rank(
                load(pack("mirror", codes("mirror", self.d))).flatten(0, 1)
            ),
            8,
        )

    def test_tied(self):
        torch.testing.assert_close(
            load(pack("tied", codes("tied", self.d)))[:, 0], self.d.mean(1)
        )

    def test_forward(self):
        net = GPT(GPTConfig(**cfg)).eval()
        x = torch.ones((2, 8), dtype=torch.long)
        torch.testing.assert_close(
            forward(net, x)[0][0], net(x)[0][:, 0].log_softmax(1)
        )
