import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_knots(self):
        x = rand(34, 16)
        torch.testing.assert_close(
            code("mirror", x, torch.arange(0, 132, 4), None), x[:-1]
        )

    def test_linear(self):
        torch.testing.assert_close(
            interp(
                torch.tensor([[1.0], [3.0]]), torch.tensor([2]), torch.tensor([1, 3])
            ),
            torch.tensor([[2.0]]),
        )

    def test_output(self):
        self.assertEqual(net()(rand(2, 16)).shape, (2, 3, 24, 32))
