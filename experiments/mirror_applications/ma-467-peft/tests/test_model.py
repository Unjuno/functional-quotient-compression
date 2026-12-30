from bench import *
import unittest


class Test(unittest.TestCase):
    x = torch.randn(8, 16)

    def test_rank(self):
        a = torch.randn(16, 1)
        b = torch.randn(1, 3)
        torch.testing.assert_close(
            gate("mirror", self.x, [a, b]), gate("softmax", self.x, [a @ b])
        )

    def test_reduced(self):
        a = torch.randn(16, 3)
        torch.testing.assert_close(
            gate("reduced", self.x, [a[:, :2] - a[:, 2:]]), gate("softmax", self.x, [a])
        )

    def test_static(self):
        self.assertEqual(gate("static", self.x, [torch.zeros(1, 3)]).shape, (8, 3))
