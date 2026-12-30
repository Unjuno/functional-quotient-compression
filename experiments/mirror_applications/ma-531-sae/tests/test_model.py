from bench import *
import unittest


class Test(unittest.TestCase):
    a = torch.randn(8, 24)
    c = torch.randn(16, 8)

    def test_fold(self):
        torch.testing.assert_close(
            load(pack("folded", self.a, self.c)), load(pack("mirror", self.a, self.c))
        )

    def test_size(self):
        self.assertEqual(len(pack("mirror", self.a, self.c)), 1408)

    def test_loss(self):
        self.assertAlmostEqual(
            float(task_loss(torch.zeros(16, 4, 16))), np.log(16), places=5
        )
