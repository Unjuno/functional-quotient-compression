from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(len(pack("mirror", t.zeros(5))), 148)

    def test_exit(self):
        x = t.tensor([[9.0, -20.0, 0.0, 0.0], [0.1, 0.1, 0.1, -1.0]])
        y, d, _ = forward(x, "raw", None, 0.85)
        self.assertEqual(y.tolist(), [1, -1])
        self.assertEqual(d.tolist(), [1, 4])

    def test_ece(self):
        self.assertEqual(ece(t.tensor([0.5, 0.5]), t.tensor([0, 1])), 0)
