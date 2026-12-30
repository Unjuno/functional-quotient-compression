import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_empty(self):
        _, h = fire(
            torch.zeros(12, 2, 64), torch.eye(64), rand(64, 10), torch.ones(8, 12)
        )
        self.assertEqual(h.max(), 0)

    def test_gain(self):
        e = events(x[:20], False)
        w, v, t = rand(64, 64), rand(64, 10), torch.ones(8, 12)
        torch.testing.assert_close(fire(e, w, v, t), fire(e, w, v, t, True))

    def test_rank(self):
        a, b = rand(8, 1), rand(1, 12)
        torch.testing.assert_close(schedule("mirror", [a, b]), a * b)
