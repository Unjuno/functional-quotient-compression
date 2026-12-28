import unittest
from prune import Bank, choice, t


class Check(unittest.TestCase):
    def test_optimum(self):
        cost = t.ones(9, 9)
        cost[t.arange(9), t.arange(9) % 3 + 5] = 0
        ids, d = choice(cost, False)
        self.assertEqual(ids.tolist(), [5, 6, 7])
        self.assertEqual(d.tolist(), [0, 1, 2] * 3)

    def test_fixed(self):
        ids, d = choice(t.randn(9, 9), True)
        self.assertEqual(ids.tolist(), [0, 1, 2])

    def test_row(self):
        self.assertEqual(Bank("row", 1).dispatch.tolist(), [0] * 3 + [1] * 3 + [2] * 3)
