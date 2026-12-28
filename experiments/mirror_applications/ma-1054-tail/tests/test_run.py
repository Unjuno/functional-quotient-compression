import unittest
from run import np, fit, loss, u


class Check(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(loss(1, np.ones(99)).sum(), 0)

    def test_split(self):
        a = np.ones((12, 1))
        p = fit((a, a, a, a * (u - 0.5)))
        np.testing.assert_equal(p["split"], p["mirror"])

    def test_order(self):
        self.assertTrue((np.diff(u) > 0).all())
