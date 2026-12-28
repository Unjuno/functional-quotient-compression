import unittest
from lora import *


class Check(unittest.TestCase):
    def test_order(self):
        self.assertFalse(np.array_equal(maps()[1] @ maps()[4], maps()[4] @ maps()[1]))

    def test_recover(self):
        a = np.eye(4, 32)
        b = a.T
        y = teacher(np.random.default_rng(28), a, b)
        for m in ["mirror", "fused"]:
            np.testing.assert_allclose(
                decode(pack(m, np.eye(32), fit(m, a, b, y)))[1], y, atol=1e-7
            )

    def test_fused(self):
        self.assertEqual(len(np.unique(products(), axis=0)), 16)
