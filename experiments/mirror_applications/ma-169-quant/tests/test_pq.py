import unittest
import numpy as np
from quant import export, load, decode


class Test(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(2).normal(size=(4, 64, 64)).astype("f")

    def d(self, m):
        return decode(*load(export(m, self.w)))

    def test_bytes(self):
        for m in ("offset", "mirror"):
            self.assertEqual(len(export(m, self.w)), 1792)

    def test_refit(self):
        self.assertLess(
            np.linalg.norm(self.d("refit") - self.w),
            np.linalg.norm(self.d("mirror") - self.w),
        )

    def test_shared(self):
        self.w[1:] = self.w[0]
        np.testing.assert_equal(self.d("full"), self.d("tied"))
