import unittest
import numpy as np
from quant import export, load, decode


class Test(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(7).integers(-8, 8, (4, 64, 64)).astype("f")

    def test_exact(self):
        for m in ("full", "joint", "delta", "mirror"):
            np.testing.assert_equal(self.w, decode(*load(export(m, self.w))))

    def test_size(self):
        self.assertEqual(len(export("full", self.w)), 8320)

    def test_shared(self):
        self.w[1:] = self.w[0]
        np.testing.assert_equal(self.w, decode(*load(export("rank1", self.w))))
