import unittest
import numpy as np
from quant import rotate, decode, export, load, apply


class Test(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(1).normal(size=(4, 64, 64)).astype("f")

    def d(self, m):
        return decode(*load(export(m, self.w)))

    def test_size(self):
        self.assertEqual(len(export("mirror", self.w)), 2944)

    def test_norm(self):
        np.testing.assert_allclose(
            np.linalg.norm(self.w),
            np.linalg.norm(rotate(self.w, np.ones((4, 32)))),
            rtol=1e-6,
        )

    def test_act(self):
        x = self.w[0]
        np.testing.assert_allclose(
            apply(x, self.d("activation")), x @ self.d("mirror"), atol=2e-5
        )
