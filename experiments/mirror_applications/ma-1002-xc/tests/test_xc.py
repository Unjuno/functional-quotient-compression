import unittest
import xc as a
import numpy as np


class Test(unittest.TestCase):
    def test_offset(self):
        r = np.random.default_rng(1002)
        x = r.normal(size=(10, 2, 16))
        y = r.normal(size=(10, 2, 4))
        for m in a.modes:
            z = a.predict(a.pack(m, x, y), np.zeros((10, 2)), x)
            np.testing.assert_allclose(z[:, 0].mean(0), y[:, 0].mean(0), atol=1e-9)

    def test_rank(self):
        r = np.random.default_rng(1002)
        x = r.normal(size=(10, 2, 16))
        y = r.normal(size=(10, 2, 4))
        _, w = a.decode(a.pack("mirror", x, y))
        self.assertEqual(
            np.linalg.matrix_rank(w - w.mean(1, keepdims=True), tol=1e-9), 1
        )

    def test_force(self):
        r = 0.9
        h = 0.0001
        f = a.reference(r, "pbe")[1]
        self.assertAlmostEqual(
            f,
            (a.reference(r - h, "pbe")[0] - a.reference(r + h, "pbe")[0]) / (2 * h),
            delta=0.005,
        )
