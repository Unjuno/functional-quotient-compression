import unittest
from lora import *


class Check(unittest.TestCase):
    def test_simplex(self):
        p = project(np.random.default_rng(26).normal(size=(8, 8)))
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertGreaterEqual(p.min(), 0)

    def test_recover(self):
        a = np.eye(4, 32)
        b = a.T
        y = teacher(np.random.default_rng(26), a, b)
        for m in ["simplex", "mirror", "affine"]:
            np.testing.assert_allclose(
                decode(pack(m, np.eye(32), fit(m, a, b, y)))[1], y, atol=2e-7
            )

    def test_maps(self):
        self.assertEqual(np.linalg.matrix_rank(maps().reshape(8, -1)), 8)
