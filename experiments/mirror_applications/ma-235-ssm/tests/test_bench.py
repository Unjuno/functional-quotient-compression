import unittest
from bench import *


class Test(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(8)
        self.w = g.normal(size=(128, 128)).astype("f")
        self.a = g.normal(size=(32, 64)).astype("f")

    def check(self, ids):
        x = self.w[: len(ids)]
        ys = [
            load(export(m, self.w, self.a))(x, ids)
            for m in ("full", "scalar", "simd", "group", "numpy")
        ]
        for y in ys[1:]:
            np.testing.assert_allclose(ys[0], y, atol=3e-5)

    def test_repeat(self):
        self.check(np.full(17, 31, "u1"))

    def test_order(self):
        self.check(np.array([5, 0, 5, 2, 31], "u1"))

    def test_size(self):
        self.assertEqual(len(export("simd", self.w, self.a)), 73856)
