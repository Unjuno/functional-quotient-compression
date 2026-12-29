from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.w = (rng.normal(size=(16, 4)) @ rng.normal(size=(4, 64))).astype("f")
        self.r = np.eye(16, dtype="f")

    def test_size(self):
        self.assertEqual(len(encode("mirror", self.w, self.r)), 2688)

    def test_mix(self):
        y, q = forward(self.r, *load(encode("mirror", self.w, self.r)))
        np.testing.assert_allclose(y, q @ self.w, atol=1e-5)

    def test_hard(self):
        y, q = forward(self.r, *load(encode("hard", self.w, self.r)))
        np.testing.assert_array_equal(q, self.r)
