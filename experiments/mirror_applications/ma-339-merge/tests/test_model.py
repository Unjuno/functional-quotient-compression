from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        self.b = np.random.default_rng(123).normal(size=(32, 24)).astype("f")
        self.w = np.stack([np.roll(self.b, j, 0) for j in range(8)])

    def test_align(self):
        np.testing.assert_array_equal(align(self.b, self.w), np.stack([self.b] * 8))

    def test_permute(self):
        x = self.b[:, :16]
        np.testing.assert_allclose(
            forward(x, self.w), forward(x, align(self.b, self.w)), atol=1e-4
        )

    def test_reload(self):
        a = encode("mirror", self.w, self.b)
        self.assertEqual(len(a), 9408)
        np.testing.assert_allclose(decode(a), align(self.b, self.w), atol=1e-5)
