from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            len(pack("mirror", [], [np.zeros((32, 4)), np.zeros((4, 48))])), 1408
        )

    def test_pair(self):
        x = np.arange(64).reshape(4, 16)
        np.testing.assert_equal(swap(swap(x)), x)

    def test_fit(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(32, 64, 16)).astype("f")
        y = forward(x, "pair", [], [rng.normal(size=(32, 48)).astype("f")])
        np.testing.assert_allclose(
            forward(x, "pair", [], fit("pair", x, y)), y, atol=1e-5
        )
