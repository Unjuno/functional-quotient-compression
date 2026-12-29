from bench import *
import unittest


class Test(unittest.TestCase):
    def test_single(self):
        x = np.random.default_rng(1).normal(size=(16, 64)).astype("f")
        np.testing.assert_equal(decode(*load(encode("raw", x))), x)

    def test_size(self):
        for n in [16, 32, 64, 128]:
            self.assertEqual(len(encode("mirror", np.ones((n, 64), "f"))), 5248)

    def test_collision(self):
        x = np.zeros((32, 64), "f")
        x[0] = 1
        y = decode(*load(encode("raw", x)))
        np.testing.assert_equal(abs(y[16]), 1)
        np.testing.assert_equal(y[1:16], 0)
