from bench import *
import unittest


class Test(unittest.TestCase):
    def test_bits(self):
        for n in [4, 5]:
            i = np.arange(2**n)
            np.testing.assert_array_equal(ids(bits(i, n), n), i)

    def test_sign(self):
        y = np.eye(16, 64)
        y = np.vstack([y, -y])
        c, i = cluster(y, 16, True)
        np.testing.assert_array_equal(c[i % 16] * np.where(i[:, None] >= 16, -1, 1), y)

    def test_pca(self):
        y = np.ones((512, 64))
        np.testing.assert_array_equal(decode(pack("pca4", np.eye(8), y))[1], y)
