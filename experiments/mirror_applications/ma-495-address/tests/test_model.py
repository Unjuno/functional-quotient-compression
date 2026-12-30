from bench import *
import unittest


class Test(unittest.TestCase):
    def test_distance(self):
        c = codes("mirror", 0)
        np.testing.assert_array_equal((c[:, None] != c).sum(2), 16 * (1 - np.eye(32)))

    def test_raw(self):
        c = codes("raw", 0)
        z = np.ones((32, 16))
        np.testing.assert_array_equal(
            decode(pack("raw", np.eye(16), z, c), z, c)[0], np.arange(32)
        )

    def test_seven(self):
        c = codes("mirror", 0)
        r = c.copy()
        r[:, :7] ^= 1
        z = np.ones((32, 16))
        np.testing.assert_array_equal(
            decode(pack("mirror", np.eye(16), z, c), z, r)[0], np.arange(32)
        )
