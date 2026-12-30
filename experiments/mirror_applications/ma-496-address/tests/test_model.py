from bench import *
import unittest


class Test(unittest.TestCase):
    def test_distance(self):
        a = walsh(64)
        np.testing.assert_array_equal((a[:, None] != a).sum(2), 32 * (1 - np.eye(16)))

    def test_separate(self):
        i = np.arange(16).reshape(4, 4)
        r = np.empty((0, 16), int)
        c = walsh(16)
        np.testing.assert_array_equal(
            decode(
                pack("separate", np.zeros((16, 8)), c, r),
                np.packbits(encode(c, r, i), axis=1),
            )[0],
            i,
        )

    def test_unbind(self):
        r = np.ones((4, 64), int)
        i = np.full((2, 4), 3)
        c = walsh(64)
        np.testing.assert_array_equal(
            decode(
                pack("mirror", np.zeros((16, 8)), c, r),
                np.packbits(encode(c, r, i), axis=1),
            )[0],
            i,
        )
