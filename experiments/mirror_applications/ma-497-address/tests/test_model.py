from bench import *
import unittest


class Test(unittest.TestCase):
    c = walsh(16)
    path = np.zeros((16, 8), int)

    def test_clean(self):
        _, i, _ = score(
            pack("mirror", self.c, self.path, 0.1),
            np.packbits(self.c, axis=1),
            self.path,
        )
        np.testing.assert_array_equal(i, np.arange(16))

    def test_posterior(self):
        lp, i, a = score(
            pack("posterior", self.c, self.path, 0.1),
            np.packbits(self.c, axis=1),
            self.path,
        )
        np.testing.assert_allclose(a.sum(1), 1)
        np.testing.assert_allclose(lp, 8 * np.log(0.98))

    def test_size(self):
        self.assertEqual(len(pack("mirror", self.c, self.path, 0.1)), 176)
