from bench import *
import unittest


class Test(unittest.TestCase):
    w = np.ones((16, 8, 8))
    p = np.arange(16)[None]

    def test_pack(self):
        np.testing.assert_array_equal(
            decode(pack("packed", self.w, self.p, 1))[1], self.p
        )

    def test_seed(self):
        np.testing.assert_array_equal(basis(2, 8, 32), basis(2, 8, 32))

    def test_single(self):
        np.testing.assert_array_equal(
            decode(pack("large", self.w, self.p.T, 2))[1], self.p.T
        )
