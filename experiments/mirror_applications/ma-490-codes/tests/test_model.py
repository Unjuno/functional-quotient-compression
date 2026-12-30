from bench import *
import unittest


class Test(unittest.TestCase):
    def pred(self, m, s=False):
        return decode(
            pack(
                m, [], [np.eye(2), np.eye(2)[::-1], np.array([[0, 1]]), np.ones((1, 2))]
            ),
            np.eye(2),
            s,
        )

    def test_order(self):
        self.assertFalse(np.array_equal(self.pred("mirror"), self.pred("mirror", True)))

    def test_sum(self):
        np.testing.assert_array_equal(self.pred("add"), self.pred("add", True))

    def test_volume(self):
        self.assertAlmostEqual(np.linalg.det(self.pred("mirror"))[0], 1)
