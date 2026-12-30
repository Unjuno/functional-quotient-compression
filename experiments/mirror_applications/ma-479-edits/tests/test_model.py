from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        self.p = [np.eye(2), np.eye(2), np.zeros(2), np.eye(2), np.eye(2)]

    def test_reset(self):
        change("mirror", self.p, 0, 1)
        change("mirror", self.p, 0, 0)
        np.testing.assert_array_equal(matrix("mirror", self.p), np.eye(2))

    def test_partial(self):
        change("mirror", self.p, 1, 1)
        np.testing.assert_array_equal(matrix("mirror", self.p), np.diag([1, 2]))

    def test_snapshot(self):
        change("snapshot", self.p, 1, 1)
        change("snapshot", self.p, 1, 0)
        np.testing.assert_array_equal(self.p[0], np.eye(2))
