from bench import *
import unittest


class Test(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(nearest(np.ones((1, 16)), -np.ones(16), True)[1][0], -1)

    def test_merge(self):
        i = np.array([1, -2, 3])
        c = merge(np.array([[1.0], [-1.0], [3.0]]), i, True, [], 3)
        np.testing.assert_array_equal(i, [1, 1, 2])
        self.assertEqual(len(c), 2)

    def test_pack(self):
        self.assertEqual(
            len(pack("mirror", np.eye(16), np.eye(16), np.arange(16))), 2208
        )
