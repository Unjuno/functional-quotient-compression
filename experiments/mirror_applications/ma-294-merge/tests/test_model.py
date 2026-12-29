from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_sign(self):
        x = np.array([[[4, 2, 0, 0], [-3, 2, 0, 0], [2, 2, 0, 0]]], "f")
        np.testing.assert_equal(ties(x), [[3, 2, 0, 0]])

    def test_empty(self):
        np.testing.assert_equal(ties(np.zeros((1, 3, 8), "f")), np.zeros((1, 8)))

    def test_grid(self):
        self.assertEqual(ids.shape, (20, 3))
