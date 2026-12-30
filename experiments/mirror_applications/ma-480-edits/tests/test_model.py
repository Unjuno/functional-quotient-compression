from bench import *
import unittest


class Test(unittest.TestCase):
    def test_signed(self):
        a = np.eye(16, 32)
        i = np.array([-1, 2], "i1")
        np.testing.assert_array_equal(decode(pack("mirror", a, i)), [-a[0], a[1]])

    def test_explicit(self):
        a = np.eye(16, 32)
        np.testing.assert_array_equal(decode(pack("explicit", a, np.array([]))), a)

    def test_stream(self):
        a = np.eye(16, 32)
        _, i, n = update(a, np.array([], "i1"), np.ones(16, int), -a.copy())
        np.testing.assert_array_equal(i, -np.arange(1, 17))
