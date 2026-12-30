from bench import *
import unittest


class Test(unittest.TestCase):
    def test_sign(self):
        x = np.eye(4)
        i = cluster(np.vstack([x, -x]), True)
        np.testing.assert_array_equal(i[:4], -i[4:])

    def test_unsigned(self):
        self.assertTrue((cluster(np.eye(8), False) > 0).all())

    def test_decode(self):
        b = pack("test", [], [np.eye(2)[None], np.array([-1, 1])])
        np.testing.assert_array_equal(decode(b, np.eye(2)), [-np.eye(2), np.eye(2)])
