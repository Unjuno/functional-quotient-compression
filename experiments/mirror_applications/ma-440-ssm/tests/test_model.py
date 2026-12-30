from bench import *
import unittest


class Test(unittest.TestCase):
    def test_append(self):
        h = []
        z = np.zeros(16)
        a = add("mirror", z, h, z)
        b = add("mirror", z, h, z + 1)
        self.assertEqual(len(b) - len(a), 8)
        x = np.ones((3, 1, 16))
        np.testing.assert_array_equal(decode(a, x)[:, 0], decode(b, x)[:, 0])

    def test_overwrite(self):
        h = []
        z = np.zeros(16)
        add("overwrite", z, h, z)
        add("overwrite", z, h, z + 1)
        self.assertEqual(len(h), 1)

    def test_stability(self):
        self.assertLessEqual(abs(scan(np.zeros(16), np.ones((128, 16)))).max(), 1)
