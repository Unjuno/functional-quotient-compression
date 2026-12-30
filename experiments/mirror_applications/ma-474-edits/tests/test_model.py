from bench import *
import unittest


class Test(unittest.TestCase):
    def test_split(self):
        np.testing.assert_array_equal(sum(np.array(masks(), int)), np.ones((32, 16)))

    def test_bitmap(self):
        s, h, p = masks()
        a = decode(fit("masked", np.eye(4), np.ones((s.sum(), 4)), s, p))
        self.assertEqual(a[p].max(), 0)

    def test_product(self):
        s, h, p = masks()
        a = decode(fit("product", np.eye(4), np.ones((s.sum(), 4)), s, p))
        np.testing.assert_allclose(a[h], 1)
