from inverse import *
import unittest


class Checks(unittest.TestCase):
    def test_cancel(self):
        self.assertEqual(simplify([1, 2, -2, -1]), [])

    def test_native(self):
        w, x, s = world(99, 2)
        self.assertEqual(pack("cached", w, s)[2:], pack("mirror", w, s)[2:])

    def test_inverse(self):
        w, x, s = world(1, 4)
        a, _ = restore(pack("mirror", w, s))
        np.testing.assert_allclose(render(a, render(a, x), inv=True), x, atol=1e-6)
