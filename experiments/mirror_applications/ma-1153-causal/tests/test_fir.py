from fir import np, pack, restore, align, delay
import unittest


class Checks(unittest.TestCase):
    q = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 2.0, 2.0]])

    def test_delay(self):
        self.assertEqual(delay(self.q)[0], 47)

    def test_direct(self):
        f = restore(pack("direct", None, [[np.array([0.25])]]))
        self.assertEqual(align(self.q, f(0, self.q))[0, 0], 0.25)

    def test_limit(self):
        f = restore(pack("mirror", np.ones((8, 2048)), [[np.ones((4, 8))]]))
        y = f(0, self.q)
        self.assertAlmostEqual(abs(y).sum(), 1)
        self.assertFalse(y[0, :47].any())
