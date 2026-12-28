import unittest
from shift import *


class Checks(unittest.TestCase):
    def test_inverse(self):
        _, _, _, y = next(world(1))
        s, a = register(y)
        np.testing.assert_array_equal(roll(a, s), y)
        np.testing.assert_allclose(a, np.tile(y[0], (4, 1, 1)))

    def test_locality(self):
        _, _, _, y = next(world(2))
        self.assertEqual(metrics(y, y), (0, 0))

    def test_paid(self):
        _, _, w, y = next(world(3))
        for m in MODES:
            p, _ = encode(m, w, fit(m, y))
            np.testing.assert_array_equal(load(p)["base"], w)
            self.assertEqual(render(load(p)).shape, y.shape)
