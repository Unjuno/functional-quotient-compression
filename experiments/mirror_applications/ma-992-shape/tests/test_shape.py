import unittest
import numpy as np
import shape as s


class Test(unittest.TestCase):
    def test_directions(self):
        self.assertEqual(s.directions().shape, (1250, 3))
        x = np.random.default_rng(992).normal(size=125000)
        self.assertLess(s.angle(x, x), 1e-5)

    def test_split(self):
        self.assertEqual(s.subjects()[0][29:], [153, 154, 155, 156, 162, 163])

    def test_code(self):
        p = [np.zeros(8), np.eye(8), np.zeros(8), np.ones(8), np.eye(8), np.ones(8)]
        b = s.code("mirror", p, np.arange(8), None)
        self.assertEqual(len(b), 24)
        np.testing.assert_equal(s.predict(b, p), np.arange(8))
