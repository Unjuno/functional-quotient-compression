import unittest
from topology import MODES, features, fit, restore, code, np


class Checks(unittest.TestCase):
    z = np.array([4.0, 5.0, 3.0, 1.0, 0.0, 1.0, 0.35])
    x = np.array([[1.0, 1.0, 1.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]])

    def test_pack(self):
        self.assertEqual(len(code("mirror", self.z)), 8)
        np.testing.assert_allclose(
            *[features(m, code(m, self.z), self.x) for m in ["mirror", "float"]]
        )

    def test_paths(self):
        y = features("paths", code("paths", self.z), self.x)
        np.testing.assert_allclose(y[0], y[1])
        self.assertAlmostEqual(np.exp(y[0, 2]), np.sqrt(11))

    def test_decode(self):
        for m in MODES:
            p, *_ = fit(m, [(self.z, self.x, np.ones((2, 3)))], self.z)
            np.testing.assert_allclose(restore(p)(self.x), 1)
