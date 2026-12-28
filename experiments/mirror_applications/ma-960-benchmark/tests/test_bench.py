import unittest
import bench as b
import numpy as np


class Test(unittest.TestCase):
    def test_rotation(self):
        x = np.arange(16).reshape(1, 4, 4)
        np.testing.assert_equal(
            b.features(np.rot90(x, 1, (1, 2)), []), np.roll(b.features(x, []), 1, 1)
        )

    def test_vector(self):
        x = np.ones((10, 3))
        np.testing.assert_equal(b.features(-x, b.rad), -b.features(x, b.rad))

    def test_bank(self):
        x = np.eye(16, dtype="f").reshape(-1, 4, 4)
        y = b.features(x, [])
        for m in ["private", "int8"]:
            a = b.decode(b.fit(m, b.rad[:0], x, y))
            np.testing.assert_allclose(b.predict(*a, x), y, atol=1e-6)
