import unittest
import audit as a
import numpy as np


class Test(unittest.TestCase):
    def setUp(self):
        self.x = np.eye(16).reshape(16, 4, 4)
        self.y = (a.lift(self.x) @ np.arange(64.0).reshape(16, 4)).transpose(2, 0, 1)

    def test_gauge(self):
        def out(m):
            return a.predict(*a.decode(a.fit(m, self.x, self.y)), self.x)

        np.testing.assert_equal(out("shared"), out("gauge"))

    def test_private(self):
        for m in ["private", "residual"]:
            np.testing.assert_allclose(
                a.predict(*a.decode(a.fit(m, self.x, self.y)), self.x),
                self.y,
                atol=1e-10,
            )

    def test_shift(self):
        g = np.arange(4)
        np.testing.assert_equal(a.shift(a.shift(self.y, g), -g), self.y)
