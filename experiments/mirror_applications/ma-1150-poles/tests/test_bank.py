import unittest
import numpy as np
from run import bundle, decode
from poles import positions, basis, fit, MODES


class Bank(unittest.TestCase):
    def test_images(self):
        p = positions(np.ones(3) * 4, np.ones(3))
        np.testing.assert_array_equal(p[:, 0], [1, -1, 1, 1, 7, 1, 1])

    def test_green(self):
        np.testing.assert_allclose(
            abs(basis(np.zeros((1, 3)), np.array([[0, 0, 2]]))), 0.5
        )

    def test_reload(self):
        rng = np.random.default_rng(11)
        p = positions(np.ones(3) * 4, np.ones(3))
        x = rng.normal(size=(10, 3))
        a = rng.normal(size=(64, 7))
        y = (basis(p, x) * a[:, None]).sum(2)
        for m in MODES:
            part = fit(m, p, x, y, a)
            fs = list(decode(bundle(m, a, [part] * 3)))
            self.assertEqual(len(fs), 3)
            self.assertTrue(np.isfinite(fs[1](x)).all())
