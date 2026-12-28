from focus import *
import unittest


class Tests(unittest.TestCase):
    def test_center(self):
        a = np.zeros((1, 3969))
        a[0, 1984] = 1
        np.testing.assert_allclose(fft(a), 1)

    def test_cost(self):
        x, c = load(False)

        def size(m):
            return codec(m, fit(m, x[::2]), len(x) // 2, c)[1]

        self.assertEqual(size("view") - size("radial"), len(x[::2]) * 64 * 6)

    def test_norm(self):
        x, c = load(False)
        for m in ["radial", "view", "linear", "pca1", "pca4", "mean"]:
            a = decode(m, fit(m, x[::2]), len(x) // 2)
            np.testing.assert_allclose(a.sum(1), 1)
            self.assertTrue((a >= 0).all())
