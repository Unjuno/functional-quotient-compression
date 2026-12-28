from bench import np, fit, restore, MODES
import unittest


class Bench(unittest.TestCase):
    def test_codes(self):
        r = np.random.default_rng(0)
        q = r.normal(size=(4, 11))
        y = r.normal(size=(4, 8192))
        for m in MODES:
            p = fit(m, np.zeros((11, 128)), y[0], q, y)
            z = restore(p)(q)
            if m == "nearest":
                np.testing.assert_allclose(z, y, atol=1e-6)
            else:
                np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1)
            if m in ("mirror", "segments"):
                self.assertEqual(len(p), 38427)
