import unittest
import numpy as np
import frontier as f


class Test(unittest.TestCase):
    def test_search(self):
        x = np.random.default_rng(989).normal(size=(1, 9, 8))
        w, s, _, _ = f.decide("ris", None, None, x, 10, 128)
        expected = max(
            abs((x[0, 0] + a @ x[0, 1:]) @ f.B.conj().T).max() ** 2 for a in f.S
        )
        self.assertAlmostEqual(float(f.gain(x, w, s)[0]), expected)

    def test_codes(self):
        self.assertEqual(len(np.unique(f.quant(np.linspace(-2, 2, 1024)))), 16)

    def test_roundtrip(self):
        v = np.eye(2, 8)
        n = np.arange(148)
        for m in f.modes:
            b = f.pack(m, v, n)
            self.assertEqual(f.pack(*f.decode(b)), b)
