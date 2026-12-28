import unittest
import causal as c
import numpy as np


class Test(unittest.TestCase):
    def test_gate(self):
        x = np.eye(8, dtype=complex)[None]
        w = x[:, :1]
        a, f, b = c.decide("mirror", w, x)
        np.testing.assert_equal(b, [[1] + [33] * 7])
        np.testing.assert_allclose(np.linalg.norm(a, axis=-1), 1)

    def test_quant(self):
        x = np.exp(1j * np.arange(16).reshape(1, 2, 8) * np.pi / 8) / np.sqrt(8)
        a, _, b = c.decide("always", None, x)
        np.testing.assert_allclose(a, x, atol=1e-12)
        self.assertTrue((b == 32).all())

    def test_bank(self):
        x = np.ones((16, 64, 8), complex)
        for m, n in zip(c.modes, [1152, 512, 192, 1216, 528, 576]):
            self.assertEqual(len(c.pack(m, x)), n)
