import unittest
import spectral as w
import numpy as np


class Test(unittest.TestCase):
    def test_linear(self):
        p = np.full((16, 8, 64), 2.0) + w.z[None, :, None] * 0.2
        for m in ["mirror", "linear", "rank1"]:
            np.testing.assert_allclose(w.decode(w.pack(m, p)), p, atol=0.002)

    def test_leak(self):
        x = np.eye(8)[None]
        np.testing.assert_allclose(
            w.mix(x)[0], np.eye(8) + 0.03 * (np.eye(8, k=1) + np.eye(8, k=-1))
        )

    def test_loss(self):
        p = np.ones((16, 8, 64))
        power = (abs(w.optical(p, False, True)) ** 2).sum((2, 3))
        self.assertTrue(np.all(np.diff(power, axis=1) < 0))
