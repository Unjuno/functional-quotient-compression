import unittest
from lora import *


class Check(unittest.TestCase):
    def test_maps(self):
        np.testing.assert_equal(J.T @ J, np.eye(4))

    def test_identity(self):
        a = np.eye(32, 4)
        b = a.T
        x = np.random.default_rng(32).normal(size=(8, 128, 32)).astype("f")
        y = gelu(x @ a) @ b
        for m in ["gate", "free", "mirror", "independent", "hyper"]:
            np.testing.assert_allclose(
                predict(pack(m, fit(m, a, b, x, y)), x), y, atol=1e-6
            )

    def test_bytes(self):
        self.assertEqual(
            len(pack("mirror", [np.eye(32, 4), np.eye(4, 32), np.zeros((8, 1))])), 1184
        )
