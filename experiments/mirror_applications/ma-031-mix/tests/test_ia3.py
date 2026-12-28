from lora import *
import unittest


class Check(unittest.TestCase):
    def test_gate(self):
        w = np.eye(32)
        y = (
            0.25
            * np.cos(np.arange(8)[:, None] + np.arange(32) * np.pi / 16)[:, :, None]
            * w
        )
        for m in ["ia3", "linear", "mirror", "hyper"]:
            np.testing.assert_allclose(
                decode(pack(m, w, fit(m, w, y)))[1], y, atol=1e-6
            )

    def test_basis(self):
        np.testing.assert_allclose(basis() @ basis().T, 16 * np.eye(2), atol=1e-7)

    def test_code(self):
        self.assertEqual(len(pack("mirror", np.eye(32), [np.zeros((8, 1))])), 4256)
