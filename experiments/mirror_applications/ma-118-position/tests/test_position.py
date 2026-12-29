from position import *
import unittest


class Check(unittest.TestCase):
    def test_pack(self):
        for m in modes:
            b = pack(m, fit(m, np.ones((4, 16, 8), "f")))
            self.assertEqual(pack(*unpack(b)), b)

    def test_standard(self):
        np.testing.assert_allclose(angles("standard", [], 8)[0, 1], base)

    def test_zero(self):
        k = np.ones((1, 4, 8, 8), "complex64")
        np.testing.assert_equal(logits("standard", [], k[:, :, :1], k)[:, :, -1], 2)
