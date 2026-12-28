from lora import *
import unittest


class Check(unittest.TestCase):
    def test_split(self):
        self.assertEqual(mask.sum(), 12)
        self.assertEqual(np.linalg.matrix_rank(design[mask]), 7)

    def test_recover(self):
        a = np.eye(4, 32)
        b = a.T
        t = design @ np.arange(8) * 0.1
        y = np.einsum("ni,ijk->njk", np.c_[np.cos(t), np.sin(t)], basis(a, b))
        for m in ["complex", "mirror"]:
            np.testing.assert_allclose(
                decode(pack(m, np.eye(32), fit(m, a, b, y[mask])))[1], y, atol=2e-7
            )

    def test_repeat(self):
        self.assertEqual(len(list(world(38000, "private"))), 6)
