import unittest
import numpy as np
from bind import export, load


class Test(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(1).normal(size=(4, 64, 32)).astype("f")
        self.w[:, 16:] = 0

    def test_size(self):
        for m in ["compact", "map", "hadamard", "correlation"]:
            self.assertEqual(len(export(m, 1, self.w, False)), 8320)

    def test_compact(self):
        np.testing.assert_equal(self.w, load(export("compact", 1, self.w, False))())

    def test_read(self):
        np.testing.assert_allclose(
            load(export("correlation", 7, self.w, True))(), self.w, atol=1e-3
        )
        self.w[1:] = 0
        b = export("correlation", 7, self.w, False)
        np.testing.assert_allclose(load(b)()[0], self.w[0] * 4 / 7, atol=1e-6)
