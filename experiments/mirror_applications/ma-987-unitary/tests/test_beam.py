import unittest
import beam as b
import numpy as np


class Test(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(987).normal(size=(32, 8))

    def test_unitary(self):
        for m in b.modes:
            w = b.decode(b.pack(m, self.p))
            np.testing.assert_allclose(
                w @ w.conj().transpose(0, 2, 1),
                np.tile(np.eye(8), (32, 1, 1)),
                atol=1e-6,
            )

    def test_grid(self):
        p = np.arange(32)[:, None] * b.i * b.tau / 8
        np.testing.assert_allclose(b.decode(b.pack("grid", p)), b.bank(p), atol=1e-12)

    def test_mask(self):
        self.assertLess(b.mask(np.ones((32, 512, 8))), -60)
