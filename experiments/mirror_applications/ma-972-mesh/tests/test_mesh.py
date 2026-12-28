import unittest
import mesh as m
import numpy as np


class Test(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(972).random((32, 64)) * m.tau

    def test_unitary(self):
        a = m.mesh(self.x)
        np.testing.assert_allclose(
            a @ a.conj().transpose(0, 2, 1), np.tile(np.eye(8), (32, 1, 1)), atol=1e-12
        )

    def test_wrap(self):
        for i in [0, 1, 56]:
            y = self.x.copy()
            y[:, i] += m.tau
            np.testing.assert_allclose(m.mesh(self.x), m.mesh(y), atol=1e-12)

    def test_sparse(self):
        self.x[:, 8:] = self.x[0, 8:]
        np.testing.assert_array_equal(
            m.decode(m.pack("full", self.x)), m.decode(m.pack("mirror", self.x))
        )
