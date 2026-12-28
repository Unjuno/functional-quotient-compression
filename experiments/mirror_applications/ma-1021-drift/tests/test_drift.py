import unittest
import drift as d
import numpy as np


class Test(unittest.TestCase):
    def test_circuit(self):
        t = d.t
        y = d.circuit(t.tensor([[-1.0, -1.0], [-1.0, 1.0]]), t.zeros(1, 8))
        t.testing.assert_close(y, t.tensor([[1.0, -1.0]]))

    def test_causal(self):
        x = np.zeros((32, 8))
        h = np.eye(8)
        for m in d.modes:
            a = d.decode(d.estimate(m, h, x, np.ones(8)))
            np.testing.assert_allclose(a, 1)

    def test_basis(self):
        x = np.eye(32, 8)
        a = d.decode(d.estimate("mirror", x, x, np.zeros(8)))
        self.assertEqual(np.linalg.matrix_rank(a), 2)
