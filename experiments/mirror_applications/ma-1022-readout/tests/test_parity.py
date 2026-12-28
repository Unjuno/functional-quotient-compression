import unittest
import numpy as np
import parity as p


class Test(unittest.TestCase):
    def test_operator(self):
        for m in p.modes:
            for k in p.tasks:
                for (u, mask, s), (a, b) in zip(p.program(m, k), p.tasks[k]):
                    d = np.diag(
                        [s * (-1) ** ((i & mask).bit_count()) for i in range(4)]
                    )
                    np.testing.assert_allclose(
                        p.U[u].conj().T @ d @ p.U[u], np.kron(a, b), atol=1e-12
                    )

    def test_norm(self):
        self.assertAlmostEqual(np.linalg.norm(p.state(np.ones(4), False)), 1)

    def test_size(self):
        self.assertEqual(len(p.pack("mirror", "bell", np.ones((32, 4)), True)), 617)
