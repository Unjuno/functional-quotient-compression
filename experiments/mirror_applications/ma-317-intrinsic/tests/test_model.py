from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_basis(self):
        b = basis(7)
        np.testing.assert_allclose(b @ b.T, np.eye(6), atol=1e-6)

    def test_errors(self):
        for r in run(317000, "aligned"):
            self.assertAlmostEqual(
                r["nmse"], r["routing"] + r["representation"] + r["cross"], places=5
            )

    def test_bytes(self):
        self.assertEqual(len(dump("mirror", 1, np.zeros((12, 6)))), 416)
