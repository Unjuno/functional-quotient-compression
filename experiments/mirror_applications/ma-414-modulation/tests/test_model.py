from bench import *
import unittest


class Test(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(np.linalg.matrix_rank(design(grid(0), "quad")), 5)

    def test_recover(self):
        c = np.arange(24).reshape(3, 8) / 32
        np.testing.assert_allclose(
            fit("mirror", pair(design(grid(0), "linear") @ c)), c, atol=1e-8
        )

    def test_payload(self):
        self.assertEqual(len(pack("mirror", 16, [np.zeros((3, 8))])), 224)
