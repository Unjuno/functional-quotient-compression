from bench import *
import unittest


class Test(unittest.TestCase):
    def test_omp(self):
        y = np.array([[0.0, 2, -3, 0]])
        c, i, z = omp(y, np.eye(4))
        np.testing.assert_allclose(c, y)

    def test_bytes(self):
        self.assertEqual(
            len(pack("mirror", np.eye(12, 64), np.zeros((256, 2)), np.ones((256, 2)))),
            5760,
        )

    def test_decode(self):
        b = pack("dense", np.tile(np.eye(8).reshape(1, 64), (256, 1)))
        np.testing.assert_array_equal(decode(b, np.eye(8))[0], np.eye(8))
