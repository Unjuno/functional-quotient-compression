from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_wrap(self):
        x = np.array([[15, 1] * 4])
        p, _ = decode("mirror", write("mirror", x), 1)
        self.assertGreater(p[0, 15], 0.49)

    def test_mass(self):
        p, y = decode("random", np.empty((128, 0)), 1)
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertTrue((np.diff(y, axis=1) % 16 == 2).all())

    def test_bytes(self):
        self.assertEqual(write("mirror", np.zeros((1, 8))).nbytes, 8)
