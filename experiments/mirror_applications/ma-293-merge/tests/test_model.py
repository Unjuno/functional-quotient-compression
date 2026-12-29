from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(set(zip(i, j, sign))), 30)
        self.assertTrue((i < j).all())

    def test_angles(self):
        w = np.eye(16, dtype="f")
        a = np.random.default_rng(0).normal(size=(6, 8)).astype("f")
        np.testing.assert_allclose(
            load(dump("mirror", w, rot(w, a)))(),
            rot(w, a[i] + sign[:, None] * a[j]),
            atol=1e-6,
        )

    def test_bytes(self):
        w = np.eye(16, dtype="f")
        self.assertEqual(len(dump("mirror", w, np.tile(w, (6, 1, 1)))), 1344)
