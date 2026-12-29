from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_norm(self):
        k = np.ones((4, 32), "f")
        np.testing.assert_allclose(
            np.linalg.norm(view(k, "mirror", 1, True, codes(1))),
            np.linalg.norm(k),
            rtol=1e-6,
        )

    def test_read(self):
        k = np.eye(32, dtype="f")[:4][None]
        v = np.ones((1, 4, 4, 8), "f")
        a = episode(k, v, v[:, :, :2], "read", codes(1))[0]
        np.testing.assert_equal(a, episode(k, v, v[:, :, :2], "shared", codes(1))[0])

    def test_overwrite(self):
        k = np.eye(32, dtype="f")[:4][None]
        v = np.ones((1, 4, 4, 8), "f")
        out = episode(k, v, 2 * v[:, :, :2], "block", codes(1))[1]
        v[:, :, :2] = 2
        np.testing.assert_equal(out, v)
