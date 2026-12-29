from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_mid(self):
        w = np.eye(16, dtype="f")
        t = w * 3
        np.testing.assert_equal(
            load(dump("dense", w, t))(alpha)[3], load(dump("soup", w, t))(alpha)
        )

    def test_angle(self):
        w = np.eye(16, dtype="f")
        a = np.ones((1, 8), "f")
        np.testing.assert_allclose(
            load(dump("mirror", w, rot(w, a)[0]))(alpha),
            rot(w, alpha[:, :, 0] * a),
            atol=1e-6,
        )

    def test_bytes(self):
        w = np.eye(16, dtype="f")
        self.assertEqual(
            [len(dump(m, w, w)) for m in ["mirror", "chord", "dense"]],
            [1184, 1184, 2176],
        )
