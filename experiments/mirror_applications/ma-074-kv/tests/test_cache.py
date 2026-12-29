import unittest
from cache import *


class Check(unittest.TestCase):
    def test_orthogonal(self):
        r = rot(np.arange(4))
        np.testing.assert_allclose(
            r @ r.transpose(0, 2, 1), np.tile(np.eye(4), (4, 1, 1)), atol=1e-6
        )

    def test_replay(self):
        x = np.ones((4, 8), "f")
        np.testing.assert_equal(unpack(pack([x]))[0], x)

    def test_fit(self):
        w = np.ones((4, 16, 4), "f")
        w[::2] *= 2
        for soft in [True, False]:
            a, b, t = fit(w, w, soft)
            np.testing.assert_allclose(a[:1] + a[1:] * t[:, None, None], w, atol=1e-6)
