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

    def test_extension(self):
        w = np.arange(4, dtype="f")[:, None, None]
        a = initial(w, w, w, w)
        b = append(a, *([w[2]] * 4), "mirror")
        np.testing.assert_equal(b[-1], [0, 1, 2])
        np.testing.assert_equal(a[-1], [0, 1])
