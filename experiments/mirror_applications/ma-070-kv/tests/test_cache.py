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

    def test_roundtrip(self):
        x = np.random.default_rng(2).normal(size=(1, 2, 64, 4)).astype("f")
        for m in ["GQA2", "Hadamard", "clip", "mirror"]:
            c = [encode(x, m)] * 2
            np.testing.assert_equal(decode(c, m), decode(*restore(serialize(c, m))))
