import unittest
from cache import *


class Check(unittest.TestCase):
    def test_signed(self):
        x = np.tile(np.eye(4, dtype="f"), (1, 1, 16, 1))
        x[..., 4:, :] *= -1
        np.testing.assert_equal(decode([encode(x, "mirror")], "mirror")[0], x)

    def test_replay(self):
        x = np.ones((4, 8), "f")
        np.testing.assert_equal(unpack(pack([x]))[0], x)

    def test_roundtrip(self):
        x = np.random.default_rng(2).normal(size=(1, 2, 64, 4)).astype("f")
        for m in ["GQA2", "product", "mirror"]:
            c = [encode(x, m)] * 2
            np.testing.assert_equal(decode(c, m), decode(*restore(serialize(c, m))))
