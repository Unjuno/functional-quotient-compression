from bench import *
import unittest


class Test(unittest.TestCase):
    x = np.eye(4, dtype="f")

    def test_identity(self):
        np.testing.assert_array_equal(
            decode(pack("mirror", [4, 16, 0.5], [self.x]), self.x),
            np.tile(np.arange(4), (4, 1)),
        )

    def test_causality(self):
        self.assertTrue(
            (decode(pack("mirror", [4, 1, 0.5], [self.x]), self.x)[1:] == 0).all()
        )

    def test_order(self):
        w = np.roll(self.x, 1, axis=1)
        for m in ["mirror", "synchronous", "sequential"]:
            np.testing.assert_array_equal(
                decode(pack(m, [4, 16, 0.5], [w]), self.x)[:, 0], [1, 2, 3, 0]
            )
