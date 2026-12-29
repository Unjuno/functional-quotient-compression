from quant import *
import unittest


class Test(unittest.TestCase):
    def test_pairs(self):
        w = np.tile(np.repeat(np.arange(16, dtype="f"), 2), 512).reshape(4, 64, 64)
        np.testing.assert_equal(decode(*load(export("full", w))), w)

    def test_rotation(self):
        x = np.random.default_rng(158000).normal(size=(16, 2))
        np.testing.assert_allclose(
            rotate(rotate(x, np.array([0.4])), np.array([-0.4]))[0], x
        )

    def test_pack(self):
        w = np.random.default_rng(158000).normal(size=(4, 64, 64)).astype("f")
        self.assertEqual(len(export("mirror", w)), len(export("gain", w)))
