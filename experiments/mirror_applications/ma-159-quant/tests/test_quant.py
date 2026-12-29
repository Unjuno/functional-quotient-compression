from quant import *
import unittest


class Test(unittest.TestCase):
    def test_nibbles(self):
        w = np.tile(np.arange(16, dtype="f"), 1024).reshape(4, 64, 64)
        np.testing.assert_equal(decode(*load(export("full", w))), w)

    def test_rank(self):
        w = (
            np.tile(np.arange(16, dtype="f"), 1024).reshape(4, 64, 64)
            + np.arange(4, dtype="f")[:, None, None]
        )
        np.testing.assert_allclose(decode(*load(export("mirror", w))), w, atol=1e-5)

    def test_rate(self):
        w = np.random.default_rng(159000).normal(size=(4, 64, 64)).astype("f")
        self.assertEqual(len(export("mirror", w)), len(export("poly", w)))
