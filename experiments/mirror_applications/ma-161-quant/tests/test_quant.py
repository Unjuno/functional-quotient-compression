from quant import *
import unittest


class Test(unittest.TestCase):
    def test_grid(self):
        w = np.tile(np.arange(16, dtype="f"), 1024).reshape(4, 64, 64) - 7.5
        for m in ["full", "mirror", "low", "three", "rank1"]:
            np.testing.assert_equal(decode(*load(export(m, w))), w)

    def test_planes(self):
        w = np.random.default_rng(161000).integers(16, size=(4, 64, 64)) - 7.5
        v = decode(*load(export("mirror", w))) + 7.5
        np.testing.assert_equal(v, (w + 7.5) % 4 + 4 * ((w[0] + 7.5) // 4))

    def test_rate(self):
        w = np.zeros((4, 64, 64), "f")
        self.assertEqual(len(export("mirror", w)), len(export("low", w)))
