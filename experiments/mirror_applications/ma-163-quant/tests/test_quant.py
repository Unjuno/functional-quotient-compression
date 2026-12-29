from quant import *
import unittest


class Test(unittest.TestCase):
    def test_grid(self):
        w = np.tile(np.arange(16, dtype="f"), 1024).reshape(4, 64, 64)
        w[1] = 15 - w[1]
        np.testing.assert_equal(decode(*load(export("mirror", w))), w)

    def test_rate(self):
        w = np.tile(np.arange(16, dtype="f"), 1024).reshape(4, 64, 64)
        self.assertEqual(len(export("mirror", w)), len(export("affine", w)))

    def test_private(self):
        r = list(run(163000, "private"))
        self.assertGreater(r[-1]["nmse"], r[0]["nmse"])
