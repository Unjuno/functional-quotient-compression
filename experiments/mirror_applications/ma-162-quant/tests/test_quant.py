from quant import *
import unittest


class Test(unittest.TestCase):
    def test_grid(self):
        w = np.tile(np.arange(-7, 9, dtype="f").clip(-7, 7), 1024).reshape(4, 64, 64)
        np.testing.assert_equal(decode(*load(export("full", w))), w)

    def test_scale(self):
        r = list(run(162000, "aligned"))
        self.assertAlmostEqual(r[-1]["nmse"], r[0]["nmse"], places=5)

    def test_rate(self):
        w = np.zeros((4, 64, 64), "f")
        self.assertEqual(len(export("mirror", w)), len(export("offset", w)))
