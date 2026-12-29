from quant import *
import unittest


class Test(unittest.TestCase):
    def test_nibbles(self):
        w = np.tile(np.arange(16, dtype="f"), 1024).reshape(4, 64, 64)
        np.testing.assert_equal(decode(*load(export("full", w))), w)

    def test_gain(self):
        r = list(run(157000, "aligned"))
        self.assertAlmostEqual(r[-1]["nmse"], r[0]["nmse"], places=5)

    def test_private(self):
        r = list(run(157000, "private"))
        self.assertGreater(r[-1]["nmse"], r[0]["nmse"])
