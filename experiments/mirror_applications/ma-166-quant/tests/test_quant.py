from quant import *
import unittest


class Test(unittest.TestCase):
    def test_match(self):
        r = list(run(166000, "aligned"))
        self.assertAlmostEqual(r[0]["nmse"], r[-1]["nmse"])

    def test_rate(self):
        r = list(run(166000, "private"))
        self.assertEqual(r[2]["model"], r[-1]["model"])

    def test_grid(self):
        b = np.ones((1, 64, 64), "f")
        l = np.ones((4, 64, 4), "f")
        s = np.ones((4, 4), "f")
        np.testing.assert_equal(
            decode(*load(export("mirror", b, l, l.transpose(0, 2, 1), s))), 5
        )
