from quant import *
import unittest


class Test(unittest.TestCase):
    def test_orbit(self):
        w = np.tile(signs * np.arange(1, 5, dtype="f"), (256, 1)).reshape(128, 128)
        for m in ["mirror", "full", "binary"]:
            np.testing.assert_equal(decode(*load(export(m, w))), w)

    def test_rate(self):
        w = np.tile(signs, (256, 1)).reshape(128, 128)
        self.assertEqual(len(export("mirror", w)), len(export("binary", w)))

    def test_private(self):
        r = list(run(164000, "private"))
        self.assertGreater(r[-1]["nmse"], r[0]["nmse"])
