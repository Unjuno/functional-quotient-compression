from raw import *
import unittest


class Tests(unittest.TestCase):
    def test_bayer(self):
        a = t.arange(256**2).reshape(256, 256).float()
        t.testing.assert_close(features(a)[0, :9], a[:5:2, :5:2].flatten())

    def test_budget(self):
        self.assertEqual(
            codec(Model("private"), cams)[1] - codec(Model("view"), cams)[1], 52
        )

    def test_iso(self):
        a, b = data(False)
        self.assertFalse((a[-1] == 2).any())
