from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_identity(self):
        x = t.randn(64)
        self.assertTrue(t.equal(view(x, t.zeros(32), "mirror"), x))

    def test_bytes(self):
        self.assertEqual(
            len(dump("mirror", t.zeros(64, 128), t.zeros(128, 64), t.zeros(32))), 65792
        )

    def test_correction(self):
        w = t.ones(64, 128)
        v = t.zeros(128, 64)
        v[:16, 1] = 1
        v[16:, 2] = 1
        y, s = decode("draft", w, v, None)
        self.assertTrue((y[:, 1:] == 2).all())
        self.assertEqual(s["accepted"], 0)
