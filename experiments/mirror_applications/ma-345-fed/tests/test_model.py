from bench import *
import unittest


class Test(unittest.TestCase):
    def test_circle(self):
        a = t.eye(128)[:3]
        t.testing.assert_close(
            predict("mirror", fit("mirror", angles(0) @ a)), angles(0.5) @ a
        )

    def test_size(self):
        self.assertEqual(len(pack("mirror", fit("mirror", t.randn(8, 128)))), 1728)

    def test_wrap(self):
        x = t.randn(8, 128)
        t.testing.assert_close(predict("dense", [x])[-1], (x[-1] + x[0]) / 2)
