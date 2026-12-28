from chart import *
import unittest


class Checks(unittest.TestCase):
    def test_split(self):
        self.assertFalse(set(prompts(1, 64)[0]) & set(prompts(776, 16)[0]))

    def test_inverse(self):
        p = [t.randn(1, a, b) * 0.03 for a, b in [(256, 8), (8, 256)] * 2]
        x = t.randn(1, 4, 512)
        t.testing.assert_close(chart(chart(x, p), p, True), x)

    def test_payload(self):
        p = [t.randn(4, 1, 512)]
        t.testing.assert_close(restore(pack("mean", p))[1][0], p[0])
