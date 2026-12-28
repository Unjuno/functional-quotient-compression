from conditional import *
import unittest


class Test(unittest.TestCase):
    def test_no_labels(self):
        x = t.randn(4, 3, 512)
        p = [t.randn(4, 512) for _ in range(3)]
        t.testing.assert_close(
            route("mean", p, x)[0].flip(1), route("mean", p, x.flip(0))[0]
        )

    def test_no_overlap(self):
        self.assertFalse(set(prompts(1, 32)[0]) & set(prompts(777, 8)[0]))

    def test_code(self):
        p = [t.randn(4, 512) for _ in range(3)]
        x = p[0][:, None]
        z, g = route("additive", p, x)
        i = t.arange(4)
        t.testing.assert_close(z[i, i, 0], p[1] + p[2])
