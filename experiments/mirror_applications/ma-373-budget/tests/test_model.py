from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "tail", "all"]],
            [24960, 24960, 25664],
        )

    def test_location(self):
        for m, start in [("mirror", 0), ("tail", 112)]:
            f = Model(m)
            with t.no_grad():
                f.gains[3].zero_()
            x = t.randn(8, 32)
            z = f.hidden(x, 3, True)[0]
            z[:, start : start + 16] = 0
            t.testing.assert_close(z, f.hidden(x, 3)[0])

    def test_neutral(self):
        f = Model("mirror")
        x = t.randn(4, 32)
        t.testing.assert_close(f(x, 0), f(x, 0, True))
