from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "explicit", "slot"]],
            [1680, 1776, 2288],
        )

    def test_equal(self):
        a = Model("mirror")
        b = Model("explicit")
        b.first = a.first
        b.last = a.last
        with t.no_grad():
            b.prompts.copy_(a.codes @ a.basis)
        x = t.randn(6, 8)
        t.testing.assert_close(a(x), b(x))

    def test_joint(self):
        y = t.arange(4)[None, :, None].expand(1, 4, 3)
        self.assertAlmostEqual(
            metrics(nn.functional.one_hot(y, 4).float() * 100, y)["nll"], 1.38629436, 5
        )
