from noise import *
import unittest


class Test(unittest.TestCase):
    def test_mask(self):
        p = new("cart")
        p[-1].requires_grad_()
        w = [t.eye(64), t.zeros(64), t.eye(64), t.zeros(64)]
        x = t.rand(4, 64)
        predict("cart", w, p, x, conditions(x), 2, 0.6)[
            t.arange(4) != 2
        ].sum().backward()
        self.assertFalse(p[-1].grad[2, 2].any())
        self.assertTrue(p[-1].grad[2, 1].any())

    def test_budget(self):
        self.assertEqual(
            len(pack("mirror", [], new("mirror"))),
            len(pack("linear", [], new("linear"))),
        )

    def test_dimensions(self):
        for m in MODES:
            self.assertEqual(new(m)[0].shape[-1], 8)
