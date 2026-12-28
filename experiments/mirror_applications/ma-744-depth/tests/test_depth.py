from depth import *
import unittest


class TestDepth(unittest.TestCase):
    def test_mask(self):
        g = t.ones(6, 3, 3)
        t.testing.assert_close(sum(mask(g, i) for i in range(3)), 2 * g)

    def test_alias(self):
        p = init("mirror", 5, 6)
        g = t.rand(6, 5, 5)
        t.testing.assert_close(
            predict("mirror", p, g), predict("trig", p, g), rtol=1e-5, atol=1e-6
        )

    def test_norm(self):
        z = t.randn(3, 4, 16)
        a = t.randn(3, 4, 8)
        t.testing.assert_close(rotate(z, a.cos(), a.sin()).norm(dim=-1), z.norm(dim=-1))
