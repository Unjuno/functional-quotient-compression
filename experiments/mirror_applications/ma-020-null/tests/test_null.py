from null import fit, predict, rot, t
import unittest


class Check(unittest.TestCase):
    def test_reject(self):
        x = t.randn(144, 16)
        y = rot(x, t.ones(144))
        c = fit("null", x, y, x, x)
        self.assertTrue(t.equal(predict(x, c), x))

    def test_accept(self):
        x = t.randn(144, 16)
        y = rot(x, t.ones(144))
        t.testing.assert_close(predict(x, fit("null", x, y, x, y)), y)

    def test_blend(self):
        x = t.randn(144, 16)
        y = rot(x, t.ones(144))
        t.testing.assert_close(
            predict(x, fit("blend", x, y, x, (x + y) / 2)), (x + y) / 2
        )
