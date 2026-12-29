from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        self.f = Model("mirror", t.randn(4, 8, 4), t.randn(8, 4))

    def test_sizes(self):
        self.assertEqual([len(self.f.dump()), len(self.f.message(31))], [1184, 24])

    def test_local(self):
        x = t.randn(32, 4, 8)
        y = self.f(x)
        with t.no_grad():
            self.f.codes[0] += 1
        t.testing.assert_close(self.f(x)[1:], y[1:])

    def test_zero(self):
        x = t.randn(32, 4, 8)
        with t.no_grad():
            self.f.codes.zero_()
        t.testing.assert_close(self.f(x), predict(x, self.f.w, self.f.r))
