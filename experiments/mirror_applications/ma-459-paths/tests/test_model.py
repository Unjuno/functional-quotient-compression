from bench import *
import unittest


class Test(unittest.TestCase):
    w = np.tile(np.eye(16), (4, 1, 1))
    s = np.random.default_rng(1).normal(size=(128, 21))
    x = np.ones((128, 16))

    def pred(self, m):
        return execute(
            m, np.concatenate([self.w, -self.w]), self.s, self.x, [-0.67, 0, 0.67]
        )

    def test_sign(self):
        np.testing.assert_array_equal(self.pred("expanded")[0], self.pred("mirror")[0])

    def test_budget(self):
        self.assertEqual(self.pred("mod")[1].mean(), 2.5)

    def test_fixed(self):
        self.assertEqual(self.pred("fixed")[1].min(), 4)
