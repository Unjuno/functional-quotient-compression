from bench import *
import unittest


class Test(unittest.TestCase):
    y = np.random.default_rng(1).normal(size=(128, 64))

    def pred(self, m):
        return decode(fit(self.y, m, None), np.eye(64))

    def test_dense(self):
        np.testing.assert_allclose(self.pred("dense"), self.y)

    def test_replace(self):
        np.testing.assert_allclose(self.pred("replace"), self.pred("mirror"), atol=1e-6)

    def test_rows(self):
        self.assertEqual(
            sum(np.linalg.norm(self.pred("mirror") - self.y, axis=1) < 1e-5), 16
        )
