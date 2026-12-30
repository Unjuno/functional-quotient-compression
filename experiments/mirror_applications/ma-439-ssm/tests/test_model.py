from bench import *
import unittest, itertools


class Test(unittest.TestCase):
    x = np.array(list(itertools.product([-1, 1], repeat=8)))

    def pred(self, m):
        return score(pack(m, [8, 0.5], [np.arange(8) * 0.1]), self.x)

    def test_posterior(self):
        np.testing.assert_allclose(self.pred("ar"), self.pred("explicit"))

    def test_norm(self):
        for m in ["mirror", "simple", "ar", "explicit", "independent"]:
            self.assertAlmostEqual(np.exp(self.pred(m)).sum(), 1)

    def test_symmetry(self):
        np.testing.assert_allclose(self.pred("explicit"), self.pred("explicit")[::-1])
