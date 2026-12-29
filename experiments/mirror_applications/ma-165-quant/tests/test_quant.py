from quant import *
import unittest


class Test(unittest.TestCase):
    def test_indices(self):
        w = np.zeros((4, 64, 64), "f")
        w[1:, -1, -1] = 2
        np.testing.assert_equal(decode(*load(export("mirror", w))), w)

    def test_rate(self):
        w = np.ones((4, 64, 64), "f")
        self.assertEqual(len(export("mirror", w)), len(export("rank1", w)))

    def test_budget(self):
        w = np.random.default_rng(165000).normal(size=(4, 64, 64)).astype("f")
        e = [
            np.linalg.norm(decode(*load(export(m, w))) - w)
            for m in ["few", "mirror", "many"]
        ]
        self.assertTrue(e[0] > e[1] > e[2])
